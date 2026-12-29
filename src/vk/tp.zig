//! Multi-GPU (`TP=2`) Vulkan runtime.
//!
//! `Gpu` adds pooled VRAM spans, host memory shared between devices, and `sl` pipelines to a `Context`.
//! `Cmd` is a command buffer recorded once and resubmitted for every token.
//!
//! All-reduce: both devices import the same host pages (`VK_EXT_external_memory_host`). At a reduction each GPU writes
//! its partial into its own slot and sets a `VkEvent`. A CPU thread (`AllReduce.relay`) polls it and lets the peer go on,
//! in one of two ways (`Sync`). Spinning inside a shader does not work on AMD: the poll keeps hitting a stale cached line,
//! even with `VK_AMD_device_coherent_memory`. Slots alternate between two copies: a slot is reused two reductions later,
//! by which time the peer has finished reading it.
const std = @import("std");
const builtin = @import("builtin");
const rt = @import("runtime.zig");
const sl = @import("sl.zig");
const Allocator = std.mem.Allocator;

pub const Pipeline = rt.Pipeline;
pub const HOST_ALIGN = 65536;
const HOST_POINTER_BIT: u32 = 0x80; // VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
/// Windows also charges device memory to the system commit limit, so little of a block may go unused.
const BLOCK_BYTES: u64 = 32 << 20;
const USAGE: u32 = rt.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | rt.VK_BUFFER_USAGE_TRANSFER_SRC_BIT | rt.VK_BUFFER_USAGE_TRANSFER_DST_BIT | 0x100; // + INDIRECT

const ExternalBufferInfo = extern struct { sType: u32 = 1000072000, pNext: ?*const anyopaque = null, handleTypes: u32 = HOST_POINTER_BIT };
const ImportHostInfo = extern struct { sType: u32 = 1000178000, pNext: ?*const anyopaque = null, handleType: u32 = HOST_POINTER_BIT, ptr: *anyopaque };
const HostPointerProps = extern struct { sType: u32 = 1000178001, pNext: ?*anyopaque = null, memoryTypeBits: u32 = 0 };
const EventInfo = extern struct { sType: u32 = 10, pNext: ?*const anyopaque = null, flags: u32 = 0 };
const VkEvent = u64;
const MemoryBarrier2 = extern struct { sType: u32 = 1000314000, pNext: ?*const anyopaque = null, srcStage: u64, srcAccess: u64, dstStage: u64, dstAccess: u64 };
const DependencyInfo = extern struct { sType: u32 = 1000314003, pNext: ?*const anyopaque = null, flags: u32 = 0, memoryCount: u32 = 1, memory: *const MemoryBarrier2, bufferCount: u32 = 0, buffers: ?*const anyopaque = null, imageCount: u32 = 0, images: ?*const anyopaque = null };
const QueryPoolInfo = extern struct { sType: u32 = 11, pNext: ?*const anyopaque = null, flags: u32 = 0, queryType: u32 = 2, queryCount: u32, pipelineStatistics: u32 = 0 };

const SemaphoreTypeInfo = extern struct { sType: u32 = 1000207002, pNext: ?*const anyopaque = null, semaphoreType: u32 = 1, initialValue: u64 = 0 };
const SemaphoreInfo = extern struct { sType: u32 = 9, pNext: ?*const anyopaque = null, flags: u32 = 0 };
const SemaphoreSignalInfo = extern struct { sType: u32 = 1000207005, pNext: ?*const anyopaque = null, semaphore: u64, value: u64 };
const TimelineSubmitInfo = extern struct { sType: u32 = 1000207003, pNext: ?*const anyopaque = null, waitSemaphoreValueCount: u32 = 0, pWaitSemaphoreValues: ?*const u64 = null, signalSemaphoreValueCount: u32 = 0, pSignalSemaphoreValues: ?*const u64 = null };

/// How a GPU waits for its peer in the middle of a submission.
pub const Sync = enum {
    /// Timeline semaphores that the CPU signals. Semaphores are waited for between command buffers, so every wait begins
    /// another one, and the operating system schedules it.
    semaphore,
    /// Events that the CPU sets while command buffers wait for them. The GPU polls these itself, which is much faster, but
    /// VUID-vkSetEvent-event-09543 forbids it: a driver need not make progress then.
    event,
};

/// Bytes the system can still commit (RAM plus pagefile). On Windows this also limits GPU memory. Null if unknown.
pub fn commitAvailable() ?u64 {
    if (builtin.os.tag != .windows) return null;
    const Status = extern struct { len: u32 = 64, load: u32 = 0, phys: u64 = 0, phys_free: u64 = 0, commit: u64 = 0, commit_free: u64 = 0, virt: u64 = 0, virt_free: u64 = 0, extended: u64 = 0 };
    const win = struct {
        extern "kernel32" fn GlobalMemoryStatusEx(*Status) callconv(.winapi) i32;
    };
    var s = Status{};
    return if (win.GlobalMemoryStatusEx(&s) != 0) s.commit_free else null;
}

/// A byte range of a Vulkan buffer.
pub const Span = struct {
    buf: rt.VkBuffer = 0,
    off: u64 = 0,
    len: u64 = 0,

    pub fn sub(s: Span, off: u64, len: u64) Span {
        std.debug.assert(off + len <= s.len);
        return .{ .buf = s.buf, .off = s.off + off, .len = len };
    }
};

/// Host pages visible to the CPU and to every GPU that imported them.
pub const HostMem = struct {
    bytes: []align(HOST_ALIGN) u8,

    pub fn alloc(n: usize) Allocator.Error!HostMem {
        const m = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(HOST_ALIGN), std.mem.alignForward(usize, n, HOST_ALIGN));
        @memset(m, 0);
        return .{ .bytes = m };
    }
    pub fn free(self: *HostMem) void {
        std.heap.page_allocator.free(self.bytes);
        self.* = undefined;
    }
    pub fn slice(self: HostMem, comptime T: type, off: usize, n: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, self.bytes[off..][0 .. n * @sizeOf(T)]));
    }
};

pub const Gpu = struct {
    gpa: Allocator,
    ctx: rt.Context,
    blocks: std.ArrayList(struct { buf: rt.VkBuffer, mem: rt.VkDeviceMemory, size: u64, used: u64 }) = .empty,
    imports: std.ArrayList(struct { buf: rt.VkBuffer, mem: rt.VkDeviceMemory }) = .empty,
    pipes: std.ArrayList(rt.Pipeline) = .empty,
    vram_used: u64 = 0,
    /// Runs blocking copies.
    mover: ?Cmd = null,
    /// Host memory for `upload` and `download`.
    stage: ?struct { host: HostMem, span: Span } = null,
    vkGetMemoryHostPointerProperties: *const fn (rt.VkDevice, u32, *const anyopaque, *HostPointerProps) callconv(.c) i32,
    vkCmdDispatchIndirect: *const fn (rt.VkCommandBuffer, rt.VkBuffer, u64) callconv(.c) void,
    vkCmdFillBuffer: *const fn (rt.VkCommandBuffer, rt.VkBuffer, u64, u64, u32) callconv(.c) void,
    vkCreateEvent: *const fn (rt.VkDevice, *const EventInfo, ?*const anyopaque, *VkEvent) callconv(.c) i32,
    vkDestroyEvent: *const fn (rt.VkDevice, VkEvent, ?*const anyopaque) callconv(.c) void,
    vkGetEventStatus: *const fn (rt.VkDevice, VkEvent) callconv(.c) i32,
    vkSetEvent: *const fn (rt.VkDevice, VkEvent) callconv(.c) i32,
    vkResetEvent: *const fn (rt.VkDevice, VkEvent) callconv(.c) i32,
    vkCreateSemaphore: *const fn (rt.VkDevice, *const SemaphoreInfo, ?*const anyopaque, *u64) callconv(.c) i32,
    vkDestroySemaphore: *const fn (rt.VkDevice, u64, ?*const anyopaque) callconv(.c) void,
    vkSignalSemaphore: *const fn (rt.VkDevice, *const SemaphoreSignalInfo) callconv(.c) i32,
    vkCmdSetEvent: *const fn (rt.VkCommandBuffer, VkEvent, u32) callconv(.c) void,
    /// Null without cooperative matrices.
    vkCmdSetEvent2: ?*const fn (rt.VkCommandBuffer, VkEvent, *const DependencyInfo) callconv(.c) void,
    vkCmdWaitEvents: *const fn (rt.VkCommandBuffer, u32, [*]const VkEvent, u32, u32, u32, ?*const rt.VkMemoryBarrier, u32, ?*const anyopaque, u32, ?*const anyopaque) callconv(.c) void,
    vkCreateQueryPool: *const fn (rt.VkDevice, *const QueryPoolInfo, ?*const anyopaque, *u64) callconv(.c) i32,
    vkDestroyQueryPool: *const fn (rt.VkDevice, u64, ?*const anyopaque) callconv(.c) void,
    vkCmdResetQueryPool: *const fn (rt.VkCommandBuffer, u64, u32, u32) callconv(.c) void,
    vkCmdWriteTimestamp: *const fn (rt.VkCommandBuffer, u32, u64, u32) callconv(.c) void,
    vkGetQueryPoolResults: *const fn (rt.VkDevice, u64, u32, u32, usize, *anyopaque, u64, u32) callconv(.c) i32,

    pub fn init(gpa: Allocator, index: usize) !Gpu {
        var ctx = try rt.Context.initOpts(gpa, .{ .device_index = index, .import_host_memory = true, .matrices = true });
        errdefer ctx.deinit();
        return .{
            .gpa = gpa,
            .ctx = ctx,
            .vkGetMemoryHostPointerProperties = try ctx.deviceProc(@FieldType(Gpu, "vkGetMemoryHostPointerProperties"), "vkGetMemoryHostPointerPropertiesEXT"),
            .vkCmdDispatchIndirect = try ctx.deviceProc(@FieldType(Gpu, "vkCmdDispatchIndirect"), "vkCmdDispatchIndirect"),
            .vkCmdFillBuffer = try ctx.deviceProc(@FieldType(Gpu, "vkCmdFillBuffer"), "vkCmdFillBuffer"),
            .vkCreateEvent = try ctx.deviceProc(@FieldType(Gpu, "vkCreateEvent"), "vkCreateEvent"),
            .vkDestroyEvent = try ctx.deviceProc(@FieldType(Gpu, "vkDestroyEvent"), "vkDestroyEvent"),
            .vkGetEventStatus = try ctx.deviceProc(@FieldType(Gpu, "vkGetEventStatus"), "vkGetEventStatus"),
            .vkSetEvent = try ctx.deviceProc(@FieldType(Gpu, "vkSetEvent"), "vkSetEvent"),
            .vkResetEvent = try ctx.deviceProc(@FieldType(Gpu, "vkResetEvent"), "vkResetEvent"),
            .vkCreateSemaphore = try ctx.deviceProc(@FieldType(Gpu, "vkCreateSemaphore"), "vkCreateSemaphore"),
            .vkDestroySemaphore = try ctx.deviceProc(@FieldType(Gpu, "vkDestroySemaphore"), "vkDestroySemaphore"),
            .vkSignalSemaphore = try ctx.deviceProc(@FieldType(Gpu, "vkSignalSemaphore"), "vkSignalSemaphore"),
            .vkCmdSetEvent = try ctx.deviceProc(@FieldType(Gpu, "vkCmdSetEvent"), "vkCmdSetEvent"),
            .vkCmdSetEvent2 = if (ctx.matrices) try ctx.deviceProc(@typeInfo(@FieldType(Gpu, "vkCmdSetEvent2")).optional.child, "vkCmdSetEvent2KHR") else null,
            .vkCmdWaitEvents = try ctx.deviceProc(@FieldType(Gpu, "vkCmdWaitEvents"), "vkCmdWaitEvents"),
            .vkCreateQueryPool = try ctx.deviceProc(@FieldType(Gpu, "vkCreateQueryPool"), "vkCreateQueryPool"),
            .vkDestroyQueryPool = try ctx.deviceProc(@FieldType(Gpu, "vkDestroyQueryPool"), "vkDestroyQueryPool"),
            .vkCmdResetQueryPool = try ctx.deviceProc(@FieldType(Gpu, "vkCmdResetQueryPool"), "vkCmdResetQueryPool"),
            .vkCmdWriteTimestamp = try ctx.deviceProc(@FieldType(Gpu, "vkCmdWriteTimestamp"), "vkCmdWriteTimestamp"),
            .vkGetQueryPoolResults = try ctx.deviceProc(@FieldType(Gpu, "vkGetQueryPoolResults"), "vkGetQueryPoolResults"),
        };
    }

    /// Frees every span, import and pipeline. All `Cmd`s must be gone.
    pub fn deinit(self: *Gpu) void {
        _ = self.ctx.vkQueueWaitIdle(self.ctx.queue);
        if (self.mover) |*c| c.deinit();
        self.freeStage();
        for (self.pipes.items) |*p| p.deinit(&self.ctx);
        self.pipes.deinit(self.gpa);
        for (self.blocks.items) |b| {
            self.ctx.vkDestroyBuffer(self.ctx.device, b.buf, null);
            self.ctx.vkFreeMemory(self.ctx.device, b.mem, null);
        }
        self.blocks.deinit(self.gpa);
        for (self.imports.items) |b| {
            self.ctx.vkDestroyBuffer(self.ctx.device, b.buf, null);
            self.ctx.vkFreeMemory(self.ctx.device, b.mem, null);
        }
        self.imports.deinit(self.gpa);
        self.ctx.deinit();
        self.* = undefined;
    }

    /// Sub-allocates device-local memory (256-byte aligned, never freed individually).
    pub fn alloc(self: *Gpu, bytes: u64) !Span {
        const need = std.mem.alignForward(u64, @max(bytes, 16), 256);
        for (self.blocks.items) |*b| if (b.size - b.used >= need) {
            defer b.used += need;
            return .{ .buf = b.buf, .off = b.used, .len = need };
        };
        const c = &self.ctx;
        const size = @max(BLOCK_BYTES, need);
        var buf: rt.VkBuffer = 0;
        if (c.vkCreateBuffer(c.device, &.{ .size = size, .usage = USAGE }, null, &buf) != rt.VK_SUCCESS) return error.VulkanFailed;
        errdefer c.vkDestroyBuffer(c.device, buf, null);
        var req: rt.VkMemoryRequirements = undefined;
        c.vkGetBufferMemoryRequirements(c.device, buf, &req);
        var mem: rt.VkDeviceMemory = 0;
        const mt = try c.findMemoryType(req.memoryTypeBits, rt.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (c.vkAllocateMemory(c.device, &.{ .allocationSize = req.size, .memoryTypeIndex = mt }, null, &mem) != rt.VK_SUCCESS) {
            std.debug.print("{s}: {d} MiB in use, cannot allocate {d} MiB more\n", .{ c.deviceName(), self.vram_used >> 20, size >> 20 });
            return error.OutOfDeviceMemory;
        }
        errdefer c.vkFreeMemory(c.device, mem, null);
        if (c.vkBindBufferMemory(c.device, buf, mem, 0) != rt.VK_SUCCESS) return error.VulkanFailed;
        try self.blocks.append(self.gpa, .{ .buf = buf, .mem = mem, .size = size, .used = need });
        self.vram_used += size;
        return .{ .buf = buf, .off = 0, .len = need };
    }

    /// Forgets all sub-allocations; the memory stays reserved for new ones.
    pub fn reset(self: *Gpu) void {
        for (self.blocks.items) |*b| b.used = 0;
    }

    /// Makes host pages accessible to this GPU as a storage buffer.
    pub fn import(self: *Gpu, host: HostMem) !Span {
        const c = &self.ctx;
        const ext = ExternalBufferInfo{};
        var buf: rt.VkBuffer = 0;
        if (c.vkCreateBuffer(c.device, &.{ .pNext = &ext, .size = host.bytes.len, .usage = USAGE }, null, &buf) != rt.VK_SUCCESS) return error.VulkanFailed;
        errdefer c.vkDestroyBuffer(c.device, buf, null);
        var req: rt.VkMemoryRequirements = undefined;
        c.vkGetBufferMemoryRequirements(c.device, buf, &req);
        var props = HostPointerProps{};
        if (self.vkGetMemoryHostPointerProperties(c.device, HOST_POINTER_BIT, host.bytes.ptr, &props) != rt.VK_SUCCESS) return error.HostImportFailed;
        const mt = try c.findMemoryType(req.memoryTypeBits & props.memoryTypeBits, rt.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | rt.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        const imp = ImportHostInfo{ .ptr = host.bytes.ptr };
        var mem: rt.VkDeviceMemory = 0;
        if (c.vkAllocateMemory(c.device, &.{ .pNext = &imp, .allocationSize = host.bytes.len, .memoryTypeIndex = mt }, null, &mem) != rt.VK_SUCCESS) return error.HostImportFailed;
        errdefer c.vkFreeMemory(c.device, mem, null);
        if (c.vkBindBufferMemory(c.device, buf, mem, 0) != rt.VK_SUCCESS) return error.VulkanFailed;
        try self.imports.append(self.gpa, .{ .buf = buf, .mem = mem });
        return .{ .buf = buf, .off = 0, .len = host.bytes.len };
    }

    /// Undoes `import`; required before the host pages are freed. No submission may be using them.
    pub fn release(self: *Gpu, s: Span) void {
        for (self.imports.items, 0..) |b, i| if (b.buf == s.buf) {
            self.ctx.vkDestroyBuffer(self.ctx.device, b.buf, null);
            self.ctx.vkFreeMemory(self.ctx.device, b.mem, null);
            _ = self.imports.swapRemove(i);
            return;
        };
    }

    pub const STAGE_BYTES = 32 << 20;

    fn staging(self: *Gpu) !*@typeInfo(@FieldType(Gpu, "stage")).optional.child {
        if (self.stage == null) {
            var host = try HostMem.alloc(STAGE_BYTES);
            errdefer host.free();
            const span = try self.import(host);
            errdefer self.release(span);
            self.stage = .{ .host = host, .span = span };
        }
        return &self.stage.?;
    }

    /// Gives the memory of `upload` and `download` back until one of them needs it again.
    pub fn freeStage(self: *Gpu) void {
        if (self.stage) |*s| {
            self.release(s.span);
            s.host.free();
        }
        self.stage = null;
    }

    /// Starts recording blocking copies.
    fn move(self: *Gpu) !*Cmd {
        if (self.mover == null) self.mover = try Cmd.init(self, .{ .max_sets = 1 });
        const c = &self.mover.?;
        try c.begin();
        return c;
    }

    /// Blocking copy into device memory. `bytes.len` must be a multiple of 4.
    pub fn upload(self: *Gpu, dst: Span, bytes: []const u8) !void {
        const s = try self.staging();
        var off: usize = 0;
        while (off < bytes.len) {
            const n = @min(bytes.len - off, STAGE_BYTES);
            @memcpy(s.host.bytes[0..n], bytes[off..][0..n]);
            const c = try self.move();
            c.copy(s.span.sub(0, n), dst.sub(off, n));
            c.barrier();
            try c.end();
            try c.run();
            off += n;
        }
    }

    pub fn download(self: *Gpu, src: Span, bytes: []u8) !void {
        const s = try self.staging();
        var off: usize = 0;
        while (off < bytes.len) {
            const n = @min(bytes.len - off, STAGE_BYTES);
            const c = try self.move();
            c.barrier();
            c.copy(src.sub(off, n), s.span.sub(0, n));
            c.barrier();
            try c.end();
            try c.run();
            @memcpy(bytes[off..][0..n], s.host.bytes[0..n]);
            off += n;
        }
    }

    /// Blocking device-side copies `{ source, destination }`.
    pub fn copyNow(self: *Gpu, pairs: []const [2]Span) !void {
        const c = try self.move();
        c.barrier();
        for (pairs) |p| c.copy(p[0], p[1]);
        c.barrier();
        try c.end();
        try c.run();
    }

    /// Zeroes a span on the device.
    pub fn clear(self: *Gpu, dst: Span) !void {
        const c = try self.move();
        self.vkCmdFillBuffer(c.buf, dst.buf, dst.off, dst.len, 0);
        c.barrier();
        try c.end();
        try c.run();
    }

    pub fn pipeline(self: *Gpu, name: []const u8, src: []const u8, defs: []const sl.Def) !rt.Pipeline {
        var sh = try sl.compile(self.gpa, name, src, defs);
        defer sh.deinit(self.gpa);
        const p = self.ctx.createPipeline(sh.words, sh.bindings, sh.push_bytes) catch |e| {
            std.debug.print("pipeline '{s}' rejected by {s}: {s}\n", .{ name, self.ctx.deviceName(), @errorName(e) });
            return e;
        };
        try self.pipes.append(self.gpa, p);
        return p;
    }
};

pub const Cmd = struct {
    gpu: *Gpu,
    pool: rt.VkCommandPool = 0,
    /// The part being recorded.
    buf: rt.VkCommandBuffer = null,
    /// Command buffers that run one after the other: `n_part` recorded ones, then spare ones. All but the first wait until
    /// the timeline semaphore of the submission has advanced by `after`.
    parts: std.ArrayList(struct { buf: rt.VkCommandBuffer, after: u64 = 0 }) = .empty,
    n_part: usize = 0,
    /// Of the waits recorded next.
    how: Sync = .event,
    desc: rt.VkDescriptorPool = 0,
    fence: rt.VkFence = 0,
    queries: u64 = 0,
    n_query: u32 = 0,
    labels: std.ArrayList([]const u8) = .empty,
    profile: bool = false,
    n_dispatch: u32 = 0,
    /// Submitted, and not known to have finished.
    pending: bool = false,

    pub const Options = struct { max_sets: u32 = 2048, profile: bool = false };

    pub fn init(gpu: *Gpu, o: Options) !Cmd {
        const c = &gpu.ctx;
        var self: Cmd = .{ .gpu = gpu, .profile = o.profile };
        errdefer self.deinit();
        if (c.vkCreateCommandPool(c.device, &.{ .queueFamilyIndex = c.queue_family }, null, &self.pool) != rt.VK_SUCCESS) return error.VulkanFailed;
        try self.addPart();
        const ps = rt.VkDescriptorPoolSize{ .descriptorCount = o.max_sets * 8 };
        if (c.vkCreateDescriptorPool(c.device, &.{ .maxSets = o.max_sets, .pPoolSizes = &ps }, null, &self.desc) != rt.VK_SUCCESS) return error.VulkanFailed;
        if (c.vkCreateFence(c.device, &.{}, null, &self.fence) != rt.VK_SUCCESS) return error.VulkanFailed;
        if (o.profile and gpu.vkCreateQueryPool(c.device, &.{ .queryCount = 8192 }, null, &self.queries) != rt.VK_SUCCESS) return error.VulkanFailed;
        return self;
    }

    pub fn deinit(self: *Cmd) void {
        const c = &self.gpu.ctx;
        self.wait() catch {
            _ = c.vkQueueWaitIdle(c.queue);
        };
        if (self.queries != 0) self.gpu.vkDestroyQueryPool(c.device, self.queries, null);
        if (self.fence != 0) c.vkDestroyFence(c.device, self.fence, null);
        if (self.desc != 0) c.vkDestroyDescriptorPool(c.device, self.desc, null);
        if (self.pool != 0) c.vkDestroyCommandPool(c.device, self.pool, null);
        self.parts.deinit(self.gpu.gpa);
        self.labels.deinit(self.gpu.gpa);
        self.* = undefined;
    }

    fn addPart(self: *Cmd) !void {
        const c = &self.gpu.ctx;
        const p = try self.parts.addOne(self.gpu.gpa);
        errdefer _ = self.parts.pop();
        p.* = .{ .buf = null };
        if (c.vkAllocateCommandBuffers(c.device, &.{ .commandPool = self.pool }, &p.buf) != rt.VK_SUCCESS) return error.VulkanFailed;
    }

    fn beginPart(self: *Cmd, after: u64) !void {
        if (self.n_part == self.parts.items.len) try self.addPart();
        const p = &self.parts.items[self.n_part];
        p.after = after;
        if (self.gpu.ctx.vkBeginCommandBuffer(p.buf, &.{ .flags = 0 }) != rt.VK_SUCCESS) return error.VulkanFailed;
        self.buf = p.buf;
        self.n_part += 1;
    }

    /// Lets the commands recorded next wait until the semaphore passed to `submitGated` has advanced by `after`.
    pub fn pause(self: *Cmd, after: u64) !void {
        try self.end();
        try self.beginPart(after);
    }

    pub fn begin(self: *Cmd) !void {
        try self.wait();
        const c = &self.gpu.ctx;
        if (c.vkResetDescriptorPool(c.device, self.desc, 0) != rt.VK_SUCCESS) return error.VulkanFailed;
        self.n_part = 0;
        try self.beginPart(0);
        self.n_dispatch = 0;
        self.n_query = 0;
        self.labels.clearRetainingCapacity();
        if (self.profile) {
            self.gpu.vkCmdResetQueryPool(self.buf, self.queries, 0, 8192);
            try self.mark("begin");
        }
    }

    pub fn end(self: *Cmd) !void {
        if (self.gpu.ctx.vkEndCommandBuffer(self.buf) != rt.VK_SUCCESS) return error.VulkanFailed;
    }

    /// Profiling only: attributes the GPU time since the previous mark to `label`.
    pub fn mark(self: *Cmd, label: []const u8) !void {
        if (!self.profile or self.n_query >= 8192) return;
        self.gpu.vkCmdWriteTimestamp(self.buf, 0x2000, self.queries, self.n_query); // BOTTOM_OF_PIPE
        self.n_query += 1;
        try self.labels.append(self.gpu.gpa, label);
    }

    /// Raw timestamps, one per mark.
    pub fn timestamps(self: *Cmd, out: []u64) ![]u64 {
        try self.wait();
        const n = self.n_query;
        if (self.gpu.vkGetQueryPoolResults(self.gpu.ctx.device, self.queries, 0, n, n * 8, out.ptr, 8, 3) != rt.VK_SUCCESS) return error.VulkanFailed;
        return out[0..n];
    }

    fn bind(self: *Cmd, pipe: *const rt.Pipeline, spans: []const Span, push: []const u8) !void {
        const c = &self.gpu.ctx;
        if (spans.len != pipe.num_bindings or push.len != pipe.push_bytes) return error.BindingMismatch;
        var ds: rt.VkDescriptorSet = 0;
        if (c.vkAllocateDescriptorSets(c.device, &.{ .descriptorPool = self.desc, .pSetLayouts = &pipe.dsl }, &ds) != rt.VK_SUCCESS) return error.OutOfDescriptors;
        var infos: [rt.MAX_BINDINGS]rt.VkDescriptorBufferInfo = undefined;
        var writes: [rt.MAX_BINDINGS]rt.VkWriteDescriptorSet = undefined;
        for (spans, 0..) |s, i| {
            infos[i] = .{ .buffer = s.buf, .offset = s.off, .range = s.len };
            writes[i] = .{ .dstSet = ds, .dstBinding = @intCast(i), .pBufferInfo = &infos[i] };
        }
        c.vkUpdateDescriptorSets(c.device, @intCast(spans.len), &writes, 0, null);
        c.vkCmdBindPipeline(self.buf, rt.VK_PIPELINE_BIND_POINT_COMPUTE, pipe.handle);
        c.vkCmdBindDescriptorSets(self.buf, rt.VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, null);
        if (push.len > 0) c.vkCmdPushConstants(self.buf, pipe.layout, rt.VK_SHADER_STAGE_COMPUTE_BIT, 0, @intCast(push.len), push.ptr);
        self.n_dispatch += 1;
    }

    pub fn dispatch(self: *Cmd, pipe: *const rt.Pipeline, spans: []const Span, push: []const u8, g: [3]u32) !void {
        try self.bind(pipe, spans, push);
        self.gpu.ctx.vkCmdDispatch(self.buf, g[0], g[1], g[2]);
    }

    /// Group counts come from three `u32` at the start of `args`.
    pub fn dispatchIndirect(self: *Cmd, pipe: *const rt.Pipeline, spans: []const Span, push: []const u8, args: Span) !void {
        try self.bind(pipe, spans, push);
        self.gpu.vkCmdDispatchIndirect(self.buf, args.buf, args.off);
    }

    pub fn copy(self: *Cmd, src: Span, dst: Span) void {
        const region = rt.VkBufferCopy{ .srcOffset = src.off, .dstOffset = dst.off, .size = @min(src.len, dst.len) };
        self.gpu.ctx.vkCmdCopyBuffer(self.buf, src.buf, dst.buf, 1, &region);
    }

    /// Full compute/transfer/indirect/host dependency between everything before and after.
    pub fn barrier(self: *Cmd) void {
        const b = rt.VkMemoryBarrier{
            .srcAccessMask = rt.VK_ACCESS_SHADER_WRITE_BIT | rt.VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = rt.VK_ACCESS_SHADER_READ_BIT | rt.VK_ACCESS_SHADER_WRITE_BIT | rt.VK_ACCESS_TRANSFER_READ_BIT | rt.VK_ACCESS_TRANSFER_WRITE_BIT | 0x1 | 0x2000,
        };
        const stages = rt.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | rt.VK_PIPELINE_STAGE_TRANSFER_BIT;
        self.gpu.ctx.vkCmdPipelineBarrier(self.buf, stages, stages | 0x2 | 0x4000, 0, 1, &b, 0, null, 0, null);
    }

    /// Shader-to-shader dependency only (the common case inside a layer).
    pub fn sync(self: *Cmd) void {
        const b = rt.VkMemoryBarrier{ .srcAccessMask = rt.VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = rt.VK_ACCESS_SHADER_READ_BIT | rt.VK_ACCESS_SHADER_WRITE_BIT };
        const st = rt.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        self.gpu.ctx.vkCmdPipelineBarrier(self.buf, st, st, 0, 1, &b, 0, null, 0, null);
    }

    /// Submits the recorded work, once the last submission of it has finished.
    pub fn submit(self: *Cmd) !void {
        return self.submitGated(0, 0);
    }

    /// Like `submit`. Pauses wait for `gate`, a timeline semaphore, to advance from `base`.
    pub fn submitGated(self: *Cmd, gate: u64, base: u64) !void {
        try self.wait();
        const n = self.n_part;
        std.debug.assert(n == 1 or gate != 0);
        const gpa = self.gpu.gpa;
        const infos = try gpa.alloc(rt.VkSubmitInfo, n);
        defer gpa.free(infos);
        const timeline = try gpa.alloc(TimelineSubmitInfo, n);
        defer gpa.free(timeline);
        const values = try gpa.alloc(u64, n);
        defer gpa.free(values);
        const stages: u32 = rt.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | rt.VK_PIPELINE_STAGE_TRANSFER_BIT;
        for (infos, timeline, values, self.parts.items[0..n], 0..) |*info, *t, *v, *p, i| {
            info.* = .{ .pCommandBuffers = &p.buf };
            if (i == 0) continue;
            v.* = base + p.after;
            t.* = .{ .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = v };
            info.pNext = t;
            info.waitSemaphoreCount = 1;
            info.pWaitSemaphores = &gate;
            info.pWaitDstStageMask = &stages;
        }
        const c = &self.gpu.ctx;
        if (c.vkResetFences(c.device, 1, &self.fence) != rt.VK_SUCCESS) return error.VulkanFailed;
        const rc = c.vkQueueSubmit(c.queue, @intCast(n), &infos[0], self.fence);
        if (rc != rt.VK_SUCCESS) {
            std.debug.print("{s}: submit failed with {d}\n", .{ c.deviceName(), rc });
            return if (rc == -4) error.DeviceLost else error.VulkanFailed;
        }
        self.pending = true;
    }

    /// After a timeout the work may still be running, so the command buffer stays unusable until a later wait succeeds.
    pub fn wait(self: *Cmd) !void {
        if (!self.pending) return;
        const c = &self.gpu.ctx;
        const rc = c.vkWaitForFences(c.device, 1, &self.fence, 1, 20 * std.time.ns_per_s);
        if (rc == rt.VK_SUCCESS or rc == -4) self.pending = false; // nothing runs on a lost device
        return switch (rc) {
            rt.VK_SUCCESS => {},
            -4 => error.DeviceLost,
            2 => error.FenceTimeout,
            else => error.VulkanFailed,
        };
    }

    /// Makes shader writes visible to transfers, ends recording, submits and waits.
    pub fn finishAndRun(self: *Cmd) !void {
        self.barrier();
        try self.end();
        try self.run();
    }

    pub fn run(self: *Cmd) !void {
        try self.submit();
        try self.wait();
    }
};

/// Shared-host all-reduce state for two GPUs.
pub const AllReduce = struct {
    gpa: Allocator,
    gpus: *[2]Gpu,
    host: HostMem,
    spans: [2]Span,
    put_full: [2]rt.Pipeline,
    put_half: [2]rt.Pipeline,
    get_half: [2]rt.Pipeline,
    /// Bytes of the largest partial.
    slot: usize,
    /// Per GPU and reduction: set by the GPU when its partial is in host memory / set by the CPU when the peer's is.
    ready: [2][]VkEvent,
    go: [2][]VkEvent,
    /// Per GPU: a timeline semaphore that the CPU advances by one for each reduction of the peer.
    gate: [2]u64 = .{ 0, 0 },
    /// Value of the semaphores before the current submission.
    base: u64 = 0,
    /// Reductions of the current submission, and how many each GPU has published.
    ops: usize = 0,
    timeout_ms: u32 = 10_000,
    seen: [2]usize = .{ 0, 0 },

    const EVENT_SET: i32 = 3;
    const EVENT_RESET: i32 = 4;
    const HOST_STAGE: u32 = 0x4000;
    const HOST_READ: u32 = 0x2000;
    const HOST_WRITE: u32 = 0x4000;

    const src_put =
        \\local 64;
        \\push { uint n4; };
        \\buffer(0) readonly vec4 a[];
        \\buffer(1) vec4 h[];
        \\void main() { const uint i = gid.x; if (i < n4) { h[i] = a[i]; } }
    ;

    /// Few workgroups, each with many values: enough to keep the link busy, and the others are free for products that run
    /// at the same time.
    const LANES = 64 * 32;

    const src_put_half =
        \\local 64;
        \\push { uint n4; };
        \\buffer(0) readonly vec4 a[];
        \\buffer(1) uvec2 h[];
        \\void main() {
        \\  for (uint i = gid.x; i < n4; i += 4 * LANES) {
        \\#rep k 4
        \\    const vec4 v$k = clamp(a[min(i + $k * LANES, n4 - 1)], vec4(-65504.0), vec4(65504.0));
        \\#end
        \\#rep k 4
        \\    if (i + $k * LANES < n4) { h[i + $k * LANES] = uvec2(packHalf2x16(v$k.xy), packHalf2x16(v$k.zw)); }
        \\#end
        \\  }
        \\}
    ;

    const src_get_half =
        \\local 64;
        \\push { uint n4; };
        \\buffer(0) readonly uvec2 h[];
        \\buffer(1) vec4 a[];
        \\void main() {
        \\  for (uint i = gid.x; i < n4; i += 4 * LANES) {
        \\#rep k 4
        \\    const uvec2 w$k = h[min(i + $k * LANES, n4 - 1)];
        \\#end
        \\#rep k 4
        \\    if (i + $k * LANES < n4) { a[i + $k * LANES] = vec4(unpackHalf2x16(w$k.x).x, unpackHalf2x16(w$k.x).y, unpackHalf2x16(w$k.y).x, unpackHalf2x16(w$k.y).y); }
        \\#end
        \\  }
        \\}
    ;

    pub const Precision = enum { full, half };

    /// `max_bytes` is the size of the largest partial as it is sent, `max_ops` the largest number of reductions in one
    /// submission.
    pub fn init(gpa: Allocator, gpus: *[2]Gpu, max_bytes: usize, max_ops: usize) !AllReduce {
        const slot = std.mem.alignForward(usize, max_bytes, 4096);
        var self: AllReduce = .{ .gpa = gpa, .gpus = gpus, .host = try HostMem.alloc(4 * slot), .spans = @splat(.{}), .put_full = undefined, .put_half = undefined, .get_half = undefined, .slot = slot, .ready = .{ &.{}, &.{} }, .go = .{ &.{}, &.{} } };
        errdefer self.deinit();
        const lanes = [_]sl.Def{.{ "LANES", std.fmt.comptimePrint("{d}", .{LANES}) }};
        for (gpus, 0..) |*g, i| {
            self.spans[i] = try g.import(self.host);
            self.put_full[i] = try g.pipeline("ar_put", src_put, &.{});
            self.put_half[i] = try g.pipeline("ar_put_half", src_put_half, &lanes);
            self.get_half[i] = try g.pipeline("ar_get_half", src_get_half, &lanes);
            if (g.vkCreateSemaphore(g.ctx.device, &.{ .pNext = &SemaphoreTypeInfo{} }, null, &self.gate[i]) != rt.VK_SUCCESS) return error.VulkanFailed;
            for ([_]*[]VkEvent{ &self.ready[i], &self.go[i] }) |list| {
                list.* = try gpa.alloc(VkEvent, max_ops);
                @memset(list.*, 0);
                for (list.*) |*e| if (g.vkCreateEvent(g.ctx.device, &.{}, null, e) != rt.VK_SUCCESS) return error.VulkanFailed;
            }
        }
        return self;
    }

    /// No submission may be in flight.
    pub fn deinit(self: *AllReduce) void {
        for (self.gpus, self.spans, self.gate) |*g, s, gate| {
            g.release(s);
            if (gate != 0) g.vkDestroySemaphore(g.ctx.device, gate, null);
        }
        for (self.gpus, 0..) |*g, i| for ([_][]VkEvent{ self.ready[i], self.go[i] }) |list| {
            for (list) |e| if (e != 0) g.vkDestroyEvent(g.ctx.device, e, null);
            self.gpa.free(list);
        };
        self.host.free();
        self.* = undefined;
    }

    /// Records reduction `idx` (0, 1, 2, … within a submission): `put`, `publish`, `receive` and `theirs`. The returned span holds the
    /// peer's partial and is readable by shaders. `partial` must already be visible to shaders.
    pub fn exchange(self: *AllReduce, cmd: *Cmd, me: usize, idx: u32, partial: Span, n: u32, precision: Precision) !Span {
        try self.put(cmd, me, idx, partial, n, precision);
        self.publish(cmd, me, idx);
        try self.receive(cmd, me, idx);
        return self.theirs(me, idx, n, precision);
    }

    fn place(self: *AllReduce, me: usize, owner: usize, idx: u32, n: u32, precision: Precision) Span {
        const bytes = @as(u64, n) * @as(u64, if (precision == .half) 2 else 4);
        std.debug.assert(bytes <= self.slot);
        return self.spans[me].sub((owner * 2 + (idx & 1)) * self.slot, bytes);
    }

    /// Values the peer sent in exchange `idx`, readable by shaders after `receive`.
    pub fn theirs(self: *AllReduce, me: usize, idx: u32, n: u32, precision: Precision) Span {
        return self.place(me, 1 - me, idx, n, precision);
    }

    fn groupsOf(n: u32, precision: Precision) [3]u32 {
        const all = (n / 4 + 63) / 64;
        return .{ if (precision == .half) @min(all, LANES / 64) else all, 1, 1 };
    }

    /// Copies `n` values to host memory for exchange `idx`. `half` packs them to FP16, clamped to its range.
    pub fn put(self: *AllReduce, cmd: *Cmd, me: usize, idx: u32, from: Span, n: u32, precision: Precision) !void {
        try cmd.dispatch(if (precision == .half) &self.put_half[me] else &self.put_full[me], &.{ from, self.place(me, me, idx, n, precision) }, std.mem.asBytes(&@as(u32, n / 4)), groupsOf(n, precision));
    }

    /// Copies the `n` values of the peer to device memory.
    pub fn get(self: *AllReduce, cmd: *Cmd, me: usize, idx: u32, to: Span, n: u32, precision: Precision) !void {
        try cmd.dispatch(if (precision == .half) &self.get_half[me] else &self.put_full[me], &.{ self.theirs(me, idx, n, precision), to }, std.mem.asBytes(&@as(u32, n / 4)), groupsOf(n, precision));
    }

    /// Tells the CPU when everything `put` for exchange `idx` is in host memory. With `vkCmdSetEvent2` the GPU goes on in
    /// the meantime, so work recorded between this and `receive` overlaps the transfer.
    pub fn publish(self: *AllReduce, cmd: *Cmd, me: usize, idx: u32) void {
        const g = &self.gpus[me];
        if (g.vkCmdSetEvent2) |set| {
            const b = MemoryBarrier2{ .srcStage = rt.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, .srcAccess = rt.VK_ACCESS_SHADER_WRITE_BIT, .dstStage = HOST_STAGE, .dstAccess = HOST_READ };
            return set(cmd.buf, self.ready[me][idx], &.{ .memory = &b });
        }
        const flush = rt.VkMemoryBarrier{ .srcAccessMask = rt.VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = HOST_READ };
        const cs = rt.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        g.ctx.vkCmdPipelineBarrier(cmd.buf, cs, HOST_STAGE, 0, 1, &flush, 0, null, 0, null);
        g.vkCmdSetEvent(cmd.buf, self.ready[me][idx], 0x10000); // ALL_COMMANDS
    }

    /// Uses exchange `idx` to tell the CPU that everything before is done and visible to it. That is known sooner this way
    /// than from a fence.
    pub fn signal(self: *AllReduce, cmd: *Cmd, me: usize, idx: u32) void {
        cmd.barrier();
        self.publish(cmd, me, idx);
    }

    /// Waits for the peer's values of exchange `idx`, but not for earlier work of this GPU.
    pub fn receive(self: *AllReduce, cmd: *Cmd, me: usize, idx: u32) !void {
        const g = &self.gpus[me];
        const cs = rt.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        const inval = rt.VkMemoryBarrier{ .srcAccessMask = HOST_WRITE, .dstAccessMask = rt.VK_ACCESS_SHADER_READ_BIT };
        switch (cmd.how) {
            .semaphore => {
                try cmd.pause(idx + 1);
                g.ctx.vkCmdPipelineBarrier(cmd.buf, HOST_STAGE, cs, 0, 1, &inval, 0, null, 0, null);
            },
            .event => g.vkCmdWaitEvents(cmd.buf, 1, @ptrCast(&self.go[me][idx]), HOST_STAGE, cs, 1, &inval, 0, null, 0, null),
        }
    }

    /// Submits a command buffer with `ops` reductions to each GPU and forwards the reductions. Returns once all of them are
    /// published; the submissions may still be running. After a failure no GPU is left waiting, and the results are
    /// undefined.
    pub fn run(self: *AllReduce, io: std.Io, cmds: [2]*Cmd, ops: usize) !void {
        for (cmds) |c| try c.wait();
        for (self.gpus, cmds, 0..) |*g, c, i| for (0..ops) |k| {
            if (g.vkResetEvent(g.ctx.device, self.ready[i][k]) != rt.VK_SUCCESS) return error.VulkanFailed;
            if (c.how == .event and g.vkResetEvent(g.ctx.device, self.go[i][k]) != rt.VK_SUCCESS) return error.VulkanFailed;
        };
        self.base += self.ops;
        self.ops = ops;
        self.seen = .{ 0, 0 };
        errdefer {
            for (0..2) |i| for (self.seen[1 - i]..ops) |k| self.pass(cmds[i], i, k) catch {};
            for (cmds) |c| c.wait() catch {};
        }
        for (cmds, self.gate) |c, gate| try c.submitGated(gate, self.base);
        try self.relay(io, cmds);
    }

    /// Lets GPU `to` read what its peer has published in exchange `idx`.
    fn pass(self: *AllReduce, cmd: *const Cmd, to: usize, idx: usize) !void {
        const g = &self.gpus[to];
        if (switch (cmd.how) {
            .semaphore => g.vkSignalSemaphore(g.ctx.device, &.{ .semaphore = self.gate[to], .value = self.base + idx + 1 }),
            .event => g.vkSetEvent(g.ctx.device, self.go[to][idx]),
        } != rt.VK_SUCCESS) return error.VulkanFailed;
    }

    /// Forwards the reductions between the GPUs. Blocks (spinning) until both have published all of them.
    fn relay(self: *AllReduce, io: std.Io, cmds: [2]*Cmd) !void {
        const ops = self.ops;
        const next = &self.seen;
        const t0 = std.Io.Timestamp.now(io, .awake);
        var spins: u32 = 0;
        while (next[0] < ops or next[1] < ops) {
            for (self.gpus, 0..) |*g, i| {
                const k = next[i];
                if (k < ops) switch (g.vkGetEventStatus(g.ctx.device, self.ready[i][k])) {
                    EVENT_SET => {
                        try self.pass(cmds[1 - i], 1 - i, k);
                        next[i] += 1;
                        spins = 0;
                    },
                    EVENT_RESET => {},
                    else => |rc| return if (rc == -4) error.DeviceLost else error.VulkanFailed,
                };
            }
            spins +%= 1;
            if (spins & 0xffff == 0 and t0.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds() > self.timeout_ms) return error.AllReduceTimeout;
            std.atomic.spinLoopHint();
        }
    }
};

const src_add =
    \\local 64;
    \\push { uint n4; };
    \\buffer(0) vec4 a[];
    \\buffer(1) readonly vec4 peer[];
    \\void main() { const uint i = gid.x; if (i < n4) { a[i] = a[i] + peer[i]; } }
;

test "a fence timeout keeps the command buffer in use" {
    const mock = struct {
        var result: i32 = 2;
        fn wait(_: rt.VkDevice, _: u32, _: *const rt.VkFence, _: u32, _: u64) callconv(.c) i32 {
            return result;
        }
    };
    var gpu: Gpu = undefined;
    gpu.ctx.device = null;
    gpu.ctx.device_name_len = 0;
    gpu.ctx.vkWaitForFences = mock.wait;
    var c = Cmd{ .gpu = &gpu, .pending = true };
    for (0..2) |_| try std.testing.expectError(error.FenceTimeout, c.wait());
    try std.testing.expectError(error.FenceTimeout, c.begin());
    mock.result = rt.VK_SUCCESS;
    try c.wait();
    try std.testing.expect(!c.pending);
}

test "timeline semaphore structures match the ABI" {
    if (@sizeOf(usize) != 8) return error.SkipZigTest;
    const abi = @import("abi.zig").expect;
    try abi(SemaphoreTypeInfo, 32, 8, 1000207002, .{ .sType = 0, .pNext = 8, .semaphoreType = 16, .initialValue = 24 });
    try abi(SemaphoreInfo, 24, 8, 9, .{ .sType = 0, .pNext = 8, .flags = 16 });
    try abi(SemaphoreSignalInfo, 32, 8, 1000207005, .{ .sType = 0, .pNext = 8, .semaphore = 16, .value = 24 });
    try abi(TimelineSubmitInfo, 48, 8, 1000207003, .{ .sType = 0, .pNext = 8, .waitSemaphoreValueCount = 16, .pWaitSemaphoreValues = 24, .signalSemaphoreValueCount = 32, .pSignalSemaphoreValues = 40 });
}

/// Checks that neither GPU is left waiting when the other one's submission fails or never publishes, and that both can
/// be used again.
pub fn checkRecovery(gpa: Allocator, io: std.Io, gpus: *[2]Gpu, how: Sync) !void {
    const chain = 4;
    const n = 2048;
    var ar = try AllReduce.init(gpa, gpus, n * 4, chain + 1);
    defer ar.deinit();
    var cmds = [2]Cmd{ try Cmd.init(&gpus[0], .{ .max_sets = 8 }), undefined };
    defer cmds[0].deinit();
    cmds[1] = try Cmd.init(&gpus[1], .{ .max_sets = 8 });
    defer cmds[1].deinit();
    for (gpus, &cmds, 0..) |*g, *c, i| {
        const vec = try g.alloc(n * 4);
        c.how = how;
        try c.begin();
        for (0..chain) |k| _ = try ar.exchange(c, i, @intCast(k), vec.sub(0, n * 4), n, .full);
        try c.end();
    }
    const both = [2]*Cmd{ &cmds[0], &cmds[1] };
    try ar.run(io, both, chain);

    const refuse = struct {
        fn submit(_: rt.VkQueue, _: u32, _: *const rt.VkSubmitInfo, _: rt.VkFence) callconv(.c) i32 {
            return -2;
        }
    }.submit;
    const submit = gpus[1].ctx.vkQueueSubmit;
    gpus[1].ctx.vkQueueSubmit = refuse;
    const refused = ar.run(io, both, chain);
    gpus[1].ctx.vkQueueSubmit = submit;
    if (refused) |_| return error.MissingRejection else |_| {}
    if (cmds[0].pending or cmds[1].pending) return error.StillPending;
    try ar.run(io, both, chain);

    ar.timeout_ms = 100;
    if (ar.run(io, both, chain + 1)) |_| return error.MissingTimeout else |e| if (e != error.AllReduceTimeout) return e;
    if (cmds[0].pending or cmds[1].pending) return error.StillPending;
    ar.timeout_ms = 10_000;
    try ar.run(io, both, chain);
    for (&cmds) |*c| try c.wait();
}

/// Measures correctness and latency of chained all-reduces. Returns microseconds per reduction.
pub fn benchAllReduce(gpa: Allocator, io: std.Io, gpus: *[2]Gpu, n: u32, chain: u32, reps: u32, how: Sync) !struct { us: f64, max_err: f32 } {
    var ar = try AllReduce.init(gpa, gpus, n * 4, chain);
    defer ar.deinit();
    var hosts: [2]HostMem = undefined;
    var cmds: [2]Cmd = undefined;
    var imported: [2]Span = undefined;
    for (gpus, 0..) |*g, i| {
        hosts[i] = try HostMem.alloc(n * 8);
        const hspan = try g.import(hosts[i]);
        imported[i] = hspan;
        const vec = try g.alloc(n * 4);
        const add = try g.pipeline("ar_add", src_add, &.{});
        cmds[i] = try Cmd.init(g, .{ .max_sets = 4 * chain + 8 });
        const c = &cmds[i];
        c.how = how;
        try c.begin();
        c.copy(hspan.sub(0, n * 4), vec);
        c.barrier();
        for (0..chain) |k| {
            const peer = try ar.exchange(c, i, @intCast(k), vec.sub(0, n * 4), n, .full);
            try c.dispatch(&add, &.{ vec, peer }, std.mem.asBytes(&@as(u32, n / 4)), .{ (n / 4 + 63) / 64, 1, 1 });
            c.sync();
        }
        c.barrier();
        c.copy(vec, hspan.sub(n * 4, n * 4));
        c.barrier();
        try c.end();
        for (hosts[i].slice(f32, 0, n), 0..) |*v, j| v.* = @as(f32, @floatFromInt(j % 97)) * (if (i == 0) @as(f32, 0.25) else 0.5);
    }
    defer for (gpus, &cmds, &hosts, imported) |*g, *c, *h, s| {
        c.deinit();
        g.release(s);
        h.free();
    };
    var total_ns: i128 = 0;
    for (0..reps + 1) |r| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        try ar.run(io, .{ &cmds[0], &cmds[1] }, chain);
        for (&cmds) |*c| try c.wait();
        if (r > 0) total_ns += t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    }
    var max_err: f32 = 0;
    const gain = std.math.pow(f32, 2, @floatFromInt(chain - 1));
    for (0..n) |j| {
        const want = @as(f32, @floatFromInt(j % 97)) * 0.75;
        for (0..2) |i| max_err = @max(max_err, @abs(hosts[i].slice(f32, n * 4, n)[j] / gain - want));
    }
    return .{ .us = @as(f64, @floatFromInt(total_ns)) / 1000.0 / @as(f64, @floatFromInt(reps * chain)), .max_err = max_err };
}
