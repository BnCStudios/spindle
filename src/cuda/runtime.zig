//! CUDA compute runtime over the driver API that `loader.zig` binds at run time.
//!
//! As in `vk/runtime.zig`, a `Context` owns the library and the device, and every other object is released with
//! `deinit(ctx)` before its context. All methods make their context current first, so a thread can use several contexts and
//! a context can move between threads.
const std = @import("std");
const loader = @import("loader.zig");
const ptx = @import("ptx.zig");

pub const MAX_DEVICES: usize = 16;

pub const Error = loader.LoadError || error{
    NoGpu,
    InvalidDevice,
    InvalidContext,
    InvalidValue,
    InvalidHandle,
    InvalidBufferSize,
    /// The arguments of a launch do not match the parameters of the kernel, or a dimension is zero.
    InvalidArguments,
    /// The JIT compiler rejected the PTX. `Context.jitLog` has its message.
    InvalidPtx,
    UnsupportedPtx,
    SymbolNotFound,
    NotReady,
    IllegalAddress,
    LaunchFailed,
    LaunchTimeout,
    DeviceLost,
    DriverMismatch,
    OutOfMemory,
    CudaFailed,
};

fn check(result: loader.Result) Error!void {
    return switch (result) {
        loader.SUCCESS => {},
        1 => error.InvalidValue,
        2 => error.OutOfMemory,
        100 => error.NoGpu,
        101 => error.InvalidDevice,
        201, 709 => error.InvalidContext,
        200, 218 => error.InvalidPtx,
        209, 221, 222 => error.UnsupportedPtx,
        214 => error.DeviceLost,
        400 => error.InvalidHandle,
        500 => error.SymbolNotFound,
        600 => error.NotReady,
        700 => error.IllegalAddress,
        702 => error.LaunchTimeout,
        701, 714...719 => error.LaunchFailed,
        803 => error.DriverMismatch,
        else => error.CudaFailed,
    };
}

pub const DeviceInfo = struct {
    /// CUDA ordinal. CUDA sorts the fastest device first, so this can differ from the Vulkan index.
    index: u32 = 0,
    name_buf: [256]u8 = @splat(0),
    vram_bytes: u64 = 0,
    compute_major: u32 = 0,
    compute_minor: u32 = 0,
    sm_count: u32 = 0,
    unified_addressing: bool = false,

    pub fn name(self: *const DeviceInfo) []const u8 {
        return std.mem.sliceTo(&self.name_buf, 0);
    }

    pub fn vramMib(self: *const DeviceInfo) u64 {
        return self.vram_bytes / (1024 * 1024);
    }

    /// Whether the device can run the kernels of `ptx.zig`.
    pub fn supported(self: *const DeviceInfo) bool {
        return self.compute_major * 10 + self.compute_minor >= ptx.target_sm;
    }

    fn query(fns: *const loader.Symbols, index: u32) Error!DeviceInfo {
        var dev: loader.Device = 0;
        try check(fns.cuDeviceGet(&dev, @intCast(index)));
        var info = DeviceInfo{ .index = index };
        // The last byte stays zero.
        try check(fns.cuDeviceGetName(&info.name_buf, info.name_buf.len - 1, dev));
        var bytes: usize = 0;
        try check(fns.cuDeviceTotalMem_v2(&bytes, dev));
        info.vram_bytes = bytes;
        info.compute_major = try attribute(fns, .compute_capability_major, dev);
        info.compute_minor = try attribute(fns, .compute_capability_minor, dev);
        info.sm_count = try attribute(fns, .multiprocessor_count, dev);
        info.unified_addressing = try attribute(fns, .unified_addressing, dev) != 0;
        return info;
    }

    fn attribute(fns: *const loader.Symbols, which: loader.Attribute, dev: loader.Device) Error!u32 {
        var value: i32 = 0;
        try check(fns.cuDeviceGetAttribute(&value, which, dev));
        return std.math.cast(u32, value) orelse error.CudaFailed;
    }
};

fn deviceCount(fns: *const loader.Symbols) Error!u32 {
    var count: i32 = 0;
    try check(fns.cuDeviceGetCount(&count));
    return std.math.cast(u32, count) orelse error.CudaFailed;
}

/// Lists CUDA devices without creating a context. A driver without devices gives 0.
pub fn probeDevices(out: []DeviceInfo) Error!usize {
    var api = try loader.Api.load();
    defer api.close();
    check(api.fns.cuInit(0)) catch |err| return if (err == error.NoGpu) 0 else err;
    const n = @min(try deviceCount(&api.fns), out.len);
    for (out[0..n], 0..) |*info, i| info.* = try DeviceInfo.query(&api.fns, @intCast(i));
    return n;
}

fn checkRange(size: u64, offset: u64, len: u64) Error!void {
    if (offset > size or len > size - offset) return error.InvalidBufferSize;
}

/// Device memory.
pub const Buffer = struct {
    ptr: loader.DevicePtr = 0,
    size: u64 = 0,

    pub fn deinit(self: *Buffer, ctx: *Context) void {
        ctx.drain();
        if (self.ptr != 0) _ = ctx.api.fns.cuMemFree_v2(self.ptr);
        self.* = .{};
    }

    /// Copies from any host memory and returns when `bytes` can be reused.
    pub fn upload(self: *Buffer, ctx: *Context, offset: u64, bytes: []const u8) Error!void {
        try checkRange(self.size, offset, bytes.len);
        if (bytes.len == 0) return;
        try ctx.makeCurrent();
        try check(ctx.api.fns.cuMemcpyHtoD_v2(self.ptr + offset, bytes.ptr, bytes.len));
    }

    /// Does not wait for work in other streams than the default one.
    pub fn download(self: *const Buffer, ctx: *Context, offset: u64, out: []u8) Error!void {
        try checkRange(self.size, offset, out.len);
        if (out.len == 0) return;
        try ctx.makeCurrent();
        try check(ctx.api.fns.cuMemcpyDtoH_v2(out.ptr, self.ptr + offset, out.len));
    }
};

/// Page-locked host memory. The device copies it by DMA without the CPU, which `Stream.upload` and `Stream.download` use.
pub const HostBuffer = struct {
    bytes: []align(64) u8 = &.{},

    pub fn deinit(self: *HostBuffer, ctx: *Context) void {
        ctx.drain();
        if (self.bytes.len != 0) _ = ctx.api.fns.cuMemFreeHost(self.bytes.ptr);
        self.* = .{};
    }
};

/// Commands in one stream run in order. The zero value is the default stream of the context.
pub const Stream = struct {
    handle: loader.StreamHandle = null,

    pub fn deinit(self: *Stream, ctx: *Context) void {
        ctx.drain();
        if (self.handle != null) _ = ctx.api.fns.cuStreamDestroy_v2(self.handle);
        self.* = .{};
    }

    /// Queues a copy. Leave `src` unchanged until the stream or a later event has been synchronized.
    pub fn upload(self: *const Stream, ctx: *Context, dst: *Buffer, dst_offset: u64, src: *const HostBuffer, src_offset: u64, len: usize) Error!void {
        try checkRange(dst.size, dst_offset, len);
        try checkRange(src.bytes.len, src_offset, len);
        if (len == 0) return;
        try ctx.makeCurrent();
        try check(ctx.api.fns.cuMemcpyHtoDAsync_v2(dst.ptr + dst_offset, src.bytes[@intCast(src_offset)..].ptr, len, self.handle));
    }

    /// Queues a copy. `dst` is valid once the stream or a later event has been synchronized.
    pub fn download(self: *const Stream, ctx: *Context, dst: *HostBuffer, dst_offset: u64, src: *const Buffer, src_offset: u64, len: usize) Error!void {
        try checkRange(dst.bytes.len, dst_offset, len);
        try checkRange(src.size, src_offset, len);
        if (len == 0) return;
        try ctx.makeCurrent();
        try check(ctx.api.fns.cuMemcpyDtoHAsync_v2(dst.bytes[@intCast(dst_offset)..].ptr, src.ptr + src_offset, len, self.handle));
    }

    /// Waits for all queued work and reports its errors.
    pub fn synchronize(self: *const Stream, ctx: *Context) Error!void {
        try ctx.makeCurrent();
        try check(ctx.api.fns.cuStreamSynchronize(self.handle));
    }
};

/// A point in a stream, with a device timestamp.
pub const Event = struct {
    handle: loader.EventHandle = null,

    pub fn deinit(self: *Event, ctx: *Context) void {
        ctx.drain();
        if (self.handle != null) _ = ctx.api.fns.cuEventDestroy_v2(self.handle);
        self.* = .{};
    }

    pub fn record(self: *Event, ctx: *Context, stream: *const Stream) Error!void {
        try ctx.makeCurrent();
        try check(ctx.api.fns.cuEventRecord(self.handle, stream.handle));
    }

    pub fn synchronize(self: *const Event, ctx: *Context) Error!void {
        try ctx.makeCurrent();
        try check(ctx.api.fns.cuEventSynchronize(self.handle));
    }

    /// Device time from `start` to this event. Both must have completed, otherwise `error.NotReady`.
    pub fn millisecondsSince(self: *const Event, ctx: *Context, start: *const Event) Error!f32 {
        try ctx.makeCurrent();
        var ms: f32 = 0;
        try check(ctx.api.fns.cuEventElapsedTime(&ms, start.handle, self.handle));
        return ms;
    }
};

pub const Module = struct {
    handle: loader.ModuleHandle = null,

    pub fn deinit(self: *Module, ctx: *Context) void {
        ctx.drain();
        if (self.handle != null) _ = ctx.api.fns.cuModuleUnload(self.handle);
        self.* = .{};
    }

    /// The function is valid until the module is released.
    pub fn function(self: *const Module, ctx: *Context, kernel: *const ptx.Kernel) Error!Function {
        try ctx.makeCurrent();
        var handle: loader.FunctionHandle = null;
        try check(ctx.api.fns.cuModuleGetFunction(&handle, self.handle, kernel.name));
        return .{ .handle = handle, .params = kernel.params };
    }
};

pub const Function = struct {
    handle: loader.FunctionHandle = null,
    params: []const ptx.Param = &.{},
};

/// Blocks per grid and threads per block.
pub const Dims = struct {
    grid: [3]u32,
    block: [3]u32 = .{ ptx.block_threads, 1, 1 },

    /// Enough blocks for one thread per item.
    pub fn threads(n: u32) Dims {
        return .{ .grid = .{ std.math.divCeil(u32, n, ptx.block_threads) catch unreachable, 1, 1 } };
    }

    /// For `ptx.rope_f32`: a row of blocks per head.
    pub fn rope(half: u32, n_head: u32) Dims {
        return .{ .grid = .{ threads(half).grid[0], n_head, 1 } };
    }

    /// One block per row.
    pub fn rows(n: u32) Dims {
        return .{ .grid = .{ n, 1, 1 } };
    }
};

pub const Context = struct {
    api: loader.Api,
    handle: loader.ContextHandle,
    info: DeviceInfo,
    jit_log_buf: [4096]u8 = @splat(0),

    /// Opens device 0, the fastest one, unless `device_index` is given.
    pub fn init(device_index: ?usize) Error!Context {
        var api = try loader.Api.load();
        errdefer api.close();
        try check(api.fns.cuInit(0));
        const index = device_index orelse 0;
        const count = try deviceCount(&api.fns);
        if (count == 0) return error.NoGpu;
        if (index >= count) return error.InvalidDevice;
        const info = try DeviceInfo.query(&api.fns, @intCast(index));
        var dev: loader.Device = 0;
        try check(api.fns.cuDeviceGet(&dev, @intCast(index)));
        var handle: loader.ContextHandle = null;
        try check(api.fns.cuCtxCreate_v2(&handle, 0, dev));
        return .{ .api = api, .handle = handle, .info = info };
    }

    pub fn deinit(self: *Context) void {
        self.drain();
        _ = self.api.fns.cuCtxDestroy_v2(self.handle);
        self.api.close();
        self.* = undefined;
    }

    pub fn deviceName(self: *const Context) []const u8 {
        return self.info.name();
    }

    /// Latest CUDA version that the driver supports, as `major * 1000 + minor * 10`.
    pub fn driverVersion(self: *const Context) Error!u32 {
        var version: i32 = 0;
        try check(self.api.fns.cuDriverGetVersion(&version));
        return std.math.cast(u32, version) orelse error.CudaFailed;
    }

    /// Message of the last failed `createModule`.
    pub fn jitLog(self: *const Context) []const u8 {
        return std.mem.sliceTo(&self.jit_log_buf, 0);
    }

    fn makeCurrent(self: *const Context) Error!void {
        try check(self.api.fns.cuCtxSetCurrent(self.handle));
    }

    /// Waits until nothing uses the object that is about to be released. Errors were or will be reported by `synchronize`.
    fn drain(self: *const Context) void {
        self.makeCurrent() catch return;
        _ = self.api.fns.cuCtxSynchronize();
    }

    /// Waits for all streams of the context.
    pub fn synchronize(self: *Context) Error!void {
        try self.makeCurrent();
        try check(self.api.fns.cuCtxSynchronize());
    }

    pub fn createBuffer(self: *Context, size: u64) Error!Buffer {
        const len = std.math.cast(usize, size) orelse return error.InvalidBufferSize;
        if (len == 0) return error.InvalidBufferSize;
        try self.makeCurrent();
        var ptr: loader.DevicePtr = 0;
        try check(self.api.fns.cuMemAlloc_v2(&ptr, len));
        return .{ .ptr = ptr, .size = size };
    }

    pub const HostOptions = struct {
        /// Faster to write and to upload, but very slow for the CPU to read.
        write_combined: bool = false,
    };

    pub fn createHostBuffer(self: *Context, size: usize, opts: HostOptions) Error!HostBuffer {
        if (size == 0) return error.InvalidBufferSize;
        try self.makeCurrent();
        const flags = loader.HOST_ALLOC_PORTABLE | if (opts.write_combined) loader.HOST_ALLOC_WRITE_COMBINED else 0;
        var raw: ?*anyopaque = null;
        try check(self.api.fns.cuMemHostAlloc(&raw, size, flags));
        const ptr: [*]align(64) u8 = @ptrCast(@alignCast(raw orelse return error.CudaFailed));
        return .{ .bytes = ptr[0..size] };
    }

    pub fn createStream(self: *Context) Error!Stream {
        try self.makeCurrent();
        var stream = Stream{};
        try check(self.api.fns.cuStreamCreate(&stream.handle, 0));
        return stream;
    }

    pub fn createEvent(self: *Context) Error!Event {
        try self.makeCurrent();
        var event = Event{};
        try check(self.api.fns.cuEventCreate(&event.handle, 0));
        return event;
    }

    /// Compiles PTX for this device.
    pub fn createModule(self: *Context, text: [:0]const u8) Error!Module {
        try self.makeCurrent();
        var module = Module{};
        check(self.api.fns.cuModuleLoadData(&module.handle, text.ptr)) catch |err| {
            self.explain(text);
            return err;
        };
        return module;
    }

    /// Repeats a failed compilation for its log.
    fn explain(self: *Context, text: [:0]const u8) void {
        self.jit_log_buf = @splat(0);
        const options = [_]loader.JitOption{ .error_log_buffer, .error_log_buffer_size_bytes };
        // The driver takes the size itself in place of a pointer.
        var values = [_]?*anyopaque{ &self.jit_log_buf, @ptrFromInt(self.jit_log_buf.len - 1) };
        var handle: loader.ModuleHandle = null;
        if (self.api.fns.cuModuleLoadDataEx(&handle, text.ptr, options.len, &options, &values) == loader.SUCCESS) {
            _ = self.api.fns.cuModuleUnload(handle);
        }
    }

    /// Queues a kernel. `args` is a tuple of `Buffer`, `u32` and `f32` values in the order of the kernel's parameters.
    /// The buffers must be as large as the kernel's documentation says.
    pub fn launch(self: *Context, stream: *const Stream, function: *const Function, dims: Dims, args: anytype) Error!void {
        const names = @typeInfo(@TypeOf(args)).@"struct".field_names;
        if (names.len != function.params.len) return error.InvalidArguments;
        for (dims.grid ++ dims.block) |n| if (n == 0) return error.InvalidArguments;
        // The driver reads as many bytes as the parameter has, from the low end.
        var values: [names.len]u64 = undefined;
        var pointers: [names.len]*const anyopaque = undefined;
        inline for (names, 0..) |name, i| {
            const arg = @field(args, name);
            const kind: ptx.Param.Kind = switch (@TypeOf(arg)) {
                Buffer => .ptr,
                u32 => .u32,
                f32 => .f32,
                else => |T| @compileError("unsupported kernel argument type " ++ @typeName(T)),
            };
            if (kind != function.params[i].kind) return error.InvalidArguments;
            values[i] = switch (@TypeOf(arg)) {
                Buffer => arg.ptr,
                f32 => @as(u32, @bitCast(arg)),
                else => arg,
            };
            pointers[i] = &values[i];
        }
        try self.makeCurrent();
        const g = dims.grid;
        const b = dims.block;
        try check(self.api.fns.cuLaunchKernel(function.handle, g[0], g[1], g[2], b[0], b[1], b[2], 0, stream.handle, &pointers, null));
    }
};

comptime {
    // `launch` stores 32-bit arguments in the low half of 64-bit slots.
    std.debug.assert(@import("builtin").cpu.arch.endian() == .little);
}

test "driver results map to distinct errors" {
    const t = std.testing;
    try check(0);
    const cases = .{
        .{ 1, error.InvalidValue },     .{ 2, error.OutOfMemory },      .{ 100, error.NoGpu },
        .{ 101, error.InvalidDevice },  .{ 201, error.InvalidContext }, .{ 218, error.InvalidPtx },
        .{ 222, error.UnsupportedPtx }, .{ 400, error.InvalidHandle },  .{ 500, error.SymbolNotFound },
        .{ 600, error.NotReady },       .{ 700, error.IllegalAddress }, .{ 702, error.LaunchTimeout },
        .{ 719, error.LaunchFailed },   .{ 803, error.DriverMismatch }, .{ 999, error.CudaFailed },
        .{ 12345, error.CudaFailed },
    };
    inline for (cases) |c| try t.expectError(c[1], check(c[0]));
}

test "reject invalid sizes and launches before calling the driver" {
    const t = std.testing;
    var ctx: Context = undefined;
    try t.expectError(error.InvalidBufferSize, ctx.createBuffer(0));
    try t.expectError(error.InvalidBufferSize, ctx.createHostBuffer(0, .{}));
    var b = Buffer{ .ptr = 4096, .size = 8 };
    var bytes: [16]u8 align(64) = undefined;
    var host = HostBuffer{ .bytes = &bytes };
    const s = Stream{};
    try t.expectError(error.InvalidBufferSize, b.upload(&ctx, 0, &bytes));
    try t.expectError(error.InvalidBufferSize, b.upload(&ctx, std.math.maxInt(u64), bytes[0..2]));
    try t.expectError(error.InvalidBufferSize, b.download(&ctx, 7, bytes[0..2]));
    try t.expectError(error.InvalidBufferSize, s.upload(&ctx, &b, 0, &host, 12, 8));
    try t.expectError(error.InvalidBufferSize, s.download(&ctx, &host, 0, &b, 4, 8));

    const f = Function{ .params = &.{ .{ .name = "x", .kind = .ptr }, .{ .name = "n", .kind = .u32 } } };
    const one = @as(u32, 1);
    try t.expectError(error.InvalidArguments, ctx.launch(&s, &f, Dims.rows(1), .{b}));
    try t.expectError(error.InvalidArguments, ctx.launch(&s, &f, Dims.rows(1), .{ one, b }));
    try t.expectError(error.InvalidArguments, ctx.launch(&s, &f, Dims.rows(1), .{ b, @as(f32, 1) }));
    try t.expectError(error.InvalidArguments, ctx.launch(&s, &f, Dims.rows(0), .{ b, one }));
}

test "launch passes pointers to values in parameter order" {
    const mock = struct {
        fn setCurrent(_: loader.ContextHandle) callconv(.c) loader.Result {
            return 0;
        }
        fn launchKernel(_: loader.FunctionHandle, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, shared: u32, _: loader.StreamHandle, params: ?[*]const *const anyopaque, extra: ?[*]?*anyopaque) callconv(.c) loader.Result {
            const p = params.?;
            const ptr: *const u64 = @ptrCast(@alignCast(p[0]));
            const n: *const u32 = @ptrCast(@alignCast(p[1]));
            const x: *const f32 = @ptrCast(@alignCast(p[2]));
            const dims = [_]u32{ gx, gy, gz, bx, by, bz, shared };
            const ok = std.mem.eql(u32, &dims, &.{ 2, 1, 1, 256, 1, 1, 0 }) and extra == null;
            return if (ok and ptr.* == 0x1_0000_1000 and n.* == 7 and x.* == -0.5) 0 else 1;
        }
    };
    var ctx: Context = undefined;
    ctx.handle = null;
    ctx.api.fns.cuCtxSetCurrent = mock.setCurrent;
    ctx.api.fns.cuLaunchKernel = mock.launchKernel;
    const f = Function{ .params = &.{ .{ .name = "x", .kind = .ptr }, .{ .name = "n", .kind = .u32 }, .{ .name = "e", .kind = .f32 } } };
    try ctx.launch(&.{}, &f, Dims.threads(257), .{ Buffer{ .ptr = 0x1_0000_1000, .size = 4 }, @as(u32, 7), @as(f32, -0.5) });
}
