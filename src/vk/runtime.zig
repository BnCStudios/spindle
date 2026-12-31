//! Zero-SDK dynamic Vulkan 1.2 compute runtime.
//!
//! Dynamically loads `vulkan-1.dll` (Windows) or `libvulkan.so.1` (Linux) without Vulkan SDK
//! requirements. Provides device-local/host-visible `Buffer`, SPIR-V `Pipeline`, descriptor-set recycling, and
//! command-buffer `Batch` submission with shader memory barriers.
const std = @import("std");
const builtin = @import("builtin");
const loader = @import("loader.zig");
const Allocator = std.mem.Allocator;

pub const VK_SUCCESS: i32 = 0;
pub const VK_QUEUE_COMPUTE_BIT: u32 = 0x2;
pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x1;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x2;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x1;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x2;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x4;
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x1;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x2;
pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x00000800;
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x00001000;
pub const VK_ACCESS_SHADER_READ_BIT: u32 = 0x20;
pub const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x40;
pub const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x800;
pub const VK_ACCESS_TRANSFER_WRITE_BIT: u32 = 0x1000;
const host_stage = 0x4000;
const host_read = 0x2000;
const host_write = 0x4000;
const compute_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
const transfer_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
const shader_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
const transfer_access = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
const max_sets = 2048;
const max_descriptors = 16384;

pub const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
pub const VK_WHOLE_SIZE: u64 = std.math.maxInt(u64);
pub const MAX_BINDINGS: usize = 16;

// Opaque Vulkan handles (64-bit non-dispatchable handles are u64 on 64-bit and 32-bit platforms).
pub const VkDevice = ?*opaque {};
pub const VkQueue = ?*opaque {};
pub const VkCommandBuffer = ?*opaque {};
pub const VkBuffer = u64;
pub const VkDeviceMemory = u64;
pub const VkCommandPool = u64;
pub const VkDescriptorPool = u64;
pub const VkDescriptorSetLayout = u64;
pub const VkDescriptorSet = u64;
pub const VkPipelineLayout = u64;
pub const VkPipeline = u64;
pub const VkShaderModule = u64;
pub const VkFence = u64;
pub const VkPipelineCache = u64;

const MemoryBudget = extern struct { sType: u32 = 1000237000, pNext: ?*anyopaque = null, budget: [16]u64 = @splat(0), usage: [16]u64 = @splat(0) };
const MemoryProperties2 = extern struct { sType: u32 = 1000059006, pNext: ?*anyopaque, properties: loader.VkPhysicalDeviceMemoryProperties = undefined };

const VkQueueFamilyProperties = extern struct {
    queueFlags: u32,
    queueCount: u32,
    timestampValidBits: u32,
    minImageTransferGranularity: [3]u32,
};

const VkDeviceQueueCreateInfo = extern struct {
    sType: u32 = 2,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    queueFamilyIndex: u32,
    queueCount: u32 = 1,
    pQueuePriorities: *const f32,
};

fn FeatureBits(comptime n: usize) type {
    return extern struct { sType: u32, pNext: ?*const anyopaque = null, bits: [n]u32 };
}

const VkDeviceCreateInfo = extern struct {
    sType: u32 = 3,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    queueCreateInfoCount: u32 = 1,
    pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?*const anyopaque = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?*const anyopaque = null,
    pEnabledFeatures: ?*const anyopaque = null,
};

pub const VkBufferCreateInfo = extern struct {
    sType: u32 = 12,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    size: u64,
    usage: u32,
    sharingMode: u32 = VK_SHARING_MODE_EXCLUSIVE,
    queueFamilyIndexCount: u32 = 0,
    pQueueFamilyIndices: ?*const u32 = null,
};

pub const VkMemoryRequirements = extern struct {
    size: u64,
    alignment: u64,
    memoryTypeBits: u32,
};

pub const VkMemoryAllocateInfo = extern struct {
    sType: u32 = 5,
    pNext: ?*const anyopaque = null,
    allocationSize: u64,
    memoryTypeIndex: u32,
};

const VkShaderModuleCreateInfo = extern struct {
    sType: u32 = 16,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    codeSize: usize,
    pCode: [*]const u32,
};

const VkDescriptorSetLayoutBinding = extern struct {
    binding: u32,
    descriptorType: u32 = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    descriptorCount: u32 = 1,
    stageFlags: u32 = VK_SHADER_STAGE_COMPUTE_BIT,
    pImmutableSamplers: ?*const anyopaque = null,
};

const VkDescriptorSetLayoutCreateInfo = extern struct {
    sType: u32 = 32,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    bindingCount: u32,
    pBindings: [*]const VkDescriptorSetLayoutBinding,
};

const VkPushConstantRange = extern struct {
    stageFlags: u32 = VK_SHADER_STAGE_COMPUTE_BIT,
    offset: u32 = 0,
    size: u32,
};

const VkPipelineLayoutCreateInfo = extern struct {
    sType: u32 = 30,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    setLayoutCount: u32 = 1,
    pSetLayouts: *const VkDescriptorSetLayout,
    pushConstantRangeCount: u32,
    pPushConstantRanges: ?*const VkPushConstantRange,
};

const VkPipelineShaderStageCreateInfo = extern struct {
    sType: u32 = 18,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    stage: u32 = VK_SHADER_STAGE_COMPUTE_BIT,
    module: VkShaderModule,
    pName: [*:0]const u8 = "main",
    pSpecializationInfo: ?*const anyopaque = null,
};

const VkComputePipelineCreateInfo = extern struct {
    sType: u32 = 29,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    basePipelineHandle: VkPipeline = 0,
    basePipelineIndex: i32 = -1,
};

pub const VkDescriptorPoolSize = extern struct {
    type: u32 = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    descriptorCount: u32,
};

pub const VkDescriptorPoolCreateInfo = extern struct {
    sType: u32 = 33,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    maxSets: u32,
    poolSizeCount: u32 = 1,
    pPoolSizes: *const VkDescriptorPoolSize,
};

pub const VkDescriptorSetAllocateInfo = extern struct {
    sType: u32 = 34,
    pNext: ?*const anyopaque = null,
    descriptorPool: VkDescriptorPool,
    descriptorSetCount: u32 = 1,
    pSetLayouts: *const VkDescriptorSetLayout,
};

pub const VkDescriptorBufferInfo = extern struct {
    buffer: VkBuffer,
    offset: u64 = 0,
    range: u64 = VK_WHOLE_SIZE,
};

pub const VkWriteDescriptorSet = extern struct {
    sType: u32 = 35,
    pNext: ?*const anyopaque = null,
    dstSet: VkDescriptorSet,
    dstBinding: u32,
    dstArrayElement: u32 = 0,
    descriptorCount: u32 = 1,
    descriptorType: u32 = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    pImageInfo: ?*const anyopaque = null,
    pBufferInfo: *const VkDescriptorBufferInfo,
    pTexelBufferView: ?*const anyopaque = null,
};

pub const VkCommandPoolCreateInfo = extern struct {
    sType: u32 = 39,
    pNext: ?*const anyopaque = null,
    flags: u32 = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    queueFamilyIndex: u32,
};

pub const VkCommandBufferAllocateInfo = extern struct {
    sType: u32 = 40,
    pNext: ?*const anyopaque = null,
    commandPool: VkCommandPool,
    level: u32 = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    commandBufferCount: u32 = 1,
};

pub const VkCommandBufferBeginInfo = extern struct {
    sType: u32 = 42,
    pNext: ?*const anyopaque = null,
    flags: u32 = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    pInheritanceInfo: ?*const anyopaque = null,
};

pub const VkFenceCreateInfo = extern struct {
    sType: u32 = 8,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
};

pub const VkSubmitInfo = extern struct {
    sType: u32 = 4,
    pNext: ?*const anyopaque = null,
    waitSemaphoreCount: u32 = 0,
    pWaitSemaphores: ?*const u64 = null,
    pWaitDstStageMask: ?*const u32 = null,
    commandBufferCount: u32 = 1,
    pCommandBuffers: *const VkCommandBuffer,
    signalSemaphoreCount: u32 = 0,
    pSignalSemaphores: ?*const u64 = null,
};

pub const VkMemoryBarrier = extern struct {
    sType: u32 = 46,
    pNext: ?*const anyopaque = null,
    srcAccessMask: u32,
    dstAccessMask: u32,
};

pub const VkBufferCopy = extern struct {
    srcOffset: u64 = 0,
    dstOffset: u64 = 0,
    size: u64,
};

// Function pointer typedefs.
const PfnCreateInstance = *const fn (*const loader.VkInstanceCreateInfo, ?*const loader.VkAllocationCallbacks, *loader.VkInstance) callconv(.c) i32;
const PfnDestroyInstance = *const fn (loader.VkInstance, ?*const loader.VkAllocationCallbacks) callconv(.c) void;
const PfnEnumPhys = *const fn (loader.VkInstance, *u32, ?[*]loader.VkPhysicalDevice) callconv(.c) i32;
const PfnGetProps = *const fn (loader.VkPhysicalDevice, *loader.VkPhysicalDeviceProperties) callconv(.c) void;
const PfnGetMemProps = *const fn (loader.VkPhysicalDevice, *loader.VkPhysicalDeviceMemoryProperties) callconv(.c) void;
const PfnGetQueueFamilies = *const fn (loader.VkPhysicalDevice, *u32, ?[*]VkQueueFamilyProperties) callconv(.c) void;
const PfnCreateDevice = *const fn (loader.VkPhysicalDevice, *const VkDeviceCreateInfo, ?*const anyopaque, *VkDevice) callconv(.c) i32;
const PfnGetDeviceProcAddr = *const fn (VkDevice, [*:0]const u8) callconv(.c) ?*const anyopaque;

const PfnDestroyDevice = *const fn (VkDevice, ?*const anyopaque) callconv(.c) void;
const PfnGetDeviceQueue = *const fn (VkDevice, u32, u32, *VkQueue) callconv(.c) void;
const PfnCreateBuffer = *const fn (VkDevice, *const VkBufferCreateInfo, ?*const anyopaque, *VkBuffer) callconv(.c) i32;
const PfnDestroyBuffer = *const fn (VkDevice, VkBuffer, ?*const anyopaque) callconv(.c) void;
const PfnGetBufMemReq = *const fn (VkDevice, VkBuffer, *VkMemoryRequirements) callconv(.c) void;
const PfnAllocMem = *const fn (VkDevice, *const VkMemoryAllocateInfo, ?*const anyopaque, *VkDeviceMemory) callconv(.c) i32;
const PfnFreeMem = *const fn (VkDevice, VkDeviceMemory, ?*const anyopaque) callconv(.c) void;
const PfnBindBufMem = *const fn (VkDevice, VkBuffer, VkDeviceMemory, u64) callconv(.c) i32;
const PfnMapMem = *const fn (VkDevice, VkDeviceMemory, u64, u64, u32, *?*anyopaque) callconv(.c) i32;
const PfnUnmapMem = *const fn (VkDevice, VkDeviceMemory) callconv(.c) void;
const PfnCreateShader = *const fn (VkDevice, *const VkShaderModuleCreateInfo, ?*const anyopaque, *VkShaderModule) callconv(.c) i32;
const PfnDestroyShader = *const fn (VkDevice, VkShaderModule, ?*const anyopaque) callconv(.c) void;
const PfnCreateDsl = *const fn (VkDevice, *const VkDescriptorSetLayoutCreateInfo, ?*const anyopaque, *VkDescriptorSetLayout) callconv(.c) i32;
const PfnDestroyDsl = *const fn (VkDevice, VkDescriptorSetLayout, ?*const anyopaque) callconv(.c) void;
const PfnCreatePl = *const fn (VkDevice, *const VkPipelineLayoutCreateInfo, ?*const anyopaque, *VkPipelineLayout) callconv(.c) i32;
const PfnDestroyPl = *const fn (VkDevice, VkPipelineLayout, ?*const anyopaque) callconv(.c) void;
const PfnCreateCompute = *const fn (VkDevice, VkPipelineCache, u32, *const VkComputePipelineCreateInfo, ?*const anyopaque, *VkPipeline) callconv(.c) i32;
const PfnDestroyPipeline = *const fn (VkDevice, VkPipeline, ?*const anyopaque) callconv(.c) void;
const PfnCreateDescPool = *const fn (VkDevice, *const VkDescriptorPoolCreateInfo, ?*const anyopaque, *VkDescriptorPool) callconv(.c) i32;
const PfnDestroyDescPool = *const fn (VkDevice, VkDescriptorPool, ?*const anyopaque) callconv(.c) void;
const PfnResetDescPool = *const fn (VkDevice, VkDescriptorPool, u32) callconv(.c) i32;
const PfnAllocDescSets = *const fn (VkDevice, *const VkDescriptorSetAllocateInfo, *VkDescriptorSet) callconv(.c) i32;
const PfnUpdateDescSets = *const fn (VkDevice, u32, [*]const VkWriteDescriptorSet, u32, ?*const anyopaque) callconv(.c) void;
const PfnCreateCmdPool = *const fn (VkDevice, *const VkCommandPoolCreateInfo, ?*const anyopaque, *VkCommandPool) callconv(.c) i32;
const PfnDestroyCmdPool = *const fn (VkDevice, VkCommandPool, ?*const anyopaque) callconv(.c) void;
const PfnAllocCmdBufs = *const fn (VkDevice, *const VkCommandBufferAllocateInfo, *VkCommandBuffer) callconv(.c) i32;
const PfnResetCmdBuf = *const fn (VkCommandBuffer, u32) callconv(.c) i32;
const PfnBeginCmdBuf = *const fn (VkCommandBuffer, *const VkCommandBufferBeginInfo) callconv(.c) i32;
const PfnEndCmdBuf = *const fn (VkCommandBuffer) callconv(.c) i32;
const PfnCmdBindPipeline = *const fn (VkCommandBuffer, u32, VkPipeline) callconv(.c) void;
const PfnCmdBindDescSets = *const fn (VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, ?*const u32) callconv(.c) void;
const PfnCmdPushConsts = *const fn (VkCommandBuffer, VkPipelineLayout, u32, u32, u32, *const anyopaque) callconv(.c) void;
const PfnCmdDispatch = *const fn (VkCommandBuffer, u32, u32, u32) callconv(.c) void;
const PfnCmdPipelineBarrier = *const fn (VkCommandBuffer, u32, u32, u32, u32, ?*const VkMemoryBarrier, u32, ?*const anyopaque, u32, ?*const anyopaque) callconv(.c) void;
const PfnCmdCopyBuf = *const fn (VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy) callconv(.c) void;
const PfnCreateFence = *const fn (VkDevice, *const VkFenceCreateInfo, ?*const anyopaque, *VkFence) callconv(.c) i32;
const PfnDestroyFence = *const fn (VkDevice, VkFence, ?*const anyopaque) callconv(.c) void;
const PfnResetFences = *const fn (VkDevice, u32, *const VkFence) callconv(.c) i32;
const PfnWaitFences = *const fn (VkDevice, u32, *const VkFence, u32, u64) callconv(.c) i32;
const PfnQueueSubmit = *const fn (VkQueue, u32, *const VkSubmitInfo, VkFence) callconv(.c) i32;
const PfnQueueWaitIdle = *const fn (VkQueue) callconv(.c) i32;

const WinLib = struct {
    extern "kernel32" fn LoadLibraryA(name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(module: *anyopaque, proc_name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn FreeLibrary(module: *anyopaque) callconv(.winapi) i32;
};

const NativeLib = struct {
    win: if (builtin.os.tag == .windows) *anyopaque else void,
    dyn: if (builtin.os.tag == .windows) void else std.DynLib,

    fn open() Error!NativeLib {
        const name = if (builtin.os.tag == .windows) "vulkan-1.dll" else "libvulkan.so.1";
        if (builtin.os.tag == .windows) {
            const h = WinLib.LoadLibraryA(name) orelse return error.LibraryNotFound;
            return .{ .win = h, .dyn = {} };
        }
        const d = std.DynLib.open(name) catch return error.LibraryNotFound;
        return .{ .win = {}, .dyn = d };
    }

    fn close(self: *NativeLib) void {
        if (builtin.os.tag == .windows) _ = WinLib.FreeLibrary(self.win) else self.dyn.close();
    }

    pub fn lookup(self: *NativeLib, comptime T: type, comptime proc: [:0]const u8) ?T {
        if (builtin.os.tag == .windows) {
            const raw = WinLib.GetProcAddress(self.win, proc.ptr) orelse return null;
            return @ptrCast(@alignCast(raw));
        }
        return self.dyn.lookup(T, proc);
    }
};

pub const Error = error{
    LibraryNotFound,
    SymbolMissing,
    NoGpu,
    NoComputeQueue,
    NoMemoryType,
    VulkanFailed,
    InvalidPushConstants,
    BatchInProgress,
    NoBatch,
    DeviceLost,
    FenceTimeout,
    InvalidBufferSize,
    OutOfMemory,
};

fn check(result: i32) Error!void {
    return switch (result) {
        VK_SUCCESS => {},
        -4 => error.DeviceLost,
        2 => error.FenceTimeout,
        else => error.VulkanFailed,
    };
}

/// `budget` holds zeros where it is unknown.
fn usableHeap(props: *const loader.VkPhysicalDeviceMemoryProperties, budget: *const [16]u64) u64 {
    var size: u64 = 0;
    var usable: u64 = 0;
    for (props.memoryHeaps[0..@min(props.memoryHeapCount, 16)], budget[0..@min(props.memoryHeapCount, 16)]) |h, b| {
        if (h.flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT == 0 or h.size <= size) continue;
        size = h.size;
        usable = if (b > 0) @min(b, h.size) else h.size;
    }
    return usable;
}

test "device memory is the largest local heap, less what others use" {
    const t = std.testing;
    var props: loader.VkPhysicalDeviceMemoryProperties = undefined;
    props.memoryHeapCount = 3;
    props.memoryHeaps[0..3].* = .{ .{ .size = 1100, .flags = 1 }, .{ .size = 3200, .flags = 0 }, .{ .size = 25, .flags = 1 } };
    var budget: [16]u64 = @splat(0);
    try t.expectEqual(1100, usableHeap(&props, &budget));
    budget[0..3].* = .{ 1000, 2000, 24 };
    try t.expectEqual(1000, usableHeap(&props, &budget));
}

test "host buffers avoid device memory if they can" {
    const t = std.testing;
    var ctx: Context = undefined;
    ctx.mem_props.memoryTypeCount = 4;
    ctx.mem_props.memoryTypes[0..4].* = .{ .{ .propertyFlags = 1, .heapIndex = 0 }, .{ .propertyFlags = 7, .heapIndex = 0 }, .{ .propertyFlags = 6, .heapIndex = 1 }, .{ .propertyFlags = 14, .heapIndex = 1 } };
    try t.expectEqual(2, try ctx.findHostMemoryType(0xf));
    try t.expectEqual(3, try ctx.findHostMemoryType(0xb));
    try t.expectEqual(1, try ctx.findHostMemoryType(0x3));
    try t.expectError(error.NoMemoryType, ctx.findHostMemoryType(0x1));
}

pub const Buffer = struct {
    handle: VkBuffer = 0,
    memory: VkDeviceMemory = 0,
    size: u64 = 0,
    host_visible: bool = false,

    pub fn deinit(self: *Buffer, ctx: *Context) void {
        ctx.drainPending();
        if (self.handle != 0) ctx.vkDestroyBuffer(ctx.device, self.handle, null);
        if (self.memory != 0) ctx.vkFreeMemory(ctx.device, self.memory, null);
        self.* = .{};
    }

    pub fn upload(self: *Buffer, ctx: *Context, bytes: []const u8) Error!void {
        try ctx.requireIdle();
        if (bytes.len == 0) return;
        if (bytes.len > self.size) return error.VulkanFailed;
        if (self.host_visible) {
            var mapped: ?*anyopaque = null;
            try check(ctx.vkMapMemory(ctx.device, self.memory, 0, bytes.len, 0, &mapped));
            if (mapped == null) {
                return error.VulkanFailed;
            }
            const dst: [*]u8 = @ptrCast(mapped.?);
            @memcpy(dst[0..bytes.len], bytes);
            ctx.vkUnmapMemory(ctx.device, self.memory);
            return;
        }
        try ctx.uploadStaged(self, 0, bytes);
    }

    pub fn download(self: *Buffer, ctx: *Context, out: []u8) Error!void {
        try ctx.requireIdle();
        if (out.len == 0) return;
        if (out.len > self.size) return error.VulkanFailed;
        if (self.host_visible) {
            var mapped: ?*anyopaque = null;
            try check(ctx.vkMapMemory(ctx.device, self.memory, 0, out.len, 0, &mapped));
            if (mapped == null) {
                return error.VulkanFailed;
            }
            const src: [*]const u8 = @ptrCast(mapped.?);
            @memcpy(out, src[0..out.len]);
            ctx.vkUnmapMemory(ctx.device, self.memory);
            return;
        }
        try ctx.downloadStaged(self, 0, out);
    }
};

pub const Pipeline = struct {
    shader: VkShaderModule = 0,
    dsl: VkDescriptorSetLayout = 0,
    layout: VkPipelineLayout = 0,
    handle: VkPipeline = 0,
    num_bindings: u32 = 0,
    push_bytes: u32 = 0,

    pub fn deinit(self: *Pipeline, ctx: *Context) void {
        ctx.drainPending();
        if (self.handle != 0) ctx.vkDestroyPipeline(ctx.device, self.handle, null);
        if (self.layout != 0) ctx.vkDestroyPipelineLayout(ctx.device, self.layout, null);
        if (self.dsl != 0) ctx.vkDestroyDescriptorSetLayout(ctx.device, self.dsl, null);
        if (self.shader != 0) ctx.vkDestroyShaderModule(ctx.device, self.shader, null);
        self.* = .{};
    }
};

pub const Context = struct {
    gpa: Allocator,
    lib: NativeLib,
    instance: loader.VkInstance,
    phys: loader.VkPhysicalDevice,
    mem_props: loader.VkPhysicalDeviceMemoryProperties,
    device_name_buf: [256]u8 = @splat(0),
    device_name_len: usize = 0,
    subgroup_size: u32,
    /// 16-bit floats and 16x16 cooperative matrices are enabled.
    matrices: bool,
    /// Nanoseconds per timestamp tick.
    timestamp_period: f32,
    uuid: [16]u8,
    recording: bool = false,
    pending: bool = false,
    sets_used: u32 = 0,
    descriptors_used: usize = 0,
    queue_family: u32,
    device: VkDevice,
    queue: VkQueue,
    get_proc: PfnGetDeviceProcAddr,
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    desc_pool: VkDescriptorPool,
    fence: VkFence,

    // Reusable host-visible staging buffer for device-local uploads/downloads.
    staging: Buffer = .{},
    staging_cap: u64 = 0,

    // Instance fns.
    vkDestroyInstance: PfnDestroyInstance,

    // Device fns.
    vkDestroyDevice: PfnDestroyDevice,
    vkCreateBuffer: PfnCreateBuffer,
    vkDestroyBuffer: PfnDestroyBuffer,
    vkGetBufferMemoryRequirements: PfnGetBufMemReq,
    vkAllocateMemory: PfnAllocMem,
    vkFreeMemory: PfnFreeMem,
    vkBindBufferMemory: PfnBindBufMem,
    vkMapMemory: PfnMapMem,
    vkUnmapMemory: PfnUnmapMem,
    vkCreateShaderModule: PfnCreateShader,
    vkDestroyShaderModule: PfnDestroyShader,
    vkCreateDescriptorSetLayout: PfnCreateDsl,
    vkDestroyDescriptorSetLayout: PfnDestroyDsl,
    vkCreatePipelineLayout: PfnCreatePl,
    vkDestroyPipelineLayout: PfnDestroyPl,
    vkCreateComputePipelines: PfnCreateCompute,
    vkDestroyPipeline: PfnDestroyPipeline,
    vkCreateDescriptorPool: PfnCreateDescPool,
    vkDestroyDescriptorPool: PfnDestroyDescPool,
    vkResetDescriptorPool: PfnResetDescPool,
    vkAllocateDescriptorSets: PfnAllocDescSets,
    vkUpdateDescriptorSets: PfnUpdateDescSets,
    vkCreateCommandPool: PfnCreateCmdPool,
    vkDestroyCommandPool: PfnDestroyCmdPool,
    vkAllocateCommandBuffers: PfnAllocCmdBufs,
    vkResetCommandBuffer: PfnResetCmdBuf,
    vkBeginCommandBuffer: PfnBeginCmdBuf,
    vkEndCommandBuffer: PfnEndCmdBuf,
    vkCmdBindPipeline: PfnCmdBindPipeline,
    vkCmdBindDescriptorSets: PfnCmdBindDescSets,
    vkCmdPushConstants: PfnCmdPushConsts,
    vkCmdDispatch: PfnCmdDispatch,
    vkCmdPipelineBarrier: PfnCmdPipelineBarrier,
    vkCmdCopyBuffer: PfnCmdCopyBuf,
    vkCreateFence: PfnCreateFence,
    vkDestroyFence: PfnDestroyFence,
    vkResetFences: PfnResetFences,
    vkWaitForFences: PfnWaitFences,
    vkQueueSubmit: PfnQueueSubmit,
    vkQueueWaitIdle: PfnQueueWaitIdle,

    /// Also accepts a legacy numeric device index. Prefer initDevice for indexed selection.
    pub fn init(gpa: Allocator, preferred_name: anytype) Error!Context {
        switch (@typeInfo(@TypeOf(preferred_name))) {
            .int, .comptime_int => return initDevice(gpa, preferred_name),
            .optional => |opt| if (opt.child == usize) return initDevice(gpa, preferred_name),
            else => {},
        }
        return selectDevice(gpa, .{}, preferred_name);
    }

    pub fn initDevice(gpa: Allocator, device_index: ?usize) Error!Context {
        return initOpts(gpa, .{ .device_index = device_index });
    }

    pub fn deviceUuid(self: *const Context) [16]u8 {
        return self.uuid;
    }

    pub const Options = struct {
        device_index: ?usize = null,
        /// Enables what several devices need to work together: `VK_EXT_external_memory_host`, so that they can share a host
        /// allocation.
        import_host_memory: bool = false,
        /// Enables 16-bit floats, cooperative matrices and `vkCmdSetEvent2` if the device has the matrices of `sl` (see
        /// `Context.matrices`).
        matrices: bool = false,
    };

    pub fn initOpts(gpa: Allocator, opts: Options) Error!Context {
        return selectDevice(gpa, opts, null);
    }

    fn selectDevice(gpa: Allocator, opts: Options, preferred_name: ?[]const u8) Error!Context {
        const device_index = opts.device_index;

        var lib = try NativeLib.open();
        errdefer lib.close();

        const vkCreateInstance = lib.lookup(PfnCreateInstance, "vkCreateInstance") orelse return error.SymbolMissing;
        const vkDestroyInstance = lib.lookup(PfnDestroyInstance, "vkDestroyInstance") orelse return error.SymbolMissing;
        const vkEnumPhys = lib.lookup(PfnEnumPhys, "vkEnumeratePhysicalDevices") orelse return error.SymbolMissing;
        const get2 = lib.lookup(loader.GetProperties2, "vkGetPhysicalDeviceProperties2") orelse return error.SymbolMissing;
        const vkGetProps = lib.lookup(PfnGetProps, "vkGetPhysicalDeviceProperties") orelse return error.SymbolMissing;
        const vkGetMemProps = lib.lookup(PfnGetMemProps, "vkGetPhysicalDeviceMemoryProperties") orelse return error.SymbolMissing;
        const vkGetQF = lib.lookup(PfnGetQueueFamilies, "vkGetPhysicalDeviceQueueFamilyProperties") orelse return error.SymbolMissing;
        const vkCreateDevice = lib.lookup(PfnCreateDevice, "vkCreateDevice") orelse return error.SymbolMissing;
        const vkGetDeviceProcAddr = lib.lookup(PfnGetDeviceProcAddr, "vkGetDeviceProcAddr") orelse return error.SymbolMissing;

        const app = loader.VkApplicationInfo{ .pApplicationName = "spindle", .pEngineName = "spindle", .apiVersion = loader.VK_API_VERSION_1_2 };
        const ci = loader.VkInstanceCreateInfo{ .pApplicationInfo = &app };
        var instance: loader.VkInstance = null;
        try check(vkCreateInstance(&ci, null, &instance));
        errdefer vkDestroyInstance(instance, null);

        var count: u32 = 0;
        if (vkEnumPhys(instance, &count, null) != VK_SUCCESS or count == 0) return error.NoGpu;
        var devs: [loader.MAX_DEVICES]loader.VkPhysicalDevice = @splat(null);
        var got: u32 = @min(count, loader.MAX_DEVICES);
        const rc = vkEnumPhys(instance, &got, &devs);
        if ((rc != VK_SUCCESS and rc != loader.VK_INCOMPLETE) or got == 0) return error.NoGpu;

        var chosen: usize = 0;
        if (device_index) |req| {
            if (req >= got) return error.NoGpu;
            chosen = req;
        } else {
            // Prefer the discrete GPU with the most VRAM.
            var best_score: u64 = 0;
            for (0..got) |i| {
                var props: loader.VkPhysicalDeviceProperties = undefined;
                vkGetProps(devs[i], &props);
                if (preferred_name) |name| {
                    if (std.mem.indexOf(u8, std.mem.sliceTo(&props.deviceName, 0), name) != null) {
                        chosen = i;
                        break;
                    }
                }
                var mp: loader.VkPhysicalDeviceMemoryProperties = undefined;
                vkGetMemProps(devs[i], &mp);
                var vram: u64 = 0;
                for (0..@min(mp.memoryHeapCount, 16)) |h| {
                    if ((mp.memoryHeaps[h].flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) vram += mp.memoryHeaps[h].size;
                }
                const bonus: u64 = if (props.deviceType == loader.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) (@as(u64, 1) << 50) else 0;
                const score = bonus + vram;
                if (score > best_score) {
                    best_score = score;
                    chosen = i;
                }
            }
        }

        const phys = devs[chosen];
        var props: loader.VkPhysicalDeviceProperties = undefined;
        vkGetProps(phys, &props);
        var mem_props: loader.VkPhysicalDeviceMemoryProperties = undefined;
        vkGetMemProps(phys, &mem_props);

        var qf_count: u32 = 0;
        vkGetQF(phys, &qf_count, null);
        if (qf_count == 0) return error.NoComputeQueue;
        var qfs: [32]VkQueueFamilyProperties = undefined;
        var qf_got: u32 = @min(qf_count, 32);
        vkGetQF(phys, &qf_got, &qfs);

        var queue_family: ?u32 = null;
        for (qfs[0..qf_got], 0..) |qf, idx| {
            if ((qf.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 and qf.queueCount > 0) {
                queue_family = @intCast(idx);
                break;
            }
        }
        const qfi = queue_family orelse return error.NoComputeQueue;

        const prio: f32 = 1.0;
        const qci = VkDeviceQueueCreateInfo{ .queueFamilyIndex = qfi, .pQueuePriorities = &prio };
        var exts: [3][*:0]const u8 = undefined;
        var n_ext: u32 = 0;
        if (opts.import_host_memory) {
            exts[n_ext] = "VK_EXT_external_memory_host";
            n_ext += 1;
        }
        const matrices = opts.matrices and loader.hasMatrices(&lib, instance, get2, phys);
        if (matrices) {
            exts[n_ext] = "VK_KHR_cooperative_matrix";
            exts[n_ext + 1] = "VK_KHR_synchronization2";
            n_ext += 2;
        }
        // `VkPhysicalDevice{16BitStorage, ShaderFloat16Int8, VulkanMemoryModel, CooperativeMatrix, Synchronization2}Features`.
        const sync2 = FeatureBits(1){ .sType = 1000314007, .bits = .{1} };
        const matrix = FeatureBits(2){ .sType = 1000506000, .pNext = &sync2, .bits = .{ 1, 0 } };
        const model = FeatureBits(3){ .sType = 1000211000, .pNext = &matrix, .bits = .{ 1, 0, 0 } };
        const float16 = FeatureBits(2){ .sType = 1000082000, .pNext = &model, .bits = .{ 1, 0 } };
        const storage16 = FeatureBits(4){ .sType = 1000083000, .pNext = &float16, .bits = .{ 1, 0, 0, 0 } };
        const dci = VkDeviceCreateInfo{
            .pNext = if (matrices) &storage16 else null,
            .pQueueCreateInfos = &qci,
            .enabledExtensionCount = n_ext,
            .ppEnabledExtensionNames = if (n_ext > 0) @ptrCast(&exts) else null,
        };
        var device: VkDevice = null;
        try check(vkCreateDevice(phys, &dci, null, &device));
        if (device == null) return error.VulkanFailed;

        const loadDev = struct {
            fn get(get_addr: PfnGetDeviceProcAddr, dev: VkDevice, comptime T: type, comptime name: [:0]const u8) Error!T {
                const raw = get_addr(dev, name.ptr) orelse return error.SymbolMissing;
                return @ptrCast(@alignCast(raw));
            }
        }.get;

        const destroy_device = try loadDev(vkGetDeviceProcAddr, device, PfnDestroyDevice, "vkDestroyDevice");
        errdefer destroy_device(device, null);

        const get_queue = try loadDev(vkGetDeviceProcAddr, device, PfnGetDeviceQueue, "vkGetDeviceQueue");
        var queue: VkQueue = null;
        get_queue(device, qfi, 0, &queue);

        var ctx: Context = .{
            .gpa = gpa,
            .lib = lib,
            .instance = instance,
            .phys = phys,
            .uuid = loader.physicalUuid(get2, phys),
            .subgroup_size = loader.subgroupSize(get2, phys),
            .matrices = matrices,
            .timestamp_period = blk: {
                const ns = loader.timestampPeriod(get2, phys);
                break :blk if (ns > 0.1 and ns < 10_000) ns else return error.VulkanFailed;
            },
            .mem_props = mem_props,
            .queue_family = qfi,
            .device = device,
            .queue = queue,
            .get_proc = vkGetDeviceProcAddr,
            .cmd_pool = 0,
            .cmd_buf = null,
            .desc_pool = 0,
            .fence = 0,
            .vkDestroyInstance = vkDestroyInstance,
            .vkDestroyDevice = destroy_device,
            .vkCreateBuffer = try loadDev(vkGetDeviceProcAddr, device, PfnCreateBuffer, "vkCreateBuffer"),
            .vkDestroyBuffer = try loadDev(vkGetDeviceProcAddr, device, PfnDestroyBuffer, "vkDestroyBuffer"),
            .vkGetBufferMemoryRequirements = try loadDev(vkGetDeviceProcAddr, device, PfnGetBufMemReq, "vkGetBufferMemoryRequirements"),
            .vkAllocateMemory = try loadDev(vkGetDeviceProcAddr, device, PfnAllocMem, "vkAllocateMemory"),
            .vkFreeMemory = try loadDev(vkGetDeviceProcAddr, device, PfnFreeMem, "vkFreeMemory"),
            .vkBindBufferMemory = try loadDev(vkGetDeviceProcAddr, device, PfnBindBufMem, "vkBindBufferMemory"),
            .vkMapMemory = try loadDev(vkGetDeviceProcAddr, device, PfnMapMem, "vkMapMemory"),
            .vkUnmapMemory = try loadDev(vkGetDeviceProcAddr, device, PfnUnmapMem, "vkUnmapMemory"),
            .vkCreateShaderModule = try loadDev(vkGetDeviceProcAddr, device, PfnCreateShader, "vkCreateShaderModule"),
            .vkDestroyShaderModule = try loadDev(vkGetDeviceProcAddr, device, PfnDestroyShader, "vkDestroyShaderModule"),
            .vkCreateDescriptorSetLayout = try loadDev(vkGetDeviceProcAddr, device, PfnCreateDsl, "vkCreateDescriptorSetLayout"),
            .vkDestroyDescriptorSetLayout = try loadDev(vkGetDeviceProcAddr, device, PfnDestroyDsl, "vkDestroyDescriptorSetLayout"),
            .vkCreatePipelineLayout = try loadDev(vkGetDeviceProcAddr, device, PfnCreatePl, "vkCreatePipelineLayout"),
            .vkDestroyPipelineLayout = try loadDev(vkGetDeviceProcAddr, device, PfnDestroyPl, "vkDestroyPipelineLayout"),
            .vkCreateComputePipelines = try loadDev(vkGetDeviceProcAddr, device, PfnCreateCompute, "vkCreateComputePipelines"),
            .vkDestroyPipeline = try loadDev(vkGetDeviceProcAddr, device, PfnDestroyPipeline, "vkDestroyPipeline"),
            .vkCreateDescriptorPool = try loadDev(vkGetDeviceProcAddr, device, PfnCreateDescPool, "vkCreateDescriptorPool"),
            .vkDestroyDescriptorPool = try loadDev(vkGetDeviceProcAddr, device, PfnDestroyDescPool, "vkDestroyDescriptorPool"),
            .vkResetDescriptorPool = try loadDev(vkGetDeviceProcAddr, device, PfnResetDescPool, "vkResetDescriptorPool"),
            .vkAllocateDescriptorSets = try loadDev(vkGetDeviceProcAddr, device, PfnAllocDescSets, "vkAllocateDescriptorSets"),
            .vkUpdateDescriptorSets = try loadDev(vkGetDeviceProcAddr, device, PfnUpdateDescSets, "vkUpdateDescriptorSets"),
            .vkCreateCommandPool = try loadDev(vkGetDeviceProcAddr, device, PfnCreateCmdPool, "vkCreateCommandPool"),
            .vkDestroyCommandPool = try loadDev(vkGetDeviceProcAddr, device, PfnDestroyCmdPool, "vkDestroyCommandPool"),
            .vkAllocateCommandBuffers = try loadDev(vkGetDeviceProcAddr, device, PfnAllocCmdBufs, "vkAllocateCommandBuffers"),
            .vkResetCommandBuffer = try loadDev(vkGetDeviceProcAddr, device, PfnResetCmdBuf, "vkResetCommandBuffer"),
            .vkBeginCommandBuffer = try loadDev(vkGetDeviceProcAddr, device, PfnBeginCmdBuf, "vkBeginCommandBuffer"),
            .vkEndCommandBuffer = try loadDev(vkGetDeviceProcAddr, device, PfnEndCmdBuf, "vkEndCommandBuffer"),
            .vkCmdBindPipeline = try loadDev(vkGetDeviceProcAddr, device, PfnCmdBindPipeline, "vkCmdBindPipeline"),
            .vkCmdBindDescriptorSets = try loadDev(vkGetDeviceProcAddr, device, PfnCmdBindDescSets, "vkCmdBindDescriptorSets"),
            .vkCmdPushConstants = try loadDev(vkGetDeviceProcAddr, device, PfnCmdPushConsts, "vkCmdPushConstants"),
            .vkCmdDispatch = try loadDev(vkGetDeviceProcAddr, device, PfnCmdDispatch, "vkCmdDispatch"),
            .vkCmdPipelineBarrier = try loadDev(vkGetDeviceProcAddr, device, PfnCmdPipelineBarrier, "vkCmdPipelineBarrier"),
            .vkCmdCopyBuffer = try loadDev(vkGetDeviceProcAddr, device, PfnCmdCopyBuf, "vkCmdCopyBuffer"),
            .vkCreateFence = try loadDev(vkGetDeviceProcAddr, device, PfnCreateFence, "vkCreateFence"),
            .vkDestroyFence = try loadDev(vkGetDeviceProcAddr, device, PfnDestroyFence, "vkDestroyFence"),
            .vkResetFences = try loadDev(vkGetDeviceProcAddr, device, PfnResetFences, "vkResetFences"),
            .vkWaitForFences = try loadDev(vkGetDeviceProcAddr, device, PfnWaitFences, "vkWaitForFences"),
            .vkQueueSubmit = try loadDev(vkGetDeviceProcAddr, device, PfnQueueSubmit, "vkQueueSubmit"),
            .vkQueueWaitIdle = try loadDev(vkGetDeviceProcAddr, device, PfnQueueWaitIdle, "vkQueueWaitIdle"),
        };

        const z = std.mem.indexOfScalar(u8, &props.deviceName, 0) orelse props.deviceName.len;
        @memcpy(ctx.device_name_buf[0..z], props.deviceName[0..z]);
        ctx.device_name_len = z;

        const cpci = VkCommandPoolCreateInfo{ .queueFamilyIndex = qfi };
        try check(ctx.vkCreateCommandPool(device, &cpci, null, &ctx.cmd_pool));
        errdefer ctx.vkDestroyCommandPool(device, ctx.cmd_pool, null);
        const cbai = VkCommandBufferAllocateInfo{ .commandPool = ctx.cmd_pool };
        try check(ctx.vkAllocateCommandBuffers(device, &cbai, &ctx.cmd_buf));

        const pool_size = VkDescriptorPoolSize{ .descriptorCount = max_descriptors };
        const dpci = VkDescriptorPoolCreateInfo{ .maxSets = max_sets, .pPoolSizes = &pool_size };
        try check(ctx.vkCreateDescriptorPool(device, &dpci, null, &ctx.desc_pool));

        errdefer ctx.vkDestroyDescriptorPool(device, ctx.desc_pool, null);
        const fci = VkFenceCreateInfo{};
        try check(ctx.vkCreateFence(device, &fci, null, &ctx.fence));

        return ctx;
    }

    /// Loads an additional device-level entry point.
    pub fn deviceProc(self: *const Context, comptime T: type, comptime name: [:0]const u8) Error!T {
        const raw = self.get_proc(self.device, name.ptr) orelse return error.SymbolMissing;
        return @ptrCast(@alignCast(raw));
    }

    pub fn deviceName(self: *const Context) []const u8 {
        return self.device_name_buf[0..self.device_name_len];
    }

    pub fn deinit(self: *Context) void {
        self.drainPending();
        self.staging.deinit(self);
        if (self.fence != 0) self.vkDestroyFence(self.device, self.fence, null);
        if (self.desc_pool != 0) self.vkDestroyDescriptorPool(self.device, self.desc_pool, null);
        if (self.cmd_pool != 0) self.vkDestroyCommandPool(self.device, self.cmd_pool, null);
        self.vkDestroyDevice(self.device, null);
        self.vkDestroyInstance(self.instance, null);
        self.lib.close();
        self.* = undefined;
    }

    pub fn findMemoryType(self: *const Context, type_bits: u32, req_flags: u32) Error!u32 {
        for (0..@min(self.mem_props.memoryTypeCount, 32)) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            if ((type_bits & bit) != 0 and (self.mem_props.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
                return @intCast(i);
            }
        }
        return error.NoMemoryType;
    }

    /// Memory for buffers that stay in host memory while shaders read them: visible to the CPU and coherent, but not on the
    /// device unless there is no other. The first such type is not cached by the CPU, which only writes them once.
    pub fn findHostMemoryType(self: *const Context, type_bits: u32) Error!u32 {
        const want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (self.mem_props.memoryTypes[0..@min(self.mem_props.memoryTypeCount, 32)], 0..) |t, i| {
            if ((type_bits >> @intCast(i)) & 1 != 0 and t.propertyFlags & (want | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == want) return @intCast(i);
        }
        return self.findMemoryType(type_bits, want);
    }

    /// Bytes this process can use of the largest device-local heap: its size, or less if the driver reports with
    /// `VK_EXT_memory_budget` that other programs need some of it.
    pub fn deviceMemory(self: *Context) u64 {
        var budget = MemoryBudget{};
        if (self.lib.lookup(*const fn (loader.VkPhysicalDevice, *MemoryProperties2) callconv(.c) void, "vkGetPhysicalDeviceMemoryProperties2")) |get| {
            var props = MemoryProperties2{ .pNext = &budget };
            get(self.phys, &props);
        }
        return usableHeap(&self.mem_props, &budget.budget);
    }

    pub fn createBuffer(self: *Context, size_bytes: u64, host_visible: bool) Error!Buffer {
        if (size_bytes == 0) return error.InvalidBufferSize;
        const size = @max(@as(u64, 16), size_bytes);
        const usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const bci = VkBufferCreateInfo{ .size = size, .usage = usage };
        var handle: VkBuffer = 0;
        try check(self.vkCreateBuffer(self.device, &bci, null, &handle));
        errdefer self.vkDestroyBuffer(self.device, handle, null);

        var req: VkMemoryRequirements = undefined;
        self.vkGetBufferMemoryRequirements(self.device, handle, &req);

        const flags = if (host_visible)
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        else
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const mem_type = self.findMemoryType(req.memoryTypeBits, flags) catch
            try self.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        const mai = VkMemoryAllocateInfo{ .allocationSize = req.size, .memoryTypeIndex = mem_type };
        var memory: VkDeviceMemory = 0;
        try check(self.vkAllocateMemory(self.device, &mai, null, &memory));
        errdefer self.vkFreeMemory(self.device, memory, null);

        try check(self.vkBindBufferMemory(self.device, handle, memory, 0));
        const mapped_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const is_hv = (self.mem_props.memoryTypes[mem_type].propertyFlags & mapped_flags) == mapped_flags;
        return .{ .handle = handle, .memory = memory, .size = size, .host_visible = is_hv };
    }

    fn ensureStaging(self: *Context, need: u64) Error!void {
        if (self.staging_cap >= need) return;
        self.staging.deinit(self);
        self.staging_cap = 0;
        const cap = @max(need, 16 * 1024 * 1024);
        self.staging = try self.createBuffer(cap, true);
        self.staging_cap = cap;
    }

    pub fn uploadStaged(self: *Context, dst: *Buffer, dst_off: u64, bytes: []const u8) Error!void {
        try self.requireIdle();
        if (dst_off > dst.size or bytes.len > dst.size - dst_off) return error.InvalidBufferSize;
        const chunk_max: usize = 64 * 1024 * 1024;
        var off: usize = 0;
        while (off < bytes.len) {
            const n = @min(bytes.len - off, chunk_max);
            try self.ensureStaging(n);
            try self.staging.upload(self, bytes[off .. off + n]);

            try self.beginCmd();
            self.beforeTransfer();
            const region = VkBufferCopy{ .srcOffset = 0, .dstOffset = dst_off + off, .size = n };
            self.vkCmdCopyBuffer(self.cmd_buf, self.staging.handle, dst.handle, 1, &region);
            self.afterTransfer();
            try self.submitAndWait();
            off += n;
        }
    }

    pub fn downloadStaged(self: *Context, src: *Buffer, src_off: u64, out: []u8) Error!void {
        try self.requireIdle();
        if (src_off > src.size or out.len > src.size - src_off) return error.InvalidBufferSize;
        const chunk_max: usize = 64 * 1024 * 1024;
        var off: usize = 0;
        while (off < out.len) {
            const n = @min(out.len - off, chunk_max);
            try self.ensureStaging(n);

            try self.beginCmd();
            self.beforeTransfer();
            const region = VkBufferCopy{ .srcOffset = src_off + off, .dstOffset = 0, .size = n };
            self.vkCmdCopyBuffer(self.cmd_buf, src.handle, self.staging.handle, 1, &region);
            self.afterTransfer();
            try self.submitAndWait();

            try self.staging.download(self, out[off .. off + n]);
            off += n;
        }
    }

    pub fn createPipeline(self: *Context, spirv_words: []const u32, num_bindings: u32, push_bytes: u32) Error!Pipeline {
        if (push_bytes % 4 != 0) return error.InvalidPushConstants;
        const smci = VkShaderModuleCreateInfo{
            .codeSize = spirv_words.len * @sizeOf(u32),
            .pCode = spirv_words.ptr,
        };
        var shader: VkShaderModule = 0;
        try check(self.vkCreateShaderModule(self.device, &smci, null, &shader));
        errdefer self.vkDestroyShaderModule(self.device, shader, null);

        var bindings: [MAX_BINDINGS]VkDescriptorSetLayoutBinding = undefined;
        if (num_bindings > MAX_BINDINGS) return error.VulkanFailed;
        for (0..num_bindings) |i| bindings[i] = .{ .binding = @intCast(i) };

        const dslci = VkDescriptorSetLayoutCreateInfo{ .bindingCount = num_bindings, .pBindings = &bindings };
        var dsl: VkDescriptorSetLayout = 0;
        try check(self.vkCreateDescriptorSetLayout(self.device, &dslci, null, &dsl));
        errdefer self.vkDestroyDescriptorSetLayout(self.device, dsl, null);

        const pc_range = VkPushConstantRange{ .size = push_bytes };
        const plci = VkPipelineLayoutCreateInfo{
            .pSetLayouts = &dsl,
            .pushConstantRangeCount = if (push_bytes > 0) 1 else 0,
            .pPushConstantRanges = if (push_bytes > 0) &pc_range else null,
        };
        var layout: VkPipelineLayout = 0;
        try check(self.vkCreatePipelineLayout(self.device, &plci, null, &layout));
        errdefer self.vkDestroyPipelineLayout(self.device, layout, null);

        const cpci = VkComputePipelineCreateInfo{
            .stage = .{ .module = shader },
            .layout = layout,
        };
        var pipe: VkPipeline = 0;
        try check(self.vkCreateComputePipelines(self.device, 0, 1, &cpci, null, &pipe));

        return .{
            .shader = shader,
            .dsl = dsl,
            .layout = layout,
            .handle = pipe,
            .num_bindings = num_bindings,
            .push_bytes = push_bytes,
        };
    }

    // Resources referenced by a timed-out submission must remain alive until the queue drains.
    fn drainPending(self: *Context) void {
        if (self.pending) {
            _ = self.vkQueueWaitIdle(self.queue);
            self.pending = false;
        }
    }

    fn requireIdle(self: *const Context) Error!void {
        if (self.recording) return error.BatchInProgress;
        if (self.pending) return error.FenceTimeout;
    }

    fn barrier(self: *Context, src: u32, dst: u32, written: u32, access: u32) void {
        const memory = VkMemoryBarrier{ .srcAccessMask = written, .dstAccessMask = access };
        self.vkCmdPipelineBarrier(self.cmd_buf, src, dst, 0, 1, &memory, 0, null, 0, null);
    }

    fn beforeTransfer(self: *Context) void {
        self.barrier(host_stage | compute_stage | transfer_stage, transfer_stage, host_write | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, transfer_access);
    }

    fn afterTransfer(self: *Context) void {
        self.barrier(transfer_stage, compute_stage | host_stage, VK_ACCESS_TRANSFER_WRITE_BIT, shader_access | host_read);
    }

    pub fn beginCmd(self: *Context) Error!void {
        try self.requireIdle();
        try check(self.vkResetCommandBuffer(self.cmd_buf, 0));
        const bi = VkCommandBufferBeginInfo{};
        try check(self.vkBeginCommandBuffer(self.cmd_buf, &bi));
        self.recording = true;
    }

    pub fn submitAndWait(self: *Context) Error!void {
        if (!self.recording) return error.NoBatch;
        defer self.recording = false;
        try check(self.vkEndCommandBuffer(self.cmd_buf));
        try check(self.vkResetFences(self.device, 1, &self.fence));
        const si = VkSubmitInfo{ .pCommandBuffers = &self.cmd_buf };
        try check(self.vkQueueSubmit(self.queue, 1, &si, self.fence));
        self.pending = true;
        try check(self.vkWaitForFences(self.device, 1, &self.fence, 1, 10_000_000_000));
        self.pending = false;
    }

    /// Begins a batched compute command buffer and resets the descriptor pool for the batch.
    pub fn beginBatch(self: *Context) Error!void {
        try self.requireIdle();
        try check(self.vkResetDescriptorPool(self.device, self.desc_pool, 0));
        try self.beginCmd();
        self.sets_used = 0;
        self.descriptors_used = 0;
        self.barrier(host_stage | transfer_stage, compute_stage, host_write | VK_ACCESS_TRANSFER_WRITE_BIT, shader_access);
    }

    /// Records one compute dispatch with a `SHADER_WRITE -> SHADER_READ` barrier after it.
    pub fn dispatch(
        self: *Context,
        pipe: *const Pipeline,
        buffers: []const *const Buffer,
        push_bytes: []const u8,
        gx: u32,
        gy: u32,
        gz: u32,
    ) Error!void {
        if (push_bytes.len != pipe.push_bytes or push_bytes.len % 4 != 0) return error.InvalidPushConstants;
        if (!self.recording) return error.NoBatch;
        if (buffers.len != pipe.num_bindings) return error.VulkanFailed;

        // Some drivers allow over-allocation. Roll over deterministically at either limit.
        if (self.sets_used == max_sets or self.descriptors_used + buffers.len > max_descriptors) {
            try self.endBatch();
            try self.beginBatch();
        }
        const dsai = VkDescriptorSetAllocateInfo{
            .descriptorPool = self.desc_pool,
            .pSetLayouts = &pipe.dsl,
        };
        var ds: VkDescriptorSet = 0;
        try check(self.vkAllocateDescriptorSets(self.device, &dsai, &ds));
        self.sets_used += 1;
        self.descriptors_used += buffers.len;

        var infos: [MAX_BINDINGS]VkDescriptorBufferInfo = undefined;
        var writes: [MAX_BINDINGS]VkWriteDescriptorSet = undefined;
        for (buffers, 0..) |buf, i| {
            infos[i] = .{ .buffer = buf.handle };
            writes[i] = .{
                .dstSet = ds,
                .dstBinding = @intCast(i),
                .pBufferInfo = &infos[i],
            };
        }
        self.vkUpdateDescriptorSets(self.device, @intCast(buffers.len), &writes, 0, null);

        self.vkCmdBindPipeline(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.handle);
        self.vkCmdBindDescriptorSets(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, null);
        if (pipe.push_bytes > 0) {
            self.vkCmdPushConstants(self.cmd_buf, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pipe.push_bytes, push_bytes.ptr);
        }
        self.vkCmdDispatch(self.cmd_buf, gx, gy, gz);

        self.barrier(compute_stage, compute_stage, VK_ACCESS_SHADER_WRITE_BIT, shader_access);
    }

    pub fn endBatch(self: *Context) Error!void {
        if (!self.recording) return error.NoBatch;
        self.barrier(compute_stage, transfer_stage | host_stage, VK_ACCESS_SHADER_WRITE_BIT, transfer_access | host_read);
        try self.submitAndWait();
    }
};

test "64-bit Vulkan runtime ABI" {
    if (@sizeOf(usize) != 8) return error.SkipZigTest;
    const abi = @import("abi.zig").expect;
    try abi(VkQueueFamilyProperties, 24, 4, null, .{ .queueFlags = 0, .queueCount = 4, .timestampValidBits = 8, .minImageTransferGranularity = 12 });
    try abi(VkDeviceQueueCreateInfo, 40, 8, 2, .{ .sType = 0, .pNext = 8, .flags = 16, .queueFamilyIndex = 20, .queueCount = 24, .pQueuePriorities = 32 });
    try abi(VkDeviceCreateInfo, 72, 8, 3, .{ .sType = 0, .pNext = 8, .flags = 16, .queueCreateInfoCount = 20, .pQueueCreateInfos = 24, .enabledLayerCount = 32, .ppEnabledLayerNames = 40, .enabledExtensionCount = 48, .ppEnabledExtensionNames = 56, .pEnabledFeatures = 64 });
    try abi(VkBufferCreateInfo, 56, 8, 12, .{ .sType = 0, .pNext = 8, .flags = 16, .size = 24, .usage = 32, .sharingMode = 36, .queueFamilyIndexCount = 40, .pQueueFamilyIndices = 48 });
    try abi(VkMemoryRequirements, 24, 8, null, .{ .size = 0, .alignment = 8, .memoryTypeBits = 16 });
    try abi(VkMemoryAllocateInfo, 32, 8, 5, .{ .sType = 0, .pNext = 8, .allocationSize = 16, .memoryTypeIndex = 24 });
    try abi(VkShaderModuleCreateInfo, 40, 8, 16, .{ .sType = 0, .pNext = 8, .flags = 16, .codeSize = 24, .pCode = 32 });
    try abi(VkDescriptorSetLayoutBinding, 24, 8, null, .{ .binding = 0, .descriptorType = 4, .descriptorCount = 8, .stageFlags = 12, .pImmutableSamplers = 16 });
    try abi(VkDescriptorSetLayoutCreateInfo, 32, 8, 32, .{ .sType = 0, .pNext = 8, .flags = 16, .bindingCount = 20, .pBindings = 24 });
    try abi(VkPushConstantRange, 12, 4, null, .{ .stageFlags = 0, .offset = 4, .size = 8 });
    try abi(VkPipelineLayoutCreateInfo, 48, 8, 30, .{ .sType = 0, .pNext = 8, .flags = 16, .setLayoutCount = 20, .pSetLayouts = 24, .pushConstantRangeCount = 32, .pPushConstantRanges = 40 });
    try abi(VkPipelineShaderStageCreateInfo, 48, 8, 18, .{ .sType = 0, .pNext = 8, .flags = 16, .stage = 20, .module = 24, .pName = 32, .pSpecializationInfo = 40 });
    try abi(VkComputePipelineCreateInfo, 96, 8, 29, .{ .sType = 0, .pNext = 8, .flags = 16, .stage = 24, .layout = 72, .basePipelineHandle = 80, .basePipelineIndex = 88 });
    try abi(VkDescriptorPoolSize, 8, 4, null, .{ .type = 0, .descriptorCount = 4 });
    try abi(VkDescriptorPoolCreateInfo, 40, 8, 33, .{ .sType = 0, .pNext = 8, .flags = 16, .maxSets = 20, .poolSizeCount = 24, .pPoolSizes = 32 });
    try abi(VkDescriptorSetAllocateInfo, 40, 8, 34, .{ .sType = 0, .pNext = 8, .descriptorPool = 16, .descriptorSetCount = 24, .pSetLayouts = 32 });
    try abi(VkDescriptorBufferInfo, 24, 8, null, .{ .buffer = 0, .offset = 8, .range = 16 });
    try abi(VkWriteDescriptorSet, 64, 8, 35, .{ .sType = 0, .pNext = 8, .dstSet = 16, .dstBinding = 24, .dstArrayElement = 28, .descriptorCount = 32, .descriptorType = 36, .pImageInfo = 40, .pBufferInfo = 48, .pTexelBufferView = 56 });
    try abi(VkCommandPoolCreateInfo, 24, 8, 39, .{ .sType = 0, .pNext = 8, .flags = 16, .queueFamilyIndex = 20 });
    try abi(VkCommandBufferAllocateInfo, 32, 8, 40, .{ .sType = 0, .pNext = 8, .commandPool = 16, .level = 24, .commandBufferCount = 28 });
    try abi(VkCommandBufferBeginInfo, 32, 8, 42, .{ .sType = 0, .pNext = 8, .flags = 16, .pInheritanceInfo = 24 });
    try abi(VkFenceCreateInfo, 24, 8, 8, .{ .sType = 0, .pNext = 8, .flags = 16 });
    try abi(VkSubmitInfo, 72, 8, 4, .{ .sType = 0, .pNext = 8, .waitSemaphoreCount = 16, .pWaitSemaphores = 24, .pWaitDstStageMask = 32, .commandBufferCount = 40, .pCommandBuffers = 48, .signalSemaphoreCount = 56, .pSignalSemaphores = 64 });
    try abi(VkMemoryBarrier, 24, 8, 46, .{ .sType = 0, .pNext = 8, .srcAccessMask = 16, .dstAccessMask = 20 });
    try abi(VkBufferCopy, 24, 8, null, .{ .srcOffset = 0, .dstOffset = 8, .size = 16 });
}

test "reject invalid recording, push sizes and buffer sizes before calling Vulkan" {
    const t = std.testing;
    var ctx: Context = undefined;
    ctx.recording = true;
    ctx.pending = false;
    var b = Buffer{};
    try t.expectError(error.BatchInProgress, b.upload(&ctx, &.{}));
    try t.expectError(error.BatchInProgress, b.download(&ctx, &.{}));
    try t.expectError(error.BatchInProgress, ctx.beginBatch());
    try t.expectError(error.InvalidBufferSize, ctx.createBuffer(0, false));
    try t.expectError(error.InvalidPushConstants, ctx.createPipeline(&.{}, 0, 2));
    const pc: [8]u8 = @splat(0);
    for ([_]usize{ 0, 2, 8 }) |n| try t.expectError(error.InvalidPushConstants, ctx.dispatch(&.{ .push_bytes = 4 }, &.{}, pc[0..n], 1, 1, 1));
    ctx.recording = false;
    try t.expectError(error.NoBatch, ctx.endBatch());
}

test "coherent mapping requires both flags and Vulkan failures stay distinct" {
    var ctx: Context = undefined;
    ctx.mem_props.memoryTypeCount = 2;
    ctx.mem_props.memoryTypes[0] = .{ .propertyFlags = 2, .heapIndex = 0 };
    ctx.mem_props.memoryTypes[1] = .{ .propertyFlags = 6, .heapIndex = 0 };
    const both = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    try std.testing.expectError(error.NoMemoryType, ctx.findMemoryType(1, both));
    try std.testing.expectEqual(1, try ctx.findMemoryType(3, both));
    try std.testing.expectError(error.DeviceLost, check(-4));
    try std.testing.expectError(error.FenceTimeout, check(2));
    try std.testing.expectError(error.VulkanFailed, check(-2));
}

test "fence timeout is bounded and prevents command buffer reuse" {
    const mock = struct {
        fn end(_: VkCommandBuffer) callconv(.c) i32 {
            return VK_SUCCESS;
        }
        fn reset(_: VkDevice, _: u32, _: *const VkFence) callconv(.c) i32 {
            return VK_SUCCESS;
        }
        fn submit(_: VkQueue, _: u32, _: *const VkSubmitInfo, _: VkFence) callconv(.c) i32 {
            return VK_SUCCESS;
        }
        fn wait(_: VkDevice, _: u32, _: *const VkFence, _: u32, timeout: u64) callconv(.c) i32 {
            if (timeout == 0 or timeout > 10_000_000_000) return -1;
            return 2;
        }
    };
    var ctx: Context = undefined;
    ctx.recording = true;
    ctx.device = null;
    ctx.queue = null;
    ctx.cmd_buf = null;
    ctx.fence = 1;
    ctx.vkEndCommandBuffer = mock.end;
    ctx.vkResetFences = mock.reset;
    ctx.vkQueueSubmit = mock.submit;
    ctx.vkWaitForFences = mock.wait;
    try std.testing.expectError(error.FenceTimeout, ctx.submitAndWait());
    try std.testing.expectError(error.FenceTimeout, ctx.beginBatch());
}
