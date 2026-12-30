const std = @import("std");
const builtin = @import("builtin");

pub const VK_SUCCESS: i32 = 0;
pub const VK_INCOMPLETE: i32 = 5;
pub const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);
pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x1;
pub const MAX_DEVICES: usize = 8;
pub const MAX_EXTS: usize = 512;

pub const VkInstance = ?*opaque {};
pub const VkPhysicalDevice = ?*opaque {};
pub const VkAllocationCallbacks = opaque {};

pub const VkApplicationInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_APPLICATION_INFO,
    pNext: ?*const anyopaque = null,
    pApplicationName: ?[*:0]const u8 = null,
    applicationVersion: u32 = 0,
    pEngineName: ?[*:0]const u8 = null,
    engineVersion: u32 = 0,
    apiVersion: u32 = VK_API_VERSION_1_2,
};

pub const VkInstanceCreateInfo = extern struct {
    sType: u32 = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: u32 = 0,
    pApplicationInfo: ?*const VkApplicationInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
};

pub const VkPhysicalDeviceLimits = extern struct {
    raw: [63]u64,
};

pub const VkPhysicalDeviceSparseProperties = extern struct {
    raw: [5]u32,
};

pub const VkPhysicalDeviceProperties = extern struct {
    apiVersion: u32,
    driverVersion: u32,
    vendorID: u32,
    deviceID: u32,
    deviceType: u32,
    deviceName: [256]u8,
    pipelineCacheUUID: [16]u8,
    limits: VkPhysicalDeviceLimits,
    sparseProperties: VkPhysicalDeviceSparseProperties,
};

pub const VkMemoryType = extern struct {
    propertyFlags: u32,
    heapIndex: u32,
};

pub const VkMemoryHeap = extern struct {
    size: u64,
    flags: u32,
};

pub const VkPhysicalDeviceMemoryProperties = extern struct {
    memoryTypeCount: u32,
    memoryTypes: [32]VkMemoryType,
    memoryHeapCount: u32,
    memoryHeaps: [16]VkMemoryHeap,
};

pub const VkExtensionProperties = extern struct {
    extensionName: [256]u8,
    specVersion: u32,
};

const VkPhysicalDeviceIDProperties = extern struct {
    sType: u32 = 1000071004,
    pNext: ?*anyopaque = null,
    deviceUUID: [16]u8 = undefined,
    driverUUID: [16]u8 = undefined,
    deviceLUID: [8]u8 = undefined,
    deviceNodeMask: u32 = undefined,
    deviceLUIDValid: u32 = undefined,
};
const VkPhysicalDeviceProperties2 = extern struct {
    sType: u32 = 1000059001,
    pNext: ?*anyopaque,
    properties: VkPhysicalDeviceProperties = undefined,
};
pub const GetProperties2 = *const fn (VkPhysicalDevice, *VkPhysicalDeviceProperties2) callconv(.c) void;

const VkPhysicalDeviceSubgroupProperties = extern struct {
    sType: u32 = 1000094000,
    pNext: ?*anyopaque = null,
    subgroupSize: u32 = 0,
    supportedStages: u32 = 0,
    supportedOperations: u32 = 0,
    quadOperationsInAllStages: u32 = 0,
};

/// Invocations per compute subgroup unless a pipeline asks for another size.
/// Nanoseconds per timestamp tick.
pub fn timestampPeriod(get: GetProperties2, phys: VkPhysicalDevice) f32 {
    var props = VkPhysicalDeviceProperties2{ .pNext = null };
    get(phys, &props);
    return std.mem.bytesToValue(f32, std.mem.asBytes(&props.properties.limits)[424..428]);
}

pub const SubgroupInfo = struct {
    size: u32 = 0,
    supported_stages: u32 = 0,
    supported_operations: u32 = 0,
};

pub fn subgroupInfo(get: GetProperties2, phys: VkPhysicalDevice) SubgroupInfo {
    var sub = VkPhysicalDeviceSubgroupProperties{};
    var props = VkPhysicalDeviceProperties2{ .pNext = &sub };
    get(phys, &props);
    return .{
        .size = sub.subgroupSize,
        .supported_stages = sub.supportedStages,
        .supported_operations = sub.supportedOperations,
    };
}

pub fn subgroupSize(get: GetProperties2, phys: VkPhysicalDevice) u32 {
    return subgroupInfo(get, phys).size;
}

const VkPhysicalDeviceExternalMemoryHostPropertiesEXT = extern struct {
    sType: u32 = 1000178002,
    pNext: ?*anyopaque = null,
    minImportedHostPointerAlignment: u64 = 0,
};

pub fn minHostImportAlignment(get: GetProperties2, phys: VkPhysicalDevice) u64 {
    var host = VkPhysicalDeviceExternalMemoryHostPropertiesEXT{};
    var props = VkPhysicalDeviceProperties2{ .pNext = &host };
    get(phys, &props);
    return host.minImportedHostPointerAlignment;
}

pub fn hasExtension(lib: anytype, phys: VkPhysicalDevice, name: []const u8) bool {
    const vkEnumExts = lib.lookup(PfnEnumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties") orelse return false;
    var ext_count: u32 = 0;
    if (vkEnumExts(phys, null, &ext_count, null) != VK_SUCCESS or ext_count == 0) return false;
    var exts: [MAX_EXTS]VkExtensionProperties = undefined;
    var ext_got: u32 = @intCast(@min(@as(usize, ext_count), MAX_EXTS));
    const erc = vkEnumExts(phys, null, &ext_got, &exts);
    if (erc != VK_SUCCESS and erc != VK_INCOMPLETE) return false;
    for (exts[0..ext_got]) |*ext| {
        const ez = std.mem.indexOfScalar(u8, &ext.extensionName, 0) orelse ext.extensionName.len;
        if (std.mem.eql(u8, ext.extensionName[0..ez], name)) return true;
    }
    return false;
}

pub fn physicalUuid(get: GetProperties2, phys: VkPhysicalDevice) [16]u8 {
    var id = VkPhysicalDeviceIDProperties{};
    var props = VkPhysicalDeviceProperties2{ .pNext = &id };
    get(phys, &props);
    return id.deviceUUID;
}

const MatrixProperties = extern struct {
    sType: u32 = 1000506001,
    pNext: ?*anyopaque = null,
    rows: u32 = 0,
    cols: u32 = 0,
    depth: u32 = 0,
    /// Component types of `a * b + c = r`: 0 is FP16, 1 FP32.
    types: [4]u32 = @splat(0),
    saturating: u32 = 0,
    scope: u32 = 0,
};

fn MatrixFeatureBits(comptime n: usize) type {
    return extern struct { sType: u32, pNext: ?*anyopaque = null, bits: [n]u32 = @splat(0) };
}

const VkPhysicalDeviceFeatures2 = extern struct {
    sType: u32 = 1000059000,
    pNext: ?*anyopaque = null,
    features: [55]u32 = @splat(0),
};

const GetFeatures2 = *const fn (VkPhysicalDevice, *VkPhysicalDeviceFeatures2) callconv(.c) void;

/// Whether all five feature bits required by `Context.initOpts` for cooperative matrices are supported.
pub fn hasMatrixFeatures(lib: anytype, phys: VkPhysicalDevice) bool {
    const get_features = lib.lookup(GetFeatures2, "vkGetPhysicalDeviceFeatures2") orelse return false;
    var sync2 = MatrixFeatureBits(1){ .sType = 1000314007 };
    var matrix = MatrixFeatureBits(2){ .sType = 1000506000, .pNext = &sync2 };
    var model = MatrixFeatureBits(3){ .sType = 1000211000, .pNext = &matrix };
    var float16 = MatrixFeatureBits(2){ .sType = 1000082000, .pNext = &model };
    var storage16 = MatrixFeatureBits(4){ .sType = 1000083000, .pNext = &float16 };
    var f2 = VkPhysicalDeviceFeatures2{ .pNext = &storage16 };
    get_features(phys, &f2);
    return storage16.bits[0] != 0 and float16.bits[0] != 0 and model.bits[0] != 0 and matrix.bits[0] != 0 and sync2.bits[0] != 0;
}

/// Whether one subgroup of 64 lanes can multiply 16x16 matrices of 16-bit floats and add the result to 32-bit floats.
pub fn hasMatrices(lib: anytype, instance: VkInstance, get: GetProperties2, phys: VkPhysicalDevice) bool {
    if (subgroupSize(get, phys) != 64) return false;
    if (!hasExtension(lib, phys, "VK_KHR_cooperative_matrix")) return false;
    if (!hasExtension(lib, phys, "VK_KHR_synchronization2")) return false;
    if (!hasMatrixFeatures(lib, phys)) return false;
    const proc = lib.lookup(*const fn (VkInstance, [*:0]const u8) callconv(.c) ?*const anyopaque, "vkGetInstanceProcAddr") orelse return false;
    const query: *const fn (VkPhysicalDevice, *u32, ?[*]MatrixProperties) callconv(.c) i32 = @ptrCast(@alignCast(proc(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR") orelse return false));
    var list: [64]MatrixProperties = @splat(.{});
    var n: u32 = list.len;
    const rc = query(phys, &n, &list);
    if (rc != VK_SUCCESS and rc != VK_INCOMPLETE) return false;
    return for (list[0..n]) |p| {
        if (p.rows == 16 and p.cols == 16 and p.depth == 16 and p.scope == 3 and std.mem.eql(u32, &p.types, &.{ 0, 0, 1, 1 })) break true;
    } else false;
}

const PfnCreateInstance = *const fn (*const VkInstanceCreateInfo, ?*const VkAllocationCallbacks, *VkInstance) callconv(.c) i32;
const PfnDestroyInstance = *const fn (VkInstance, ?*const VkAllocationCallbacks) callconv(.c) void;
const PfnEnumeratePhysicalDevices = *const fn (VkInstance, *u32, ?[*]VkPhysicalDevice) callconv(.c) i32;
const PfnGetPhysicalDeviceProperties = *const fn (VkPhysicalDevice, *VkPhysicalDeviceProperties) callconv(.c) void;
const PfnGetPhysicalDeviceMemoryProperties = *const fn (VkPhysicalDevice, *VkPhysicalDeviceMemoryProperties) callconv(.c) void;
const PfnEnumerateDeviceExtensionProperties = *const fn (VkPhysicalDevice, ?[*:0]const u8, *u32, ?[*]VkExtensionProperties) callconv(.c) i32;

pub const DeviceInfo = struct {
    uuid: [16]u8 = @splat(0),
    name_buf: [256]u8 = @splat(0),
    name_len: usize = 0,
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    device_type: u32 = 0,
    api_version: u32 = 0,
    driver_version: u32 = 0,
    vram_mib: u64 = 0,
    has_coopmat: bool = false,
    has_coopmat_usable: bool = false,
    has_sync2: bool = false,
    has_ext_mem_host: bool = false,
    min_host_import_align: u64 = 0,
    subgroup_size: u32 = 0,
    subgroup_stages: u32 = 0,
    subgroup_ops: u32 = 0,
    has_fp16_int8: bool = false,
    has_int_dot: bool = false,
    has_subgroup_size_ctrl: bool = false,

    pub fn name(self: *const DeviceInfo) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn isDiscrete(self: *const DeviceInfo) bool {
        return self.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    }
};

pub const ProbeError = error{
    LibraryNotFound,
    SymbolMissing,
    CreateInstanceFailed,
    EnumerateFailed,
};

const WinLib = struct {
    extern "kernel32" fn LoadLibraryA(name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(module: *anyopaque, proc_name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn FreeLibrary(module: *anyopaque) callconv(.winapi) i32;
};

const NativeLib = struct {
    win: if (builtin.os.tag == .windows) *anyopaque else void,
    dyn: if (builtin.os.tag == .windows) void else std.DynLib,

    fn open(comptime name: [:0]const u8) ProbeError!NativeLib {
        if (builtin.os.tag == .windows) {
            const h = WinLib.LoadLibraryA(name.ptr) orelse return error.LibraryNotFound;
            return .{ .win = h, .dyn = {} };
        }
        const d = std.DynLib.open(name) catch return error.LibraryNotFound;
        return .{ .win = {}, .dyn = d };
    }

    fn close(self: *NativeLib) void {
        if (builtin.os.tag == .windows) {
            _ = WinLib.FreeLibrary(self.win);
        } else {
            self.dyn.close();
        }
    }

    fn lookup(self: *NativeLib, comptime T: type, comptime proc: [:0]const u8) ?T {
        if (builtin.os.tag == .windows) {
            const raw = WinLib.GetProcAddress(self.win, proc.ptr) orelse return null;
            return @ptrCast(@alignCast(raw));
        }
        return self.dyn.lookup(T, proc);
    }
};

pub fn probeDevices(out: []DeviceInfo) ProbeError!usize {
    const lib_name = if (builtin.os.tag == .windows) "vulkan-1.dll" else "libvulkan.so.1";
    var lib = try NativeLib.open(lib_name);
    defer lib.close();

    const vkCreateInstance = lib.lookup(PfnCreateInstance, "vkCreateInstance") orelse return error.SymbolMissing;
    const vkDestroyInstance = lib.lookup(PfnDestroyInstance, "vkDestroyInstance") orelse return error.SymbolMissing;
    const vkEnumPhys = lib.lookup(PfnEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices") orelse return error.SymbolMissing;
    const get2 = lib.lookup(GetProperties2, "vkGetPhysicalDeviceProperties2") orelse return error.SymbolMissing;
    const vkGetProps = lib.lookup(PfnGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties") orelse return error.SymbolMissing;
    const vkGetMemProps = lib.lookup(PfnGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties") orelse return error.SymbolMissing;
    const vkEnumExts = lib.lookup(PfnEnumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties") orelse return error.SymbolMissing;

    const app = VkApplicationInfo{ .pApplicationName = "spindle", .pEngineName = "spindle", .apiVersion = VK_API_VERSION_1_2 };
    const ci = VkInstanceCreateInfo{ .pApplicationInfo = &app };
    var instance: VkInstance = null;
    if (vkCreateInstance(&ci, null, &instance) != VK_SUCCESS) return error.CreateInstanceFailed;
    defer vkDestroyInstance(instance, null);

    var count: u32 = 0;
    if (vkEnumPhys(instance, &count, null) != VK_SUCCESS) return error.EnumerateFailed;
    if (count == 0) return 0;

    var devs: [MAX_DEVICES]VkPhysicalDevice = @splat(null);
    const capped: u32 = @intCast(@min(@as(usize, count), @min(out.len, MAX_DEVICES)));
    var got: u32 = capped;
    const rc = vkEnumPhys(instance, &got, &devs);
    if (rc != VK_SUCCESS and rc != VK_INCOMPLETE) return error.EnumerateFailed;

    var exts: [MAX_EXTS]VkExtensionProperties = undefined;
    for (0..got) |i| {
        var props: VkPhysicalDeviceProperties = undefined;
        vkGetProps(devs[i], &props);

        var mem: VkPhysicalDeviceMemoryProperties = undefined;
        vkGetMemProps(devs[i], &mem);

        var vram: u64 = 0;
        for (0..@min(mem.memoryHeapCount, 16)) |h| {
            if ((mem.memoryHeaps[h].flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                vram += mem.memoryHeaps[h].size;
            }
        }

        var info = DeviceInfo{
            .uuid = physicalUuid(get2, devs[i]),
            .vendor_id = props.vendorID,
            .device_id = props.deviceID,
            .device_type = props.deviceType,
            .api_version = props.apiVersion,
            .driver_version = props.driverVersion,
            .vram_mib = vram / (1024 * 1024),
        };
        const z = std.mem.indexOfScalar(u8, &props.deviceName, 0) orelse props.deviceName.len;
        @memcpy(info.name_buf[0..z], props.deviceName[0..z]);
        info.name_len = z;

        var ext_count: u32 = 0;
        if (vkEnumExts(devs[i], null, &ext_count, null) == VK_SUCCESS and ext_count > 0) {
            var ext_got: u32 = @intCast(@min(@as(usize, ext_count), MAX_EXTS));
            const erc = vkEnumExts(devs[i], null, &ext_got, &exts);
            if (erc == VK_SUCCESS or erc == VK_INCOMPLETE) {
                for (exts[0..ext_got]) |*ext| {
                    const ez = std.mem.indexOfScalar(u8, &ext.extensionName, 0) orelse ext.extensionName.len;
                    const ename = ext.extensionName[0..ez];
                    if (std.mem.eql(u8, ename, "VK_KHR_cooperative_matrix")) info.has_coopmat = true;
                    if (std.mem.eql(u8, ename, "VK_KHR_synchronization2")) info.has_sync2 = true;
                    if (std.mem.eql(u8, ename, "VK_EXT_external_memory_host")) info.has_ext_mem_host = true;
                    if (std.mem.eql(u8, ename, "VK_KHR_shader_float16_int8")) info.has_fp16_int8 = true;
                    if (std.mem.eql(u8, ename, "VK_KHR_shader_integer_dot_product")) info.has_int_dot = true;
                    if (std.mem.eql(u8, ename, "VK_EXT_subgroup_size_control")) info.has_subgroup_size_ctrl = true;
                }
            }
        }
        const sub = subgroupInfo(get2, devs[i]);
        info.subgroup_size = sub.size;
        info.subgroup_stages = sub.supported_stages;
        info.subgroup_ops = sub.supported_operations;
        if (info.has_ext_mem_host) info.min_host_import_align = minHostImportAlignment(get2, devs[i]);
        info.has_coopmat_usable = info.has_coopmat and info.has_sync2 and hasMatrices(&lib, instance, get2, devs[i]);
        out[i] = info;
    }
    return got;
}

test "64-bit Vulkan loader ABI" {
    if (@sizeOf(usize) != 8) return error.SkipZigTest;
    try std.testing.expectEqual(56, @sizeOf(MatrixProperties));
    const abi = @import("abi.zig").expect;
    try std.testing.expectEqual(8, @sizeOf(VkInstance));
    try abi(VkApplicationInfo, 48, 8, 0, .{ .sType = 0, .pNext = 8, .pApplicationName = 16, .applicationVersion = 24, .pEngineName = 32, .engineVersion = 40, .apiVersion = 44 });
    try abi(VkInstanceCreateInfo, 64, 8, 1, .{ .sType = 0, .pNext = 8, .flags = 16, .pApplicationInfo = 24, .enabledLayerCount = 32, .ppEnabledLayerNames = 40, .enabledExtensionCount = 48, .ppEnabledExtensionNames = 56 });
    try abi(VkPhysicalDeviceLimits, 504, 8, null, .{ .raw = 0 });
    try abi(VkPhysicalDeviceSparseProperties, 20, 4, null, .{ .raw = 0 });
    try abi(VkPhysicalDeviceProperties, 824, 8, null, .{ .apiVersion = 0, .driverVersion = 4, .vendorID = 8, .deviceID = 12, .deviceType = 16, .deviceName = 20, .pipelineCacheUUID = 276, .limits = 296, .sparseProperties = 800 });
    try abi(VkMemoryType, 8, 4, null, .{ .propertyFlags = 0, .heapIndex = 4 });
    try abi(VkMemoryHeap, 16, 8, null, .{ .size = 0, .flags = 8 });
    try abi(VkPhysicalDeviceMemoryProperties, 520, 8, null, .{ .memoryTypeCount = 0, .memoryTypes = 4, .memoryHeapCount = 260, .memoryHeaps = 264 });
    try abi(VkExtensionProperties, 260, 4, null, .{ .extensionName = 0, .specVersion = 256 });
    try abi(VkPhysicalDeviceIDProperties, 64, 8, 1000071004, .{ .sType = 0, .pNext = 8, .deviceUUID = 16, .driverUUID = 32, .deviceLUID = 48, .deviceNodeMask = 56, .deviceLUIDValid = 60 });
    try abi(VkPhysicalDeviceProperties2, 840, 8, 1000059001, .{ .sType = 0, .pNext = 8, .properties = 16 });
}
