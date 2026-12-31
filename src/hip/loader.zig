//! AMD HIP runtime ABI. No SDK headers or link-time HIP dependency.
const std = @import("std");
const builtin = @import("builtin");

pub const Status = c_int;
pub const Stream = ?*opaque {};
pub const Event = ?*opaque {};
pub const Module = ?*opaque {};
pub const Function = ?*opaque {};

pub const MemcpyKind = enum(c_uint) {
    host_to_device = 1,
    device_to_host = 2,
    device_to_device = 3,
};

/// Output storage, not a complete hipDeviceProp_t declaration. The legacy
/// and R0600 ABIs both start with name[256], but even totalGlobalMem moved
/// when ROCm 6 inserted the UUID and LUID. Reserve 4 KiB aligned for size_t
/// and read only the common prefix. Query memory separately via hipMemGetInfo.
/// Check both the prefix and storage size before enabling a new ABI suffix.
pub const DeviceProperties = extern struct {
    name: [256]u8 = @splat(0),
    opaque_tail: [480]u64 = undefined,
};

/// Field names are the exported C symbols. Keep the property ABI choice in
/// one place so callers cannot accidentally parse a version-specific field.
pub const Api = struct {
    hipInit: *const fn (c_uint) callconv(.c) Status,
    hipGetDeviceCount: *const fn (*c_int) callconv(.c) Status,
    hipSetDevice: *const fn (c_int) callconv(.c) Status,
    hipGetDeviceProperties: *const fn (*DeviceProperties, c_int) callconv(.c) Status,
    hipMemGetInfo: *const fn (*usize, *usize) callconv(.c) Status,
    hipMalloc: *const fn (*?*anyopaque, usize) callconv(.c) Status,
    hipFree: *const fn (?*anyopaque) callconv(.c) Status,
    hipHostMalloc: *const fn (*?*anyopaque, usize, c_uint) callconv(.c) Status,
    hipHostFree: *const fn (?*anyopaque) callconv(.c) Status,
    hipMemcpyAsync: *const fn (*anyopaque, *const anyopaque, usize, MemcpyKind, Stream) callconv(.c) Status,
    hipModuleLoadData: *const fn (*Module, *const anyopaque) callconv(.c) Status,
    hipModuleGetFunction: *const fn (*Function, Module, [*:0]const u8) callconv(.c) Status,
    hipModuleUnload: *const fn (Module) callconv(.c) Status,
    hipModuleLaunchKernel: *const fn (Function, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Stream, ?[*]const *const anyopaque, ?[*]const *const anyopaque) callconv(.c) Status,
    hipStreamCreate: *const fn (*Stream) callconv(.c) Status,
    hipStreamDestroy: *const fn (Stream) callconv(.c) Status,
    hipStreamSynchronize: *const fn (Stream) callconv(.c) Status,
    hipEventCreate: *const fn (*Event) callconv(.c) Status,
    hipEventDestroy: *const fn (Event) callconv(.c) Status,
    hipEventRecord: *const fn (Event, Stream) callconv(.c) Status,
    hipEventSynchronize: *const fn (Event) callconv(.c) Status,
    hipEventElapsedTime: *const fn (*f32, Event, Event) callconv(.c) Status,

    fn bind(lib: anytype) error{HipUnavailable}!Api {
        var api: Api = undefined;
        inline for (@typeInfo(Api).@"struct".field_names) |name| {
            const T = @FieldType(Api, name);
            @field(api, name) = if (comptime std.mem.eql(u8, name, "hipGetDeviceProperties"))
                lib.lookup(T, "hipGetDevicePropertiesR0600") orelse
                    lib.lookup(T, "hipGetDevicePropertiesR0000") orelse
                    lib.lookup(T, name) orelse return error.HipUnavailable
            else
                lib.lookup(T, name) orelse return error.HipUnavailable;
        }
        return api;
    }
};

const WindowsLib = struct {
    handle: *anyopaque,

    extern "kernel32" fn LoadLibraryA([*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn FreeLibrary(*anyopaque) callconv(.winapi) i32;
    extern "kernel32" fn GetProcAddress(*anyopaque, [*:0]const u8) callconv(.winapi) ?*anyopaque;

    fn open(name: [:0]const u8) error{HipUnavailable}!WindowsLib {
        return .{ .handle = LoadLibraryA(name.ptr) orelse return error.HipUnavailable };
    }

    fn lookup(self: *WindowsLib, comptime T: type, name: [:0]const u8) ?T {
        return @ptrCast(@alignCast(GetProcAddress(self.handle, name.ptr) orelse return null));
    }

    fn close(self: *WindowsLib) void {
        _ = FreeLibrary(self.handle);
    }
};

// HIP needs the OS dynamic linker to resolve its own dependencies. Zig's
// freestanding ELF loader cannot do that. Spindle's Linux CLI links libc.
const supported = @sizeOf(usize) == 8 and (builtin.os.tag == .windows or
    (builtin.os.tag == .linux and builtin.link_libc and !(builtin.abi == .musl and builtin.link_mode == .static)));
const NativeLib = if (builtin.os.tag == .windows) WindowsLib else std.DynLib;

pub const Library = struct {
    native: NativeLib,
    api: Api,

    pub fn open() error{HipUnavailable}!Library {
        if (!supported) return error.HipUnavailable;
        const names = if (builtin.os.tag == .windows)
            &.{ "amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll" }
        else
            &.{ "libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5" };
        inline for (names) |name| {
            if (openNamed(name)) |lib| return lib else |_| {}
        }
        return error.HipUnavailable;
    }

    fn openNamed(name: [:0]const u8) error{HipUnavailable}!Library {
        if (!supported) return error.HipUnavailable;
        var native = NativeLib.open(name) catch return error.HipUnavailable;
        errdefer native.close();
        const api = try Api.bind(&native);
        return .{ .native = native, .api = api };
    }

    pub fn close(self: *Library) void {
        if (supported) self.native.close();
        self.* = undefined;
    }
};

test "HIP handle, copy kind and property storage ABI" {
    inline for (.{ Stream, Event, Module, Function }) |Handle| {
        try std.testing.expectEqual(@sizeOf(usize), @sizeOf(Handle));
        try std.testing.expectEqual(@alignOf(usize), @alignOf(Handle));
    }
    try std.testing.expectEqual(4, @sizeOf(Status));
    try std.testing.expectEqual(4, @sizeOf(MemcpyKind));
    try std.testing.expectEqual(0, @offsetOf(DeviceProperties, "name"));
    try std.testing.expectEqual(256, @offsetOf(DeviceProperties, "opaque_tail"));
    try std.testing.expectEqual(4096, @sizeOf(DeviceProperties));
    try std.testing.expectEqual(@alignOf(u64), @alignOf(DeviceProperties));
}

test "missing HIP library or required symbol returns HipUnavailable" {
    try std.testing.expectError(error.HipUnavailable, Library.openNamed("spindle-missing-hip-runtime.invalid"));
    const Empty = struct {
        fn lookup(_: @This(), comptime T: type, _: [:0]const u8) ?T {
            return null;
        }
    };
    try std.testing.expectError(error.HipUnavailable, Api.bind(Empty{}));
}
