//! Zero-SDK loader for the CUDA Driver API.
//!
//! Opens `nvcuda.dll` (Windows) or `libcuda.so.1` (Linux), which the display driver installs, and binds the entry points
//! that `runtime.zig` uses. Nothing here needs CUDA headers, `nvcc` or a link-time dependency.
const std = @import("std");
const builtin = @import("builtin");

/// `CUresult`. Zero is success.
pub const Result = i32;
pub const SUCCESS: Result = 0;

/// `CUdevice` is an ordinal, `CUdeviceptr` an integer. The other handles are pointers to driver objects.
pub const Device = i32;
pub const DevicePtr = u64;
pub const ContextHandle = ?*opaque {};
pub const ModuleHandle = ?*opaque {};
pub const FunctionHandle = ?*opaque {};
pub const StreamHandle = ?*opaque {};
pub const EventHandle = ?*opaque {};

/// Values of `CUdevice_attribute`.
pub const Attribute = enum(i32) {
    max_threads_per_block = 1,
    multiprocessor_count = 16,
    unified_addressing = 41,
    compute_capability_major = 75,
    compute_capability_minor = 76,
};

/// Values of `CUjit_option`.
pub const JitOption = enum(i32) {
    error_log_buffer = 5,
    error_log_buffer_size_bytes = 6,
};

pub const HOST_ALLOC_PORTABLE: u32 = 0x1;
pub const HOST_ALLOC_WRITE_COMBINED: u32 = 0x4;

pub const LoadError = error{
    /// The driver library is not installed.
    CudaUnavailable,
    /// The library is there but too old for one of `Symbols`.
    SymbolMissing,
};

/// Entry points, named exactly as the driver exports them. The headers declare them `__stdcall` on Windows, which is the
/// C calling convention on every 64-bit target.
pub const Symbols = struct {
    cuInit: *const fn (flags: u32) callconv(.c) Result,
    cuDriverGetVersion: *const fn (*i32) callconv(.c) Result,
    cuDeviceGetCount: *const fn (*i32) callconv(.c) Result,
    cuDeviceGet: *const fn (*Device, ordinal: i32) callconv(.c) Result,
    cuDeviceGetName: *const fn (name: [*]u8, len: i32, Device) callconv(.c) Result,
    cuDeviceTotalMem_v2: *const fn (*usize, Device) callconv(.c) Result,
    cuDeviceGetAttribute: *const fn (*i32, Attribute, Device) callconv(.c) Result,

    cuCtxCreate_v2: *const fn (*ContextHandle, flags: u32, Device) callconv(.c) Result,
    cuCtxDestroy_v2: *const fn (ContextHandle) callconv(.c) Result,
    cuCtxSetCurrent: *const fn (ContextHandle) callconv(.c) Result,
    cuCtxSynchronize: *const fn () callconv(.c) Result,

    cuMemAlloc_v2: *const fn (*DevicePtr, bytes: usize) callconv(.c) Result,
    cuMemFree_v2: *const fn (DevicePtr) callconv(.c) Result,
    cuMemHostAlloc: *const fn (*?*anyopaque, bytes: usize, flags: u32) callconv(.c) Result,
    cuMemFreeHost: *const fn (*anyopaque) callconv(.c) Result,
    cuMemcpyHtoD_v2: *const fn (DevicePtr, *const anyopaque, bytes: usize) callconv(.c) Result,
    cuMemcpyDtoH_v2: *const fn (*anyopaque, DevicePtr, bytes: usize) callconv(.c) Result,
    cuMemcpyHtoDAsync_v2: *const fn (DevicePtr, *const anyopaque, bytes: usize, StreamHandle) callconv(.c) Result,
    cuMemcpyDtoHAsync_v2: *const fn (*anyopaque, DevicePtr, bytes: usize, StreamHandle) callconv(.c) Result,

    cuModuleLoadData: *const fn (*ModuleHandle, image: *const anyopaque) callconv(.c) Result,
    cuModuleLoadDataEx: *const fn (*ModuleHandle, image: *const anyopaque, count: u32, [*]const JitOption, values: [*]?*anyopaque) callconv(.c) Result,
    cuModuleGetFunction: *const fn (*FunctionHandle, ModuleHandle, name: [*:0]const u8) callconv(.c) Result,
    cuModuleUnload: *const fn (ModuleHandle) callconv(.c) Result,
    /// Grid sizes count blocks, not threads. `params` points to one value per kernel parameter.
    cuLaunchKernel: *const fn (FunctionHandle, grid_x: u32, grid_y: u32, grid_z: u32, block_x: u32, block_y: u32, block_z: u32, shared_bytes: u32, StreamHandle, params: ?[*]const *const anyopaque, extra: ?[*]?*anyopaque) callconv(.c) Result,

    cuStreamCreate: *const fn (*StreamHandle, flags: u32) callconv(.c) Result,
    cuStreamDestroy_v2: *const fn (StreamHandle) callconv(.c) Result,
    cuStreamSynchronize: *const fn (StreamHandle) callconv(.c) Result,
    cuEventCreate: *const fn (*EventHandle, flags: u32) callconv(.c) Result,
    cuEventDestroy_v2: *const fn (EventHandle) callconv(.c) Result,
    cuEventRecord: *const fn (EventHandle, StreamHandle) callconv(.c) Result,
    cuEventSynchronize: *const fn (EventHandle) callconv(.c) Result,
    cuEventElapsedTime: *const fn (milliseconds: *f32, start: EventHandle, end: EventHandle) callconv(.c) Result,
};

const WinLib = struct {
    extern "kernel32" fn LoadLibraryA(name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(module: *anyopaque, proc_name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn FreeLibrary(module: *anyopaque) callconv(.winapi) i32;
};

const NativeLib = struct {
    win: if (builtin.os.tag == .windows) *anyopaque else void,
    dyn: if (builtin.os.tag == .windows) void else std.DynLib,

    fn open(name: [:0]const u8) LoadError!NativeLib {
        if (builtin.os.tag == .windows) {
            const h = WinLib.LoadLibraryA(name.ptr) orelse return error.CudaUnavailable;
            return .{ .win = h, .dyn = {} };
        }
        // Without libc, std.DynLib maps the file but does not initialize it or its dependencies. The driver needs both.
        if (builtin.os.tag == .linux and !builtin.link_libc) return error.CudaUnavailable;
        const d = std.DynLib.open(name) catch return error.CudaUnavailable;
        return .{ .win = {}, .dyn = d };
    }

    fn close(self: *NativeLib) void {
        if (builtin.os.tag == .windows) _ = WinLib.FreeLibrary(self.win) else self.dyn.close();
    }

    fn lookup(self: *NativeLib, comptime T: type, comptime proc: [:0]const u8) ?T {
        if (builtin.os.tag == .windows) {
            const raw = WinLib.GetProcAddress(self.win, proc.ptr) orelse return null;
            return @ptrCast(@alignCast(raw));
        }
        return self.dyn.lookup(T, proc);
    }
};

pub const Api = struct {
    lib: NativeLib,
    fns: Symbols,

    /// Binds every entry point. `cuInit` has not been called yet.
    pub fn load() LoadError!Api {
        var lib = try NativeLib.open(if (builtin.os.tag == .windows) "nvcuda.dll" else "libcuda.so.1");
        errdefer lib.close();
        var fns: Symbols = undefined;
        inline for (@typeInfo(Symbols).@"struct".field_names) |name| {
            @field(fns, name) = lib.lookup(@FieldType(Symbols, name), name) orelse return error.SymbolMissing;
        }
        return .{ .lib = lib, .fns = fns };
    }

    pub fn close(self: *Api) void {
        self.lib.close();
        self.* = undefined;
    }
};

test "a missing driver library is CudaUnavailable" {
    try std.testing.expectError(error.CudaUnavailable, NativeLib.open("spindle-no-such-library"));
}

test "the installed driver, if any, exports every symbol" {
    var api = Api.load() catch |err| {
        try std.testing.expectEqual(error.CudaUnavailable, err);
        return error.SkipZigTest;
    };
    api.close();
}

test "64-bit CUDA handle ABI" {
    if (@sizeOf(usize) != 8) return error.SkipZigTest;
    try std.testing.expectEqual(4, @sizeOf(Device));
    inline for (.{ DevicePtr, ContextHandle, ModuleHandle, FunctionHandle, StreamHandle, EventHandle }) |T| {
        try std.testing.expectEqual(8, @sizeOf(T));
    }
}
