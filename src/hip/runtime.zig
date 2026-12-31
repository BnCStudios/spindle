//! Small, allocation-free HIP host wrapper. Each Device owns a library handle.
//! Keep its address stable until all of its resources have been destroyed.
//! Operations select their owning device because HIP's current device is per
//! host thread. They leave that device selected.
const std = @import("std");
const loader = @import("loader.zig");

pub const Error = error{
    HipUnavailable,
    InvalidValue,
    OutOfMemory,
    InvalidDevice,
    DeviceMismatch,
    InvalidImage,
    InvalidHandle,
    FunctionNotFound,
    NotReady,
    LaunchFailed,
    HipFailure,
};

/// hipError_t values. Unknown statuses must also propagate as failures.
pub fn check(status: loader.Status) Error!void {
    return switch (status) {
        0 => {},
        1, 9, 17, 21 => error.InvalidValue,
        2 => error.OutOfMemory,
        3, 4, 35, 100 => error.HipUnavailable,
        101 => error.InvalidDevice,
        200, 209, 218 => error.InvalidImage,
        400 => error.InvalidHandle,
        98, 500 => error.FunctionNotFound,
        600 => error.NotReady,
        700, 701, 702, 719 => error.LaunchFailed,
        else => error.HipFailure,
    };
}

pub const MemoryInfo = struct {
    free_bytes: usize,
    total_bytes: usize,
};

pub const DeviceInfo = struct {
    ordinal: c_int,
    name_buf: [256]u8,
    memory: MemoryInfo,

    pub fn name(self: *const DeviceInfo) []const u8 {
        return std.mem.sliceTo(&self.name_buf, 0);
    }
};

fn deviceCount(api: *const loader.Api) Error!usize {
    try check(api.hipInit(0));
    var count: c_int = 0;
    try check(api.hipGetDeviceCount(&count));
    if (count <= 0) return error.HipUnavailable;
    return @intCast(count);
}

fn queryMemory(api: *const loader.Api) Error!MemoryInfo {
    var memory: MemoryInfo = undefined;
    try check(api.hipMemGetInfo(&memory.free_bytes, &memory.total_bytes));
    return memory;
}

fn queryDevice(api: *const loader.Api, ordinal: c_int) Error!DeviceInfo {
    try check(api.hipSetDevice(ordinal));
    var props: loader.DeviceProperties = .{};
    try check(api.hipGetDeviceProperties(&props, ordinal));
    return .{ .ordinal = ordinal, .name_buf = props.name, .memory = try queryMemory(api) };
}

/// Writes up to out.len devices in HIP ordinal order. Returns the number written.
pub fn probeDevices(out: []DeviceInfo) Error!usize {
    var lib = try loader.Library.open();
    defer lib.close();
    const n = @min(out.len, try deviceCount(&lib.api));
    for (out[0..n], 0..) |*info, ordinal| info.* = try queryDevice(&lib.api, @intCast(ordinal));
    return n;
}

pub const Device = struct {
    lib: loader.Library,
    info: DeviceInfo,

    pub fn init(ordinal: usize) Error!Device {
        var lib = try loader.Library.open();
        errdefer lib.close();
        if (ordinal >= try deviceCount(&lib.api)) return error.InvalidDevice;
        const info = try queryDevice(&lib.api, @intCast(ordinal));
        return .{ .lib = lib, .info = info };
    }

    pub fn deinit(self: *Device) void {
        self.lib.close();
        self.* = undefined;
    }

    fn activate(self: *const Device) Error!*const loader.Api {
        try check(self.lib.api.hipSetDevice(self.info.ordinal));
        return &self.lib.api;
    }

    /// Refreshes the free/total byte counts captured at initialization.
    pub fn memoryInfo(self: *const Device) Error!MemoryInfo {
        return queryMemory(try self.activate());
    }

    pub fn createBuffer(self: *const Device, size_bytes: usize) Error!Buffer {
        if (size_bytes == 0) return error.InvalidValue;
        const api = try self.activate();
        var ptr: ?*anyopaque = null;
        try check(api.hipMalloc(&ptr, size_bytes));
        return .{ .device = self, .ptr = ptr orelse return error.OutOfMemory, .size_bytes = size_bytes };
    }

    pub fn createHostBuffer(self: *const Device, size_bytes: usize) Error!HostBuffer {
        if (size_bytes == 0) return error.InvalidValue;
        const api = try self.activate();
        var ptr: ?*anyopaque = null;
        try check(api.hipHostMalloc(&ptr, size_bytes, 0));
        const bytes: [*]u8 = @ptrCast(ptr orelse return error.OutOfMemory);
        return .{ .device = self, .bytes = bytes[0..size_bytes] };
    }

    pub fn createStream(self: *const Device) Error!Stream {
        const api = try self.activate();
        var handle: loader.Stream = null;
        try check(api.hipStreamCreate(&handle));
        return .{ .device = self, .handle = handle orelse return error.InvalidHandle };
    }

    pub fn createEvent(self: *const Device) Error!Event {
        const api = try self.activate();
        var handle: loader.Event = null;
        try check(api.hipEventCreate(&handle));
        return .{ .device = self, .handle = handle orelse return error.InvalidHandle };
    }

    /// The caller supplies a complete, trusted code object for this GPU.
    /// hipModuleLoadData takes a pointer and derives its size from the image.
    pub fn loadModule(self: *const Device, image: []const u8) Error!Module {
        if (image.len == 0) return error.InvalidImage;
        const api = try self.activate();
        var handle: loader.Module = null;
        try check(api.hipModuleLoadData(&handle, image.ptr));
        return .{ .device = self, .handle = handle orelse return error.InvalidHandle };
    }
};

pub const Buffer = struct {
    device: *const Device,
    ptr: *anyopaque,
    size_bytes: usize,

    pub fn deinit(self: *Buffer) void {
        const api = self.device.activate() catch return;
        _ = api.hipFree(self.ptr);
        self.* = undefined;
    }

    /// HIP kernelParams takes the address of the device pointer value.
    pub fn kernelArg(self: *const Buffer) *const anyopaque {
        return @ptrCast(&self.ptr);
    }

    fn region(self: *const Buffer, device: *const Device, offset: usize, len: usize) Error!*anyopaque {
        if (self.device != device) return error.DeviceMismatch;
        if (offset > self.size_bytes or len > self.size_bytes - offset) return error.InvalidValue;
        const base: [*]u8 = @ptrCast(self.ptr);
        return @ptrCast(base + offset);
    }
};

/// Page-locked staging memory. Keep the allocation alive and the transferred
/// region untouched until the stream or a subsequent event has synchronized.
pub const HostBuffer = struct {
    device: *const Device,
    bytes: []u8,

    pub fn deinit(self: *HostBuffer) void {
        const api = self.device.activate() catch return;
        _ = api.hipHostFree(self.bytes.ptr);
        self.* = undefined;
    }
};

/// Copies and launches enqueue work. Prefer HostBuffer.bytes for asynchronous
/// host transfers. HIP may block when given a pageable host slice.
pub const Stream = struct {
    device: *const Device,
    handle: loader.Stream,

    pub fn deinit(self: *Stream) void {
        const api = self.device.activate() catch return;
        _ = api.hipStreamDestroy(self.handle);
        self.* = undefined;
    }

    pub fn synchronize(self: *const Stream) Error!void {
        const api = try self.device.activate();
        try check(api.hipStreamSynchronize(self.handle));
    }

    pub fn upload(self: *const Stream, dst: *const Buffer, offset: usize, src: []const u8) Error!void {
        const ptr = try dst.region(self.device, offset, src.len);
        if (src.len == 0) return;
        const api = try self.device.activate();
        try check(api.hipMemcpyAsync(ptr, src.ptr, src.len, .host_to_device, self.handle));
    }

    pub fn download(self: *const Stream, src: *const Buffer, offset: usize, dst: []u8) Error!void {
        const ptr = try src.region(self.device, offset, dst.len);
        if (dst.len == 0) return;
        const api = try self.device.activate();
        try check(api.hipMemcpyAsync(dst.ptr, ptr, dst.len, .device_to_host, self.handle));
    }

    pub fn copy(self: *const Stream, dst: *const Buffer, dst_off: usize, src: *const Buffer, src_off: usize, len: usize) Error!void {
        const to = try dst.region(self.device, dst_off, len);
        const from = try src.region(self.device, src_off, len);
        if (len == 0) return;
        const api = try self.device.activate();
        try check(api.hipMemcpyAsync(to, from, len, .device_to_device, self.handle));
    }
};

pub const Event = struct {
    device: *const Device,
    handle: loader.Event,

    pub fn deinit(self: *Event) void {
        const api = self.device.activate() catch return;
        _ = api.hipEventDestroy(self.handle);
        self.* = undefined;
    }

    pub fn record(self: *const Event, stream: *const Stream) Error!void {
        if (self.device != stream.device) return error.DeviceMismatch;
        const api = try self.device.activate();
        try check(api.hipEventRecord(self.handle, stream.handle));
    }

    pub fn synchronize(self: *const Event) Error!void {
        const api = try self.device.activate();
        try check(api.hipEventSynchronize(self.handle));
    }

    pub fn elapsedMs(self: *const Event, end: *const Event) Error!f32 {
        if (self.device != end.device) return error.DeviceMismatch;
        const api = try self.device.activate();
        var ms: f32 = undefined;
        try check(api.hipEventElapsedTime(&ms, self.handle, end.handle));
        return ms;
    }
};

pub const Module = struct {
    device: *const Device,
    handle: loader.Module,

    pub fn deinit(self: *Module) void {
        const api = self.device.activate() catch return;
        _ = api.hipModuleUnload(self.handle);
        self.* = undefined;
    }

    /// The module owns its functions. Wait for launches before unloading it.
    pub fn getFunction(self: *const Module, name: [:0]const u8) Error!Function {
        const api = try self.device.activate();
        var handle: loader.Function = null;
        try check(api.hipModuleGetFunction(&handle, self.handle, name.ptr));
        return .{ .device = self.device, .handle = handle orelse return error.InvalidHandle };
    }
};

pub const Function = struct {
    device: *const Device,
    handle: loader.Function,

    /// Grid counts blocks. Each argument points to host storage holding the
    /// argument value, e.g. &.{ buffer.kernelArg(), &count }. The argument
    /// types and count must match the kernel signature.
    pub fn launch(
        self: *const Function,
        stream: *const Stream,
        grid: [3]u32,
        block: [3]u32,
        shared_bytes: u32,
        args: []const *const anyopaque,
    ) Error!void {
        if (self.device != stream.device) return error.DeviceMismatch;
        for (grid, block) |g, b| {
            if (g == 0 or b == 0 or @as(u64, g) * b > std.math.maxInt(u32)) return error.InvalidValue;
        }
        const api = try self.device.activate();
        try check(api.hipModuleLaunchKernel(
            self.handle,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            shared_bytes,
            stream.handle,
            if (args.len == 0) null else args.ptr,
            null,
        ));
    }
};

test "HIP statuses distinguish unavailable, allocation, argument and dispatch failures" {
    try check(0);
    for ([_]c_int{ 3, 4, 35, 100 }) |status| try std.testing.expectError(error.HipUnavailable, check(status));
    try std.testing.expectError(error.InvalidValue, check(1));
    try std.testing.expectError(error.OutOfMemory, check(2));
    try std.testing.expectError(error.InvalidDevice, check(101));
    try std.testing.expectError(error.InvalidImage, check(209));
    try std.testing.expectError(error.InvalidHandle, check(400));
    try std.testing.expectError(error.FunctionNotFound, check(500));
    try std.testing.expectError(error.NotReady, check(600));
    try std.testing.expectError(error.LaunchFailed, check(719));
    try std.testing.expectError(error.HipFailure, check(-1));
}

test "a loaded HIP runtime with no driver or zero devices is unavailable" {
    const Stub = struct {
        fn noDriver(_: c_uint) callconv(.c) c_int {
            return 35;
        }
        fn init(flags: c_uint) callconv(.c) c_int {
            return if (flags == 0) 0 else 1;
        }
        fn noDevices(out: *c_int) callconv(.c) c_int {
            out.* = 0;
            return 0;
        }
    };
    var api: loader.Api = undefined;
    api.hipInit = Stub.noDriver;
    try std.testing.expectError(error.HipUnavailable, deviceCount(&api));
    api.hipInit = Stub.init;
    api.hipGetDeviceCount = Stub.noDevices;
    try std.testing.expectError(error.HipUnavailable, deviceCount(&api));
}

test "reject out-of-bounds transfers, mismatched devices and invalid grids before dispatch" {
    var a: Device = undefined;
    var b: Device = undefined;
    var bytes: [4]u8 = undefined;
    const buffer = Buffer{ .device = &a, .ptr = &bytes, .size_bytes = bytes.len };
    const stream = Stream{ .device = &a, .handle = null };
    const other = Stream{ .device = &b, .handle = null };
    const event = Event{ .device = &a, .handle = null };
    const kernel = Function{ .device = &a, .handle = null };
    const one = [3]u32{ 1, 1, 1 };
    try std.testing.expectError(error.InvalidValue, a.createBuffer(0));
    try std.testing.expectError(error.InvalidValue, a.createHostBuffer(0));
    try std.testing.expectError(error.InvalidImage, a.loadModule(""));
    try stream.upload(&buffer, bytes.len, "");
    try std.testing.expectError(error.InvalidValue, stream.upload(&buffer, std.math.maxInt(usize), "a"));
    try std.testing.expectError(error.InvalidValue, stream.download(&buffer, 1, &bytes));
    try std.testing.expectError(error.InvalidValue, stream.copy(&buffer, 1, &buffer, 0, std.math.maxInt(usize)));
    try std.testing.expectError(error.DeviceMismatch, other.upload(&buffer, 0, "a"));
    try std.testing.expectError(error.DeviceMismatch, event.record(&other));
    try std.testing.expectError(error.DeviceMismatch, kernel.launch(&other, one, one, 0, &.{}));
    try std.testing.expectError(error.InvalidValue, kernel.launch(&stream, one, .{ 1, 0, 1 }, 0, &.{}));
    try std.testing.expectError(error.InvalidValue, kernel.launch(&stream, .{ 1, 1, 1 << 31 }, .{ 1, 1, 2 }, 0, &.{}));
}

test "kernel parameters pass the address of each argument value" {
    const Stub = struct {
        fn select(ordinal: c_int) callconv(.c) c_int {
            return if (ordinal == 1) 0 else 101;
        }

        fn launch(
            _: loader.Function,
            gx: c_uint,
            gy: c_uint,
            gz: c_uint,
            bx: c_uint,
            by: c_uint,
            bz: c_uint,
            shared: c_uint,
            _: loader.Stream,
            args: ?[*]const *const anyopaque,
            extra: ?[*]const *const anyopaque,
        ) callconv(.c) c_int {
            if (gx != 2 or gy != 3 or gz != 4 or bx != 5 or by != 6 or bz != 7 or shared != 8 or extra != null) return 1;
            const params = args orelse return 1;
            const ptr: *const *anyopaque = @ptrCast(@alignCast(params[0]));
            const out: *u32 = @ptrCast(@alignCast(ptr.*));
            const count: *const u32 = @ptrCast(@alignCast(params[1]));
            out.* = count.*;
            return 0;
        }
    };
    var device: Device = undefined;
    device.info.ordinal = 1;
    device.lib.api.hipSetDevice = Stub.select;
    device.lib.api.hipModuleLaunchKernel = Stub.launch;
    const stream = Stream{ .device = &device, .handle = null };
    const kernel = Function{ .device = &device, .handle = null };
    var result: u32 = 0;
    const count: u32 = 11;
    const buffer = Buffer{ .device = &device, .ptr = &result, .size_bytes = @sizeOf(u32) };
    try kernel.launch(&stream, .{ 2, 3, 4 }, .{ 5, 6, 7 }, 8, &.{ buffer.kernelArg(), &count });
    try std.testing.expectEqual(count, result);
}

test "HIP discovery reports unavailable or copies through pinned memory" {
    var info: [1]DeviceInfo = undefined;
    const count = probeDevices(&info) catch |err| {
        if (err != error.HipUnavailable) return err;
        try std.testing.expectError(error.HipUnavailable, Device.init(0));
        return;
    };
    try std.testing.expectEqual(1, count);
    try std.testing.expectEqual(0, info[0].ordinal);
    try std.testing.expect(info[0].name().len > 0);
    var device = try Device.init(0);
    defer device.deinit();
    try std.testing.expect((try device.memoryInfo()).total_bytes > 0);
    var stream = try device.createStream();
    defer stream.deinit();
    var host = try device.createHostBuffer(8);
    defer host.deinit();
    var a = try device.createBuffer(8);
    defer a.deinit();
    var b = try device.createBuffer(8);
    defer b.deinit();
    var start = try device.createEvent();
    defer start.deinit();
    var stop = try device.createEvent();
    defer stop.deinit();
    @memcpy(host.bytes[0..4], "test");
    try start.record(&stream);
    try stream.upload(&a, 2, host.bytes[0..4]);
    try stream.copy(&b, 1, &a, 2, 4);
    try stream.download(&b, 1, host.bytes[4..8]);
    try stop.record(&stream);
    try stop.synchronize();
    try stream.synchronize();
    try std.testing.expectEqualSlices(u8, "test", host.bytes[4..8]);
    try std.testing.expect(try start.elapsedMs(&stop) >= 0);
}
