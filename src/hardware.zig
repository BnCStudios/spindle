//! What `fit` and `tune` need to know about a computer: its Vulkan adapters and host memory, or a profile of another one.
const std = @import("std");
const builtin = @import("builtin");
const loader = @import("vk/loader.zig");
const tp = @import("vk/tp.zig");
const Allocator = std.mem.Allocator;

pub const GIB: u64 = 1 << 30;
pub const MIB: u64 = 1 << 20;

pub const Gpu = struct {
    /// Index for `--device` and `--gpus`.
    index: usize,
    name: []const u8,
    discrete: bool = true,
    /// Size of the largest device-local heap, and what a process can use of it.
    total: u64,
    free: u64,
    subgroup: u32 = 0,
    cooperative_matrix: bool = false,
    /// The engines can use the cooperative matrices.
    matrices: bool = false,
    uuid: [16]u8 = @splat(0),
};

/// Null where the system does not tell.
pub const Ram = struct { total: ?u64 = null, available: ?u64 = null };

pub const Host = struct {
    gpus: []Gpu = &.{},
    ram: Ram = .{},
    /// See `tp.commitAvailable`.
    commit: ?u64 = null,
    /// The adapters are those of this computer.
    live: bool = true,
};

/// Adapters and memory of this computer. Without a Vulkan driver there are no adapters.
pub fn probe(arena: Allocator, io: std.Io) !Host {
    var found: [loader.MAX_DEVICES]loader.DeviceInfo = undefined;
    const n = loader.probeDevices(&found) catch 0;
    const gpus = try arena.alloc(Gpu, n);
    for (gpus, found[0..n], 0..) |*g, *d, i| g.* = .{
        .index = i,
        .name = try arena.dupe(u8, d.name()),
        .discrete = d.isDiscrete(),
        .total = d.heap_bytes,
        .free = d.free_bytes,
        .subgroup = d.subgroup_size,
        .cooperative_matrix = d.has_coopmat,
        .matrices = d.has_matrices,
        .uuid = d.uuid,
    };
    return .{ .gpus = gpus, .ram = hostMemory(io), .commit = tp.commitAvailable() };
}

fn hostMemory(io: std.Io) Ram {
    switch (builtin.os.tag) {
        .windows => {
            const Status = extern struct { len: u32 = 64, load: u32 = 0, total: u64 = 0, free: u64 = 0, rest: [5]u64 = @splat(0) };
            const win = struct {
                extern "kernel32" fn GlobalMemoryStatusEx(*Status) callconv(.winapi) i32;
            };
            var s = Status{};
            if (win.GlobalMemoryStatusEx(&s) == 0) return .{};
            return .{ .total = s.total, .available = s.free };
        },
        .linux => {
            var buf: [8192]u8 = undefined;
            const text = std.Io.Dir.cwd().readFile(io, "/proc/meminfo", &buf) catch return .{};
            return parseMeminfo(text);
        },
        else => return .{},
    }
}

fn parseMeminfo(text: []const u8) Ram {
    var ram = Ram{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const to = if (std.mem.startsWith(u8, line, "MemTotal:")) &ram.total else if (std.mem.startsWith(u8, line, "MemAvailable:")) &ram.available else continue;
        var words = std.mem.tokenizeAny(u8, line, " \t");
        _ = words.next();
        const kib = std.fmt.parseInt(u64, words.next() orelse continue, 10) catch continue;
        to.* = std.math.mul(u64, kib, 1024) catch null;
    }
    return ram;
}

/// `[<count>x]<GPU memory>gb[/<RAM>gb]`, for example `8gb` or `2x16gb/64gb`. The RAM is null if it is not given.
pub fn parseProfile(arena: Allocator, text: []const u8) !Host {
    var rest = text;
    var ram: ?u64 = null;
    if (std.mem.indexOfScalar(u8, rest, '/')) |i| {
        ram = try parseGb(rest[i + 1 ..]);
        rest = rest[0..i];
    }
    var n: usize = 1;
    if (std.mem.indexOfAny(u8, rest, "xX")) |i| {
        n = std.fmt.parseInt(usize, rest[0..i], 10) catch return error.InvalidProfile;
        rest = rest[i + 1 ..];
    }
    if (n == 0 or n > loader.MAX_DEVICES) return error.InvalidProfile;
    const bytes = try parseGb(rest);
    return .{ .gpus = try planned(arena, n, bytes), .ram = .{ .total = ram, .available = ram }, .live = false };
}

fn parseGb(text: []const u8) !u64 {
    if (text.len < 3 or !std.ascii.eqlIgnoreCase(text[text.len - 2 ..], "gb")) return error.InvalidProfile;
    const n = std.fmt.parseInt(u32, text[0 .. text.len - 2], 10) catch return error.InvalidProfile;
    if (n == 0) return error.InvalidProfile;
    return n * GIB;
}

/// GPUs that are not here.
pub fn planned(arena: Allocator, n: usize, bytes: u64) ![]Gpu {
    const gpus = try arena.alloc(Gpu, n);
    for (gpus, 0..) |*g, i| g.* = .{ .index = i, .name = "planned GPU", .total = bytes, .free = bytes, .matrices = true, .cooperative_matrix = true, .subgroup = 64 };
    return gpus;
}

/// Keeps only the adapters that `list` names, one index or two separated by a comma.
pub fn select(host: *Host, arena: Allocator, list: []const u8) !void {
    var out: std.ArrayList(Gpu) = .empty;
    var it = std.mem.splitScalar(u8, list, ',');
    while (it.next()) |x| {
        const index = std.fmt.parseInt(usize, x, 10) catch return error.InvalidArguments;
        for (out.items) |g| if (g.index == index) return error.NeedsTwoAdapters;
        const g = for (host.gpus) |g| {
            if (g.index == index) break g;
        } else return error.NoGpu;
        try out.append(arena, g);
    }
    if (out.items.len > 2) return error.InvalidArguments;
    host.gpus = out.items;
}

/// Discrete adapters first, then the one with most usable memory.
fn better(_: void, a: Gpu, b: Gpu) bool {
    if (a.discrete != b.discrete) return a.discrete;
    return if (a.free != b.free) a.free > b.free else a.index < b.index;
}

/// The best adapter, and the best other one if both are discrete.
pub fn best(host: *const Host) struct { first: ?Gpu = null, second: ?Gpu = null } {
    var first: ?Gpu = null;
    for (host.gpus) |g| if (first == null or better({}, g, first.?)) {
        first = g;
    };
    const a = first orelse return .{};
    var second: ?Gpu = null;
    for (host.gpus) |g| {
        // Some systems list an adapter once per driver.
        if (g.index == a.index or !g.discrete or !a.discrete or (host.live and std.mem.eql(u8, &g.uuid, &a.uuid))) continue;
        if (second == null or better({}, g, second.?)) second = g;
    }
    return .{ .first = a, .second = second };
}

test "memory of a Linux host" {
    const t = std.testing;
    const ram = parseMeminfo("MemTotal:       32768 kB\nMemFree:  1 kB\nMemAvailable:   16384 kB\n");
    try t.expectEqual(32 * MIB, ram.total.?);
    try t.expectEqual(16 * MIB, ram.available.?);
    try t.expectEqual(Ram{}, parseMeminfo("nothing"));
}

test "profiles" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const two = try parseProfile(a, "2x16GB/64gb");
    try t.expectEqual(2, two.gpus.len);
    try t.expectEqual(16 * GIB, two.gpus[1].free);
    try t.expectEqual(64 * GIB, two.ram.available.?);
    const one = try parseProfile(a, "11gb");
    try t.expectEqual(1, one.gpus.len);
    try t.expectEqual(null, one.ram.total);
    for ([_][]const u8{ "", "gb", "0gb", "0x8gb", "x8gb", "99x8gb", "8", "8gb/", "big" }) |bad| try t.expectError(error.InvalidProfile, parseProfile(a, bad));
}

test "the discrete adapter with most free memory comes first, and one adapter is not used twice" {
    const t = std.testing;
    var gpus = [_]Gpu{
        .{ .index = 0, .name = "a", .discrete = false, .total = 64, .free = 64, .uuid = @splat(1) },
        .{ .index = 1, .name = "b", .total = 16, .free = 14, .uuid = @splat(2) },
        .{ .index = 2, .name = "c", .total = 16, .free = 15, .uuid = @splat(3) },
        .{ .index = 3, .name = "c", .total = 16, .free = 15, .uuid = @splat(3) },
    };
    var host = Host{ .gpus = &gpus };
    try t.expectEqual(2, best(&host).first.?.index);
    try t.expectEqual(1, best(&host).second.?.index);
    host.gpus = gpus[2..];
    try t.expectEqual(null, best(&host).second);
    host.gpus = gpus[0..2];
    try t.expectEqual(null, best(&host).second);
}
