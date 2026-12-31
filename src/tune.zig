//! `spindle tune` measures the link between host and GPU and recommends options to start with. No model is needed.
const std = @import("std");
const hardware = @import("hardware.zig");
const tp = @import("vk/tp.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const MIB = hardware.MIB;
const GIB = hardware.GIB;

const COPY_BYTES = 64 << 20;
const COPIES = 4;
const REPS = 5;
const SUBMITS = 200;
/// Device memory left to the driver, as in the engines.
pub const RESERVE = @import("models/deltanet_moe.zig").Model.DEVICE_RESERVE;

/// Gigabytes are 10^9 bytes.
pub const Probe = struct {
    host_to_device_gbs: f64,
    device_to_host_gbs: f64,
    /// Reads and writes of a copy within device memory, each counted.
    device_memory_gbs: f64,
    /// Shortest time to submit an empty command buffer and wait for it.
    submit_us: f64,
};

/// Takes well below a second. Uses 128 MiB of device memory and 64 MiB of host memory.
pub fn measure(gpa: Allocator, io: Io, index: usize) !Probe {
    var gpu = try tp.Gpu.init(gpa, index);
    defer gpu.deinit();
    var host = try tp.HostMem.alloc(COPY_BYTES);
    defer host.free();
    const pinned = try gpu.import(host);
    defer gpu.release(pinned);
    const a = try gpu.alloc(COPY_BYTES);
    const b = try gpu.alloc(COPY_BYTES);
    var cmd = try tp.Cmd.init(&gpu, .{ .max_sets = 1 });
    defer cmd.deinit();

    try cmd.begin();
    try cmd.end();
    var submit: f64 = std.math.inf(f64);
    for (0..SUBMITS) |_| submit = @min(submit, try timed(io, &cmd));

    return .{
        .host_to_device_gbs = try bandwidth(io, &cmd, pinned, a, COPIES),
        .device_to_host_gbs = try bandwidth(io, &cmd, a, pinned, COPIES),
        .device_memory_gbs = 2 * try bandwidth(io, &cmd, a, b, 8 * COPIES),
        .submit_us = submit / 1000,
    };
}

/// Nanoseconds from the submission to the end of its work.
fn timed(io: Io, cmd: *tp.Cmd) !f64 {
    const t0 = Io.Timestamp.now(io, .awake);
    try cmd.run();
    return @floatFromInt(@max(1, t0.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds));
}

/// Of the fastest repetition: others can only slow it down.
fn bandwidth(io: Io, cmd: *tp.Cmd, from: tp.Span, to: tp.Span, copies: usize) !f64 {
    try cmd.begin();
    for (0..copies) |_| {
        cmd.copy(from, to);
        cmd.barrier();
    }
    try cmd.end();
    var least: f64 = std.math.inf(f64);
    for (0..REPS) |_| least = @min(least, try timed(io, cmd));
    return @as(f64, @floatFromInt(COPY_BYTES * copies)) / least;
}

/// Microseconds per exchange between two GPUs.
pub const Exchange = struct {
    submit_us: f64,
    /// Null if it failed or gave wrong results.
    event_us: ?f64,
};

pub fn measureExchange(gpa: Allocator, io: Io, ids: [2]usize) !Exchange {
    var gpus: [2]tp.Gpu = undefined;
    gpus[0] = try tp.Gpu.init(gpa, ids[0]);
    defer gpus[0].deinit();
    gpus[1] = try tp.Gpu.init(gpa, ids[1]);
    defer gpus[1].deinit();
    const slow = try tp.benchAllReduce(gpa, io, &gpus, 2048, 80, 20, .submit);
    if (slow.max_err > 1e-4) return error.Mismatch;
    const fast = tp.benchAllReduce(gpa, io, &gpus, 2048, 80, 20, .event) catch return .{ .submit_us = slow.us, .event_us = null };
    return .{ .submit_us = slow.us, .event_us = if (fast.max_err > 1e-4) null else fast.us };
}

pub const Flags = struct {
    /// Adapter indices, one or two.
    gpus: []const usize,
    /// Only for one GPU.
    vram_mb: ?u64,
    matrices: u1,
    sync: tp.Sync,
    lookup: u32,
    context: u32,

    pub fn write(f: Flags, w: *Io.Writer) !void {
        if (f.gpus.len == 1) try w.print("--device {d}", .{f.gpus[0]}) else try w.print("--gpus {d},{d}", .{ f.gpus[0], f.gpus[1] });
        if (f.vram_mb) |n| try w.print(" --vram-mb {d}", .{n});
        try w.print(" --matrices {d} --sync {t} --lookup {d} --context {d}", .{ f.matrices, f.sync, f.lookup, f.context });
    }
};

/// Two adapters are only recommended together if the smaller one has at least three quarters of the other's memory,
/// because both get the same amount of work.
pub fn pair(host: *const hardware.Host) bool {
    const b = hardware.best(host);
    const second = b.second orelse return false;
    return @min(b.first.?.free, second.free) * 4 >= @max(b.first.?.free, second.free) * 3;
}

/// Events are only recommended if they have worked and are much faster, since Vulkan does not guarantee them.
pub fn recommend(arena: Allocator, gpus: []const hardware.Gpu, exchange: ?Exchange) !Flags {
    const ids = try arena.alloc(usize, gpus.len);
    var room: u64 = 0;
    var matrices = true;
    for (gpus, ids) |g, *id| {
        id.* = g.index;
        room += g.free -| RESERVE;
        matrices = matrices and g.matrices;
    }
    const events = if (exchange) |x| (if (x.event_us) |us| us * 1.25 < x.submit_us else false) else false;
    return .{
        .gpus = ids,
        .vram_mb = if (gpus.len == 1) room / MIB else null,
        .matrices = @intFromBool(matrices),
        .sync = if (events) .event else .submit,
        // Each guess beyond 7 needs memory for another recurrent state.
        .lookup = if (room >= 20 * GIB) 31 else 7,
        .context = if (room >= 20 * GIB) 32768 else if (room >= 9 * GIB) 16384 else 8192,
    };
}

const Device = struct { gpu: hardware.Gpu, probe: ?Probe, failure: ?[]const u8 };

pub fn main(gpa: Allocator, io: Io, out: *Io.Writer, args: []const []const u8) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var json = false;
    var list: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--json")) {
            json = true;
        } else if ((std.mem.eql(u8, a, "--device") or std.mem.eql(u8, a, "--gpus")) and i + 1 < args.len) {
            i += 1;
            list = args[i];
        } else {
            try out.writeAll("usage: spindle tune [--device N | --gpus A,B] [--json]\n");
            return error.InvalidArguments;
        }
    }
    var host = try hardware.probe(arena, io);
    if (host.gpus.len == 0) {
        try out.writeAll("no Vulkan adapter found\n");
        return error.NoGpu;
    }
    if (list) |x| try hardware.select(&host, arena, x) else {
        const b = hardware.best(&host);
        const both = pair(&host);
        const chosen = try arena.alloc(hardware.Gpu, if (both) 2 else 1);
        chosen[0] = b.first.?;
        if (both) chosen[1] = b.second.?;
        std.mem.sort(hardware.Gpu, chosen, {}, struct {
            fn f(_: void, x: hardware.Gpu, y: hardware.Gpu) bool {
                return x.index < y.index;
            }
        }.f);
        host.gpus = chosen;
    }

    const devices = try arena.alloc(Device, host.gpus.len);
    for (devices, host.gpus) |*d, g| d.* = if (measure(gpa, io, g.index)) |p|
        .{ .gpu = g, .probe = p, .failure = null }
    else |e|
        .{ .gpu = g, .probe = null, .failure = @errorName(e) };
    for (devices) |d| if (d.failure) |e| {
        try out.print("adapter {d} ({s}) cannot be used: {s}\n", .{ d.gpu.index, d.gpu.name, e });
        return error.ProbeFailed;
    };
    const exchange: ?Exchange = if (devices.len == 2) try measureExchange(gpa, io, .{ devices[0].gpu.index, devices[1].gpu.index }) else null;
    const flags = try recommend(arena, host.gpus, exchange);
    if (json) try writeJson(arena, out, devices, host.ram, exchange, flags) else try writeText(out, devices, host.ram, exchange, flags);
}

fn writeText(out: *Io.Writer, devices: []const Device, ram: hardware.Ram, exchange: ?Exchange, flags: Flags) !void {
    for (devices) |d| {
        const p = d.probe.?;
        try out.print("[{d}] {s} ({s})\n", .{ d.gpu.index, d.gpu.name, if (d.gpu.discrete) "discrete" else "integrated or other" });
        try out.print("  memory           {d} MiB, {d} MiB usable\n", .{ d.gpu.total / MIB, d.gpu.free / MIB });
        try out.print("  host to device   {d:.1} GB/s\n  device to host   {d:.1} GB/s\n", .{ p.host_to_device_gbs, p.device_to_host_gbs });
        try out.print("  device memory    {d:.0} GB/s (copy, reads and writes)\n", .{p.device_memory_gbs});
        try out.print("  submit and wait  {d:.0} us\n", .{p.submit_us});
        try out.print("  matrices         {s} (subgroup {d})\n", .{ if (d.gpu.matrices) "usable" else if (d.gpu.cooperative_matrix) "present, but not of the needed kind" else "none", d.gpu.subgroup });
    }
    if (ram.total) |n| try out.print("RAM: {d} MiB, {d} MiB available\n", .{ n / MIB, (ram.available orelse 0) / MIB });
    if (exchange) |x| {
        try out.print("exchange between the GPUs: {d:.0} us with --sync submit", .{x.submit_us});
        if (x.event_us) |us| try out.print(", {d:.0} us with --sync event\n", .{us}) else try out.writeAll(", --sync event does not work\n");
    }
    try out.writeAll("\nrecommended: ");
    try flags.write(out);
    try out.writeAll("\n");
    if (flags.sync == .event) try out.writeAll("note: Vulkan does not allow what --sync event does. Run tp-test again after each driver update.\n");
}

fn writeJson(arena: Allocator, out: *Io.Writer, devices: []const Device, ram: hardware.Ram, exchange: ?Exchange, flags: Flags) !void {
    const Item = struct { index: usize, name: []const u8, discrete: bool, vram_bytes: u64, vram_free_bytes: u64, subgroup_size: u32, cooperative_matrix: bool, matrices_usable: bool, measured: Probe };
    const items = try arena.alloc(Item, devices.len);
    for (items, devices) |*x, d| x.* = .{
        .index = d.gpu.index,
        .name = d.gpu.name,
        .discrete = d.gpu.discrete,
        .vram_bytes = d.gpu.total,
        .vram_free_bytes = d.gpu.free,
        .subgroup_size = d.gpu.subgroup,
        .cooperative_matrix = d.gpu.cooperative_matrix,
        .matrices_usable = d.gpu.matrices,
        .measured = d.probe.?,
    };
    var line = Io.Writer.Allocating.init(arena);
    try flags.write(&line.writer);
    try std.json.Stringify.value(.{
        .schema = "spindle.tune.v1",
        .devices = items,
        .ram = ram,
        .exchange = exchange,
        .recommended = flags,
        .flags = line.written(),
    }, .{ .whitespace = .indent_2 }, out);
    try out.writeAll("\n");
}

test "recommendations follow memory, matrices and measured exchanges" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const one = try hardware.planned(a, 1, 11 * GIB);
    one[0].matrices = false;
    const f = try recommend(a, one, null);
    var w = Io.Writer.Allocating.init(a);
    try f.write(&w.writer);
    try t.expectEqualStrings("--device 0 --vram-mb 10752 --matrices 0 --sync submit --lookup 7 --context 16384", w.written());
    try t.expectEqual(8192, (try recommend(a, try hardware.planned(a, 1, 8 * GIB), null)).context);

    const two = try hardware.planned(a, 2, 16 * GIB);
    const g = try recommend(a, two, .{ .submit_us = 60, .event_us = 20 });
    w.clearRetainingCapacity();
    try g.write(&w.writer);
    try t.expectEqualStrings("--gpus 0,1 --matrices 1 --sync event --lookup 31 --context 32768", w.written());
    for ([_]?f64{ null, 55 }) |us| try t.expectEqual(.submit, (try recommend(a, two, .{ .submit_us = 60, .event_us = us })).sync);
    try t.expect(pair(&.{ .gpus = two, .live = false }));
    two[1].free = 8 * GIB;
    try t.expect(!pair(&.{ .gpus = two, .live = false }));
}

test "JSON output parses" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gpus = try hardware.planned(a, 1, 11 * GIB);
    gpus[0].name = "a \"GPU\"";
    var w = Io.Writer.Allocating.init(a);
    try writeJson(a, &w.writer, &.{.{ .gpu = gpus[0], .probe = .{ .host_to_device_gbs = 12.5, .device_to_host_gbs = 13, .device_memory_gbs = 500, .submit_us = 40 }, .failure = null }}, .{}, null, try recommend(a, gpus, null));
    const v = (try std.json.parseFromSliceLeaky(std.json.Value, a, w.written(), .{})).object;
    try t.expectEqualStrings("spindle.tune.v1", v.get("schema").?.string);
    try t.expectEqualStrings("a \"GPU\"", v.get("devices").?.array.items[0].object.get("name").?.string);
    try t.expectEqual(7, v.get("recommended").?.object.get("lookup").?.integer);
}
