//! `spindle fit` finds GGUF models on a hub or in a directory and tells which of them this computer can run, how, and how
//! fast at best. It reads headers only.
const std = @import("std");
const gguf = @import("format/gguf.zig");
const pack = @import("format/quant_pack.zig");
const spec = @import("models/spec.zig");
const placement = @import("models/expert_placement.zig");
const footprint = @import("models/footprint.zig");
const moe = @import("models/deltanet_moe.zig");
const hardware = @import("hardware.zig");
const hub = @import("hub.zig");
const tune = @import("tune.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const MIB = hardware.MIB;
const GIB = hardware.GIB;

/// RAM that stays available to the rest of the system.
const RAM_RESERVE = moe.Model.COMMIT_RESERVE;

pub const Tier = enum { FULL_VRAM, PARTIAL_VRAM_OFFLOAD, DUAL_GPU_TP2, WONT_FIT };

/// What a computer can move. Gigabytes are 10^9 bytes.
pub const Rates = struct {
    memory_gbs: f64 = 300,
    pcie_gbs: f64 = 12,
    exchange_us: f64 = 55,
    source: enum { assumed, measured, given } = .assumed,
};

pub const Plan = struct {
    tier: Tier,
    /// Adapter indices in use.
    gpus: []const usize = &.{},
    context: u32,
    /// Longest context that fits, in steps of 1024 tokens. 0 if none does.
    max_context: u32 = 0,
    sequences: u32 = 1,
    checkpoints: u32 = 0,
    lookup: u32 = 0,
    matrices: bool = false,
    /// Allocated on each GPU, and what may be.
    device_bytes: [2]u64 = .{ 0, 0 },
    device_limit: [2]u64 = .{ 0, 0 },
    /// Pinned and mapped host memory.
    host_bytes: u64 = 0,
    kv_bytes: u64 = 0,
    state_bytes: u64 = 0,
    scratch_bytes: u64 = 0,
    /// Routed experts in device and in host memory.
    expert_device_bytes: u64 = 0,
    expert_host_bytes: u64 = 0,
    /// Upper bound from bandwidths, without speculative decoding.
    estimated_tokens_per_second: ?f64 = null,
    reason: []const u8 = "",
};

const Mode = struct { sequences: u32, checkpoints: u32, lookup: u32 };
const modes = [_]Mode{
    .{ .sequences = 4, .checkpoints = 12, .lookup = 31 },
    .{ .sequences = 4, .checkpoints = 12, .lookup = 7 },
    .{ .sequences = 1, .checkpoints = 2, .lookup = 31 },
    .{ .sequences = 1, .checkpoints = 2, .lookup = 7 },
};

/// How the model runs with `context` tokens, and with how many it could.
pub fn plan(arena: Allocator, m: *const footprint.Model, host: *const hardware.Host, rates: Rates, context: u32) !Plan {
    var p = try planAt(arena, m, host, rates, m.roundContext(context));
    if (m.fixed_context) {
        p.max_context = if (p.tier == .WONT_FIT) 0 else m.max_context;
        return p;
    }
    var scratch = std.heap.ArenaAllocator.init(arena);
    defer scratch.deinit();
    const steps = m.max_context / 1024;
    if ((try planAt(scratch.allocator(), m, host, rates, m.max_context)).tier != .WONT_FIT) {
        p.max_context = m.max_context;
        return p;
    }
    // More tokens never take less memory.
    var good: u32 = 0;
    var bad: u32 = steps + 1;
    while (bad - good > 1) {
        _ = scratch.reset(.retain_capacity);
        const mid = good + (bad - good) / 2;
        const c = @min(mid * 1024, m.max_context);
        if ((try planAt(scratch.allocator(), m, host, rates, c)).tier == .WONT_FIT) bad = mid else good = mid;
    }
    p.max_context = good * 1024;
    return p;
}

fn planAt(arena: Allocator, m: *const footprint.Model, host: *const hardware.Host, rates: Rates, context: u32) !Plan {
    const chosen = hardware.best(host);
    const first = chosen.first orelse return .{ .tier = .WONT_FIT, .context = context, .reason = "no GPU" };
    const all: []const Mode = if (m.arch == .deltanet_moe) &modes else &.{.{ .sequences = 1, .checkpoints = 0, .lookup = 0 }};
    const limit = first.free -| tune.RESERVE;
    var refusal: ?Plan = null;

    const Try = struct {
        /// Keeps the first plan that only lacks memory, for its reason.
        fn check(a: Allocator, h: *const hardware.Host, x: Plan, why: *?Plan) !?Plan {
            var out = x;
            out.reason = try lacking(a, h, &x);
            if (out.reason.len == 0) return x;
            out.tier = .WONT_FIT;
            why.* = out;
            return null;
        }
    };

    // All of it on one GPU.
    for (all) |mode| {
        const p = try single(arena, m, first, limit, context, mode) orelse continue;
        if (p.expert_host_bytes == 0) if (try Try.check(arena, host, finish(m, p, rates), &refusal)) |x| return x;
    }
    if (m.two_gpus) if (chosen.second) |second| for (all) |mode| {
        const u = try m.usage(arena, .{ .n_gpu = 2, .context = context, .sequences = mode.sequences, .checkpoints = mode.checkpoints, .lookup = mode.lookup });
        const limits = [2]u64{ limit, second.free -| tune.RESERVE };
        var p = start(.DUAL_GPU_TP2, context, mode, &u);
        const swap = second.index < first.index;
        p.gpus = try arena.dupe(usize, if (swap) &.{ second.index, first.index } else &.{ first.index, second.index });
        p.device_limit = if (swap) .{ limits[1], limits[0] } else limits;
        p.matrices = first.matrices and second.matrices;
        p.host_bytes = m.mapped_bytes;
        p.expert_device_bytes = m.expert_bytes;
        if (u.device[0] > p.device_limit[0] or u.device[1] > p.device_limit[1]) continue;
        if (try Try.check(arena, host, finish(m, p, rates), &refusal)) |x| return x;
    };
    // Experts are worth more than a few extra guesses.
    if (m.layers.len > 0) for (all) |mode| {
        if (mode.lookup > 7) continue;
        const p = try single(arena, m, first, limit, context, mode) orelse continue;
        if (try Try.check(arena, host, finish(m, p, rates), &refusal)) |x| return x;
    };
    if (refusal) |x| return x;

    const last = all[all.len - 1];
    const u = try m.usage(arena, .{ .context = context, .sequences = last.sequences, .checkpoints = last.checkpoints, .lookup = last.lookup });
    var p = start(.WONT_FIT, context, last, &u);
    p.device_limit[0] = limit;
    p.reason = try std.fmt.allocPrint(arena, "needs {d} MiB of GPU memory{s}, {d} MiB can be used", .{
        u.device[0] / MIB + 1, if (m.layers.len > 0) " besides the experts" else "", limit / MIB,
    });
    return p;
}

fn start(tier: Tier, context: u32, mode: Mode, u: *const footprint.Usage) Plan {
    return .{
        .tier = tier,
        .context = context,
        .sequences = mode.sequences,
        .checkpoints = mode.checkpoints,
        .lookup = mode.lookup,
        .device_bytes = u.device,
        .kv_bytes = u.parts.get(.cache),
        .state_bytes = u.parts.get(.state),
        .scratch_bytes = u.parts.get(.scratch),
    };
}

/// Null if what has to be on the GPU does not fit.
fn single(arena: Allocator, m: *const footprint.Model, gpu: hardware.Gpu, limit: u64, context: u32, mode: Mode) !?Plan {
    const u = try m.usage(arena, .{ .context = context, .sequences = mode.sequences, .checkpoints = mode.checkpoints, .lookup = mode.lookup });
    // As in `deltanet_moe.Model.placeExperts`.
    const budget = placement.Budget{ .limit = limit, .fixed = u.device[0] + m.layers.len * moe.Loader.EXPERT_PADDING };
    const room = budget.room() catch return null;
    const placed = placement.place(m.layers, m.experts, room);
    var p = start(if (placed.host_bytes == 0) .FULL_VRAM else .PARTIAL_VRAM_OFFLOAD, context, mode, &u);
    p.gpus = try arena.dupe(usize, &.{gpu.index});
    p.matrices = gpu.matrices;
    p.device_limit[0] = limit;
    p.device_bytes[0] += placed.device_bytes;
    p.expert_device_bytes = placed.device_bytes;
    p.expert_host_bytes = placed.host_bytes;
    p.host_bytes = m.mapped_bytes + placed.host_bytes;
    return p;
}

/// Tells which kind of memory outside of the GPUs is too small. Empty if none is.
fn lacking(arena: Allocator, host: *const hardware.Host, p: *const Plan) ![]const u8 {
    if (host.ram.available) |n| if (p.host_bytes > n -| RAM_RESERVE) return std.fmt.allocPrint(arena, "needs {d} MiB of RAM, {d} MiB can be used", .{ p.host_bytes / MIB + 1, (n -| RAM_RESERVE) / MIB });
    // Windows charges GPU memory and pinned RAM to the commit limit, but not mapped files.
    const committed = p.device_bytes[0] + p.device_bytes[1] + p.expert_host_bytes;
    if (host.live) if (host.commit) |n| if (committed > n -| RAM_RESERVE) return std.fmt.allocPrint(arena, "needs {d} MiB of commit memory (RAM and pagefile), {d} MiB can be used", .{ committed / MIB + 1, (n -| RAM_RESERVE) / MIB });
    return "";
}

fn finish(m: *const footprint.Model, p: Plan, rates: Rates) Plan {
    var out = p;
    out.estimated_tokens_per_second = roofline(m, &p, rates);
    return out;
}

/// Each token reads all weights that are not experts and its share of the experts, once. Nothing else is counted but the
/// exchanges between two GPUs.
fn roofline(m: *const footprint.Model, p: *const Plan, rates: Rates) ?f64 {
    const n: f64 = @floatFromInt(p.gpus.len);
    const f = struct {
        fn f(x: u64) f64 {
            return @floatFromInt(x);
        }
    }.f;
    const device = (f(m.resident_bytes) + f(p.expert_device_bytes) * m.expert_share) / n;
    const link = f(p.expert_host_bytes) * m.expert_share;
    var seconds = device / (rates.memory_gbs * 1e9) + link / (rates.pcie_gbs * 1e9);
    if (p.gpus.len == 2) seconds += f(m.exchanges) * rates.exchange_us / 1e6;
    return if (seconds > 0) 1 / seconds else null;
}

// --- commands ------------------------------------------------------------------------------------------------------------

/// The path as one word of any common shell, or a placeholder if that is not possible.
fn quoted(arena: Allocator, path: []const u8) ![]const u8 {
    var plain = path.len > 0 and path[0] != '-';
    for (path) |c| switch (c) {
        'a'...'z', 'A'...'Z', '0'...'9', '.', '_', '-', '/', ':', '+' => {},
        0...31, 127...255, '"', '$', '`', '!', '%', '\'' => return "MODEL.gguf",
        else => plain = false,
    };
    if (plain) return path;
    if (path.len == 0 or path[0] == '-' or path[path.len - 1] == '\\') return "MODEL.gguf";
    return std.fmt.allocPrint(arena, "\"{s}\"", .{path});
}

/// A command that starts the model as planned, or null if it does not fit.
pub fn command(arena: Allocator, m: *const footprint.Model, p: *const Plan, path: []const u8) !?[]const u8 {
    if (p.tier == .WONT_FIT) return null;
    const model = try quoted(arena, path);
    var w = Io.Writer.Allocating.init(arena);
    const o = &w.writer;
    // Only options that each command knows.
    switch (m.arch) {
        .deltanet_gqa => {
            try o.print("spindle edit {s} \"um please send the notes\" --device {d}", .{ model, p.gpus[0] });
            return w.written();
        },
        .dense_swa => try o.print("spindle run {s} --prompt \"The capital of France is\" -n 64", .{model}),
        .deltanet_moe => try o.print("spindle serve {s}", .{model}),
        .unknown => return null,
    }
    if (p.gpus.len == 2) try o.print(" --gpus {d},{d}", .{ p.gpus[0], p.gpus[1] }) else try o.print(" --device {d}", .{p.gpus[0]});
    if (m.arch == .deltanet_moe) {
        if (p.gpus.len == 1) try o.print(" --vram-mb {d}", .{p.device_limit[0] / MIB});
        try o.print(" --context {d}", .{p.context});
        if (p.checkpoints != 12) try o.print(" --sequences {d} --checkpoints {d}", .{ p.sequences, p.checkpoints });
        try o.print(" --lookup {d} --matrices {d}", .{ p.lookup, @intFromBool(p.matrices) });
    } else try o.print(" --context {d}", .{p.context});
    try o.writeAll(" --sync submit");
    return w.written();
}

// --- results -------------------------------------------------------------------------------------------------------------

pub const Entry = struct {
    repo: ?[]const u8 = null,
    downloads: ?u64 = null,
    file: []const u8,
    url: ?[]const u8 = null,
    shards: usize,
    file_bytes: u64,
    /// As the file names it, and the engine for it.
    architecture: []const u8 = "",
    engine: []const u8 = "unsupported",
    /// No engine knows the architecture.
    unknown: bool = false,
    /// Why it is not supported, or why nothing is known.
    problem: ?[]const u8 = null,
    weight_bytes: u64 = 0,
    resident_bytes: u64 = 0,
    expert_bytes: u64 = 0,
    plan: ?Plan = null,
    command: ?[]const u8 = null,
};

/// Reads the headers of a model and plans how to run it. Failures become part of the result.
fn examine(gpa: Allocator, arena: Allocator, source: hub.Source, c: hub.Candidate, model_path: []const u8, host: *const hardware.Host, rates: Rates, context: u32) !Entry {
    var e = Entry{ .file = c.path, .shards = c.shards, .file_bytes = c.bytes };
    var own = std.heap.ArenaAllocator.init(gpa);
    defer own.deinit();
    const a = own.allocator();
    var arch: []const u8 = "";
    var fault: []const u8 = "";
    const headers = hub.readHeaders(a, source, c, &arch) catch |x| {
        if (x == error.OutOfMemory) return error.OutOfMemory;
        e.architecture = try arena.dupe(u8, arch);
        e.unknown = x == error.UnsupportedArchitecture;
        e.problem = switch (x) {
            error.UnsupportedArchitecture => "no engine for this architecture",
            error.HttpStatus => try std.fmt.allocPrint(arena, "HTTP status {d}", .{source.remote.client.status}),
            else => try std.fmt.allocPrint(arena, "cannot read the header: {s}", .{@errorName(x)}),
        };
        return e;
    };
    e.architecture = try arena.dupe(u8, arch);
    const m = footprint.Model.read(a, .{ .headers = headers.list, .meta = headers.meta }, &fault) catch |x| {
        if (x == error.OutOfMemory) return error.OutOfMemory;
        e.problem = if (fault.len > 0) try arena.dupe(u8, fault) else @errorName(x);
        return e;
    };
    e.engine = m.arch.name();
    e.weight_bytes = m.file_bytes;
    e.resident_bytes = m.resident_bytes;
    e.expert_bytes = m.expert_bytes;
    var p = try plan(a, &m, host, rates, context);
    e.command = if (try command(a, &m, &p, model_path)) |x| try arena.dupe(u8, x) else null;
    p.gpus = try arena.dupe(usize, p.gpus);
    p.reason = try arena.dupe(u8, p.reason);
    e.plan = p;
    return e;
}

const Options = struct {
    query: ?[]const u8 = null,
    vendor: hub.Vendor = .hf,
    local: ?[]const u8 = null,
    context: u32 = 16384,
    limit: usize = 10,
    files: usize = 4,
    json: bool = false,
};

const usage_text =
    \\usage: spindle fit <search words> [--vendor hf|modelscope] [--limit REPOS] [--files PER_REPO] [options]
    \\       spindle fit --local <directory or file> [options]
    \\  --context N           tokens to plan for (default 16384)
    \\  --device N | --gpus A,B   consider only these adapters
    \\  --profile P           plan for another computer: 8gb, 24gb, 2x16gb/64gb (GPUs/RAM)
    \\  --vram-mb N           plan for that much memory on each GPU
    \\  --ram-mb N            plan for that much available RAM
    \\  --mem-gbs X, --pcie-gbs X   bandwidths for the speed estimate
    \\  --json
    \\
;

pub fn main(gpa: Allocator, io: Io, out: *Io.Writer, args: []const []const u8) !void {
    return run(gpa, io, out, args) catch |e| {
        if (e == error.InvalidArguments or e == error.InvalidProfile) try out.writeAll(usage_text);
        return e;
    };
}

fn run(gpa: Allocator, io: Io, out: *Io.Writer, args: []const []const u8) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var o = Options{};
    var profile: ?[]const u8 = null;
    var devices: ?[]const u8 = null;
    var vram: ?u64 = null;
    var ram: ?u64 = null;
    var memory_gbs: ?f64 = null;
    var pcie_gbs: ?f64 = null;
    var words: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (!std.mem.startsWith(u8, a, "-")) {
            try words.append(arena, a);
            continue;
        }
        if (std.mem.eql(u8, a, "--json")) {
            o.json = true;
            continue;
        }
        i += 1;
        if (i >= args.len) return error.InvalidArguments;
        const v = args[i];
        if (std.mem.eql(u8, a, "--vendor")) {
            o.vendor = std.meta.stringToEnum(hub.Vendor, v) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--local")) {
            o.local = v;
        } else if (std.mem.eql(u8, a, "--context") or std.mem.eql(u8, a, "--ctx")) {
            o.context = try number(u32, v);
        } else if (std.mem.eql(u8, a, "--limit")) {
            o.limit = @min(100, try number(usize, v));
        } else if (std.mem.eql(u8, a, "--files")) {
            o.files = try number(usize, v);
        } else if (std.mem.eql(u8, a, "--profile")) {
            profile = v;
        } else if (std.mem.eql(u8, a, "--device") or std.mem.eql(u8, a, "--gpus")) {
            devices = v;
        } else if (std.mem.eql(u8, a, "--vram-mb")) {
            vram = @as(u64, try number(u32, v)) * MIB;
        } else if (std.mem.eql(u8, a, "--ram-mb")) {
            ram = @as(u64, try number(u32, v)) * MIB;
        } else if (std.mem.eql(u8, a, "--mem-gbs")) {
            memory_gbs = try rate(v);
        } else if (std.mem.eql(u8, a, "--pcie-gbs")) {
            pcie_gbs = try rate(v);
        } else return error.InvalidArguments;
    }
    if (words.items.len > 0) o.query = try std.mem.join(arena, " ", words.items);
    if ((o.query == null) == (o.local == null)) return error.InvalidArguments;

    var host = try hardware.probe(arena, io);
    if (profile) |x| {
        const here = host.ram;
        host = try hardware.parseProfile(arena, x);
        if (host.ram.total == null) host.ram = here;
    }
    if (devices) |x| try hardware.select(&host, arena, x);
    if (vram) |n| {
        if (host.gpus.len == 0) host.gpus = try hardware.planned(arena, 1, n);
        for (host.gpus) |*g| {
            g.total = n;
            g.free = n;
        }
    }
    if (ram) |n| host.ram = .{ .total = n, .available = n };
    const planned = profile != null or vram != null or ram != null;
    var rates = Rates{};
    if (profile == null and vram == null) if (hardware.best(&host).first) |g| {
        if (!g.discrete) rates.memory_gbs = 50;
        if (tune.measure(gpa, io, g.index)) |x| {
            rates = .{ .memory_gbs = x.device_memory_gbs, .pcie_gbs = x.host_to_device_gbs, .source = .measured };
        } else |_| {}
    };
    if (memory_gbs) |x| rates.memory_gbs = x;
    if (pcie_gbs) |x| rates.pcie_gbs = x;
    if (memory_gbs != null or pcie_gbs != null) rates.source = .given;
    if (planned) host.live = false;

    var entries: std.ArrayList(Entry) = .empty;
    var received: u64 = 0;
    if (o.local) |path| {
        try scan(gpa, arena, io, path, &host, rates, o.context, &entries);
    } else received = try search(gpa, arena, io, out, &o, &host, rates, &entries);

    if (o.json) try writeJson(out, &o, &host, rates, received, entries.items) else try writeText(arena, out, &o, &host, rates, received, entries.items);
}

fn number(comptime T: type, v: []const u8) !T {
    const n = std.fmt.parseInt(T, v, 10) catch return error.InvalidArguments;
    return if (n == 0) error.InvalidArguments else n;
}

fn rate(v: []const u8) !f64 {
    const x = std.fmt.parseFloat(f64, v) catch return error.InvalidArguments;
    return if (x > 0 and std.math.isFinite(x)) x else error.InvalidArguments;
}

fn scan(gpa: Allocator, arena: Allocator, io: Io, path: []const u8, host: *const hardware.Host, rates: Rates, context: u32, entries: *std.ArrayList(Entry)) !void {
    const single_file = std.ascii.endsWithIgnoreCase(path, ".gguf");
    const root = if (single_file) std.fs.path.dirname(path) orelse "." else path;
    var dir = try Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
    defer dir.close(io);
    var files: std.ArrayList(hub.File) = .empty;
    var walker = try dir.walk(arena);
    defer walker.deinit();
    while (try walker.next(io)) |x| {
        if (x.kind != .file or !std.ascii.endsWithIgnoreCase(x.basename, ".gguf")) continue;
        const size = (dir.statFile(io, x.path, .{}) catch continue).size;
        try files.append(arena, .{ .path = try arena.dupe(u8, x.path), .bytes = size });
    }
    std.mem.sort(hub.File, files.items, {}, struct {
        fn f(_: void, a: hub.File, b: hub.File) bool {
            return std.mem.lessThan(u8, a.path, b.path);
        }
    }.f);
    for (try hub.candidates(arena, files.items)) |c| {
        if (single_file and !std.mem.eql(u8, c.path, std.fs.path.basename(path))) continue;
        const full = if (single_file) path else try std.fs.path.join(arena, &.{ root, c.path });
        try entries.append(arena, try examine(gpa, arena, .{ .local = .{ .io = io, .dir = dir } }, c, full, host, rates, context));
    }
    if (single_file and entries.items.len == 0) return error.FileNotFound;
}

/// Returns the bytes received.
fn search(gpa: Allocator, arena: Allocator, io: Io, out: *Io.Writer, o: *const Options, host: *const hardware.Host, rates: Rates, entries: *std.ArrayList(Entry)) !u64 {
    var client = hub.Client.init(gpa, io);
    defer client.deinit();
    const answer = client.json(arena, try hub.searchUrl(arena, o.vendor, o.query.?, o.limit)) catch |e| {
        if (e == error.HttpStatus) try out.print("the search failed with HTTP status {d}\n", .{client.status}) else try out.print("the search failed: {s}\n", .{@errorName(e)});
        return e;
    };
    for (try hub.parseSearch(arena, o.vendor, answer)) |repo| {
        const found = blk: {
            const text = client.json(arena, try hub.filesUrl(arena, o.vendor, repo.id)) catch |e| break :blk e;
            break :blk hub.candidates(arena, hub.parseFiles(arena, o.vendor, text) catch |e| break :blk e);
        } catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            try entries.append(arena, .{ .repo = repo.id, .downloads = repo.downloads, .file = "", .shards = 0, .file_bytes = 0, .problem = if (e == error.HttpStatus)
                try std.fmt.allocPrint(arena, "HTTP status {d}", .{client.status})
            else
                try std.fmt.allocPrint(arena, "cannot list its files: {s}", .{@errorName(e)}) });
            continue;
        };
        rank(found, host);
        var left = o.files;
        var other: []const u8 = "";
        for (found) |c| {
            if (left == 0) break;
            var e = try examine(gpa, arena, .{ .remote = .{ .client = &client, .vendor = o.vendor, .repo = repo.id } }, c, std.fs.path.basenamePosix(c.path), host, rates, o.context);
            e.repo = repo.id;
            e.downloads = repo.downloads;
            e.url = try hub.downloadUrl(arena, o.vendor, repo.id, c.path);
            if (e.unknown) {
                // The other files of a repository are usually the same model in other weight formats, but some add a small
                // draft model of another architecture.
                if (std.mem.eql(u8, other, e.architecture)) break;
                other = e.architecture;
            } else left -= 1;
            try entries.append(arena, e);
        }
    }
    return client.received;
}

/// Whether a file name contains a weight format that the engines have kernels for.
fn readable(name: []const u8) bool {
    return inline for (comptime std.meta.tags(gguf.GgmlType)) |ty| {
        if (ty != .f32 and pack.layout(ty) != null and std.ascii.findIgnoreCase(name, ty.name()) != null) break true;
    } else false;
}

/// Names with a supported weight format come first. Of those, and of the others, the largest files that GPU memory can
/// hold come first, then the rest from small to large.
pub fn rank(list: []hub.Candidate, host: *const hardware.Host) void {
    const b = hardware.best(host);
    const room = (if (b.first) |g| g.free -| tune.RESERVE else 0) + (if (b.second) |g| g.free -| tune.RESERVE else 0);
    std.mem.sort(hub.Candidate, list, room, struct {
        fn f(most: u64, x: hub.Candidate, y: hub.Candidate) bool {
            const known = readable(x.path);
            if (known != readable(y.path)) return known;
            const fits = x.bytes <= most;
            if (fits != (y.bytes <= most)) return fits;
            return if (fits) x.bytes > y.bytes else x.bytes < y.bytes;
        }
    }.f);
}

// --- output --------------------------------------------------------------------------------------------------------------

/// Text from a hub or file, without control characters that a terminal would obey.
fn clean(arena: Allocator, text: []const u8) ![]const u8 {
    const own = try arena.dupe(u8, text);
    for (own) |*c| if (c.* < 32 or c.* == 127) {
        c.* = '?';
    };
    return if (std.unicode.utf8ValidateSlice(own)) own else "?";
}

fn gib(n: u64) f64 {
    return @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(GIB));
}

fn writeText(arena: Allocator, out: *Io.Writer, o: *const Options, host: *const hardware.Host, rates: Rates, received: u64, entries: []const Entry) !void {
    if (host.gpus.len == 0) try out.writeAll("no Vulkan adapter found; use --vram-mb or --profile to plan for one\n");
    for (host.gpus) |g| try out.print("[{d}] {s}: {d} MiB, {d} MiB usable, matrices {s}\n", .{ g.index, g.name, g.total / MIB, g.free / MIB, if (g.matrices) "yes" else "no" });
    if (host.ram.total) |n| try out.print("RAM: {d} MiB, {d} MiB available\n", .{ n / MIB, (host.ram.available orelse 0) / MIB }) else try out.writeAll("RAM: unknown, not checked\n");
    try out.print("bandwidth ({t}): {d:.0} GB/s of GPU memory, {d:.1} GB/s of PCIe\n\n", .{ rates.source, rates.memory_gbs, rates.pcie_gbs });
    if (entries.len == 0) {
        try out.writeAll(if (o.local != null) "no GGUF files found\n" else "no GGUF models found\n");
        return;
    }
    try out.print("{s: <21}{s: >9}{s: >9}{s: >9}{s: >9}{s: >9}{s: >9}{s: >8}  model\n", .{ "fit", "file GiB", "GPU GiB", "RAM GiB", "KV GiB", "context", "longest", "tok/s*" });
    for (entries) |e| {
        const name = try clean(arena, if (e.repo) |r| (if (e.file.len > 0) try std.fmt.allocPrint(arena, "{s}/{s}", .{ r, e.file }) else r) else e.file);
        if (e.plan) |p| {
            try out.print("{s: <21}{d: >9.1}{d: >9.1}{d: >9.1}{d: >9.2}{d: >9}{d: >9}", .{ @tagName(p.tier), gib(e.file_bytes), gib(p.device_bytes[0] + p.device_bytes[1]), gib(p.host_bytes), gib(p.kv_bytes), p.context, p.max_context });
            if (p.estimated_tokens_per_second) |x| (if (p.tier != .WONT_FIT) try out.print("{d: >8.1}", .{x}) else try out.print("{s: >8}", .{"-"})) else try out.print("{s: >8}", .{"-"});
            try out.print("  {s}\n", .{name});
            if (p.expert_host_bytes > 0 and p.tier != .WONT_FIT) try out.print("    {d:.1} GiB of the experts on the GPU, {d:.1} GiB read from RAM\n", .{ gib(p.expert_device_bytes), gib(p.expert_host_bytes) });
            if (p.reason.len > 0) try out.print("    {s}\n", .{p.reason});
            if (e.command) |c| try out.print("    {s}\n", .{c});
        } else {
            try out.print("{s: <21}{d: >9.1}{s: >62}  {s}\n", .{ "unsupported", gib(e.file_bytes), "", name });
            if (e.architecture.len > 0) try out.print("    architecture {s}: ", .{try clean(arena, e.architecture)}) else try out.writeAll("    ");
            try out.print("{s}\n", .{try clean(arena, e.problem orelse "")});
        }
    }
    try out.writeAll("\n* estimate: upper bound from bandwidth and bytes read per token, without speculative decoding\n");
    if (o.local == null) try out.print("{d:.1} MiB received; no weights were downloaded\n", .{@as(f64, @floatFromInt(received)) / @as(f64, @floatFromInt(MIB))});
}

fn writeJson(out: *Io.Writer, o: *const Options, host: *const hardware.Host, rates: Rates, received: u64, entries: []const Entry) !void {
    var s: std.json.Stringify = .{ .writer = out, .options = .{ .whitespace = .indent_2 } };
    try s.beginObject();
    inline for (.{
        .{ "schema", "spindle.fit.v1" },
        .{ "vendor", if (o.local == null) @as(?hub.Vendor, o.vendor) else null },
        .{ "query", o.query },
        .{ "local", o.local },
        .{ "context_requested", o.context },
        .{ "bytes_received", received },
    }) |x| {
        try s.objectField(x[0]);
        try s.write(x[1]);
    }
    try s.objectField("hardware");
    try s.beginObject();
    try s.objectField("live");
    try s.write(host.live);
    try s.objectField("gpus");
    try s.beginArray();
    for (host.gpus) |g| try s.write(.{ .index = g.index, .name = g.name, .discrete = g.discrete, .vram_bytes = g.total, .vram_free_bytes = g.free, .subgroup_size = g.subgroup, .cooperative_matrix = g.cooperative_matrix, .matrices_usable = g.matrices });
    try s.endArray();
    try s.objectField("ram");
    try s.write(host.ram);
    try s.endObject();
    try s.objectField("estimate");
    try s.write(.{ .kind = "roofline upper bound, not a measurement", .rates = rates });
    try s.objectField("models");
    try s.write(entries);
    try s.endObject();
    try out.writeAll("\n");
}

test {
    _ = @import("fit_test.zig");
}
