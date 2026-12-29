//! `spindle bench` measures prompt processing and generation; `spindle run` continues a raw prompt greedily.
const std = @import("std");
const spindle = @import("spindle");
const engine = spindle.models.deltanet_moe;
const sampler = spindle.text.sampler;
const Io = std.Io;

pub fn main(gpa: std.mem.Allocator, io: Io, out: *Io.Writer, bench: bool, args: []const []const u8) !void {
    var opts = engine.Options{ .checkpoints = 2 };
    var path: ?[]const u8 = null;
    var prompt: ?[]const u8 = null;
    var file: ?[]const u8 = null;
    var n_gen: usize = 128;
    var reps: usize = 3;
    var verify = false;
    var sizes: std.ArrayList(usize) = .empty;
    defer sizes.deinit(gpa);
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (!std.mem.startsWith(u8, a, "-")) {
            if (path != null) return error.InvalidArguments;
            path = a;
            continue;
        }
        if (std.mem.eql(u8, a, "--profile")) {
            opts.profile = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--verify")) {
            verify = true;
            continue;
        }
        if (i + 1 >= args.len) return error.InvalidArguments;
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--gpus")) {
            opts.gpus = try parseGpus(v);
        } else if (std.mem.eql(u8, a, "--ctx")) {
            opts.context = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--blocks")) {
            opts.blocks = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "-n") or std.mem.eql(u8, a, "--gen")) {
            n_gen = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--reps")) {
            reps = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--prompt")) {
            prompt = v;
        } else if (std.mem.eql(u8, a, "--file")) {
            file = v;
        } else if (std.mem.eql(u8, a, "--pp")) {
            var it = std.mem.splitScalar(u8, v, ',');
            while (it.next()) |x| try sizes.append(gpa, try std.fmt.parseInt(usize, x, 10));
        } else return error.InvalidArguments;
    }
    if (sizes.items.len == 0) try sizes.appendSlice(gpa, &.{ 512, 4096 });
    const m = try engine.Model.load(gpa, io, path orelse return error.InvalidArguments, opts, out);
    defer m.deinit();

    if (!bench) {
        const text = if (file) |f| try Io.Dir.cwd().readFileAlloc(io, f, gpa, .limited(16 << 20)) else try gpa.dupe(u8, prompt orelse return error.InvalidArguments);
        defer gpa.free(text);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        try m.tok.encodeWithControls(gpa, text, &ids);
        try m.eval(ids.items, true);
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(gpa);
        for (0..n_gen) |_| {
            const id = (try sampler.best(m.logits())).id;
            if (id == m.tok.eos_token_id) break;
            bytes.clearRetainingCapacity();
            try m.tok.appendBytes(gpa, id, &bytes);
            try out.writeAll(bytes.items);
            try out.flush();
            try m.eval(&.{id}, true);
        }
        try out.writeAll("\n");
        return;
    }

    // Varied, reproducible token stream: repeated tokens would route to the same few experts.
    var prng = std.Random.DefaultPrng.init(42);
    const toks = try gpa.alloc(u32, opts.context);
    defer gpa.free(toks);
    for (toks) |*t| t.* = prng.random().uintLessThan(u32, 200_000);
    if (verify) return m.verify(toks[0..7], out);
    try m.eval(toks[0..8], true); // records and warms up
    for (sizes.items) |n| {
        if (n > opts.context) return error.InvalidArguments;
        for (0..reps) |r| {
            try m.reset();
            const t0 = Io.Timestamp.now(io, .awake);
            try m.eval(toks[0..n], true);
            const ms = elapsed(io, t0);
            try out.print("pp{d} run {d}: {d:.1} ms, {d:.1} tok/s\n", .{ n, r + 1, ms, @as(f64, @floatFromInt(n)) * 1000 / ms });
            try out.flush();
        }
        if (opts.profile) try m.report(1, out);
        for (0..reps) |r| {
            const t0 = Io.Timestamp.now(io, .awake);
            for (0..n_gen) |_| try m.eval(&.{(try sampler.best(m.logits())).id}, true);
            const ms = elapsed(io, t0);
            try out.print("tg{d} at {d} run {d}: {d:.1} ms, {d:.1} tok/s\n", .{ n_gen, m.position() - n_gen, r + 1, ms, @as(f64, @floatFromInt(n_gen)) * 1000 / ms });
            try out.flush();
        }
        if (opts.profile) try m.report(0, out);
    }
}

fn elapsed(io: Io, since: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(since.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
}

pub fn parseGpus(v: []const u8) ![2]usize {
    const comma = std.mem.indexOfScalar(u8, v, ',') orelse return error.InvalidArguments;
    return .{ try std.fmt.parseInt(usize, v[0..comma], 10), try std.fmt.parseInt(usize, v[comma + 1 ..], 10) };
}
