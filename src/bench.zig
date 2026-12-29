//! `spindle bench` measures prompt processing and generation; `spindle run` continues a raw prompt greedily.
const std = @import("std");
const spindle = @import("spindle");
const engine = spindle.models.deltanet_moe;
const sampler = spindle.text.sampler;
const Io = std.Io;

pub fn main(gpa: std.mem.Allocator, io: Io, out: *Io.Writer, bench: bool, args: []const []const u8) !void {
    var opts = engine.Options{ .checkpoints = 2, .sequences = 1 };
    var path: ?[]const u8 = null;
    var prompt: ?[]const u8 = null;
    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);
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
            try files.append(gpa, v);
        } else if (std.mem.eql(u8, a, "--draft")) {
            opts.draft = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--lookup")) {
            opts.lookup = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--draft-confidence")) {
            opts.draft_confidence = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, a, "--pp")) {
            var it = std.mem.splitScalar(u8, v, ',');
            while (it.next()) |x| try sizes.append(gpa, try std.fmt.parseInt(usize, x, 10));
        } else return error.InvalidArguments;
    }
    if (sizes.items.len == 0 and (!bench or files.items.len == 0)) try sizes.appendSlice(gpa, &.{ 512, 4096 });
    const m = try engine.Model.load(gpa, io, path orelse return error.InvalidArguments, opts, out);
    defer m.deinit();

    if (!bench) {
        var ids = if (files.items.len > 0) try encodeFile(gpa, io, m, files.items[0]) else blk: {
            var ids: std.ArrayList(u32) = .empty;
            errdefer ids.deinit(gpa);
            try m.tok.encodeWithControls(gpa, prompt orelse return error.InvalidArguments, &ids);
            break :blk ids;
        };
        defer ids.deinit(gpa);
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
            try m.advance(id);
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
    if (files.items.len > 0) try m.timeBatches(out);
    for (files.items) |f| {
        var ids = try encodeFile(gpa, io, m, f);
        defer ids.deinit(gpa);
        try compare(gpa, io, m, ids.items, n_gen, f, out);
    }
}

fn encodeFile(gpa: std.mem.Allocator, io: Io, m: *engine.Model, path: []const u8) !std.ArrayList(u32) {
    const text = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20));
    defer gpa.free(text);
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(gpa);
    try m.tok.encodeWithControls(gpa, text, &ids);
    return ids;
}

/// Continues a text greedily, token by token and then speculatively, and checks that both agree.
fn compare(gpa: std.mem.Allocator, io: Io, m: *engine.Model, ids: []const u32, n_gen: usize, name: []const u8, out: *Io.Writer) !void {
    const want = try gpa.alloc(u32, n_gen);
    defer gpa.free(want);
    var ms: [2]f64 = undefined;
    var same: usize = n_gen;
    var margin: f32 = 0;
    // Highest logit after each token; equal batches must reproduce it exactly.
    const tops = try gpa.alloc(f32, n_gen);
    defer gpa.free(tops);
    var drift: f32 = 0;
    for (0..2) |pass| {
        try m.reset();
        const p0 = Io.Timestamp.now(io, .awake);
        try m.eval(ids, true);
        if (pass == 0) try out.print("{s}: prompt {d} {d:.1} tok/s", .{ std.fs.path.basename(name), ids.len, @as(f64, @floatFromInt(ids.len)) * 1000 / elapsed(io, p0) });
        m.stats = .{};
        const t0 = Io.Timestamp.now(io, .awake);
        for (want, 0..) |*w, i| {
            const top = try sampler.best(m.logits());
            const id = top.id;
            if (pass == 0) tops[i] = top.logit else drift = @max(drift, @abs(top.logit - tops[i]));
            if (pass == 0) w.* = id else if (id != w.* and same == n_gen) {
                same = i;
                margin = @abs(m.logits()[id] - m.logits()[w.*]);
            }
            // After a difference the texts are no longer comparable: follow the reference.
            if (pass == 0) try m.eval(&.{id}, true) else try m.advance(w.*);
        }
        ms[pass] = elapsed(io, t0);
    }
    const per_s = @as(f64, @floatFromInt(n_gen)) * 1000;
    const s = m.stats;
    try out.print(", decode {d:.1} -> {d:.1} tok/s, {d:.2} tokens per batch, draft {d}/{d}, lookup {d}/{d}, logit drift {d:.5}, ", .{
        per_s / ms[0], per_s / ms[1], @as(f64, @floatFromInt(n_gen)) / @as(f64, @floatFromInt(@max(1, s.batches))), s.draft.right, s.draft.guessed, s.lookup.right, s.lookup.guessed, drift,
    });
    if (same == n_gen) try out.writeAll("identical\n") else try out.print("first difference at {d} (logit margin {d:.4})\n", .{ same, margin });
    try out.flush();
}

fn elapsed(io: Io, since: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(since.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
}

pub fn parseGpus(v: []const u8) ![2]usize {
    const comma = std.mem.indexOfScalar(u8, v, ',') orelse return error.InvalidArguments;
    return .{ try std.fmt.parseInt(usize, v[0..comma], 10), try std.fmt.parseInt(usize, v[comma + 1 ..], 10) };
}
