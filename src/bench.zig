//! `spindle bench` measures prompt processing and generation; `spindle run` continues a raw prompt greedily.
const std = @import("std");
const spindle = @import("spindle");
const engine = spindle.models.deltanet_moe;
const dense = spindle.models.dense_swa;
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
    var parity = false;
    var parallel = false;
    var fanout: usize = 0;
    var strength = false;
    var ids: [2]usize = undefined;
    var gpus: ?[]const usize = null;
    // An option that only the mixture-of-experts engine has.
    var special: ?[]const u8 = null;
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
        for ([_][]const u8{ "--profile", "--verify", "--parallel", "--parity", "--blocks", "--draft", "--lookup", "--matrices", "--vram-mb", "--expert-profile", "--save-expert-profile", "--fanout", "--state-adapter", "--state-strength" }) |x| if (std.mem.eql(u8, a, x)) {
            special = x;
        };
        if (std.mem.eql(u8, a, "--profile")) {
            opts.profile = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--verify")) {
            verify = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--parallel")) {
            parallel = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--parity")) {
            parity = true;
            continue;
        }
        if (i + 1 >= args.len) return error.InvalidArguments;
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--gpus") or std.mem.eql(u8, a, "--device")) {
            gpus = try parseGpus(v, &ids);
            if (gpus.?.len != 1 and a[2] == 'd') return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--vram-mb")) {
            opts.vram_mb = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--expert-profile")) {
            opts.expert_profile = v;
        } else if (std.mem.eql(u8, a, "--save-expert-profile")) {
            opts.save_expert_profile = v;
        } else if (std.mem.eql(u8, a, "--state-adapter")) {
            opts.state_adapter = v;
        } else if (std.mem.eql(u8, a, "--state-strength")) {
            opts.state_strength = try parseStrength(v);
            strength = true;
        } else if (std.mem.eql(u8, a, "--fanout")) {
            fanout = try std.fmt.parseInt(usize, v, 10);
            if (fanout < 2 or fanout > engine.MAX_STREAMS) return error.InvalidArguments;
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
        } else if (std.mem.eql(u8, a, "--sync")) {
            opts.sync = std.meta.stringToEnum(@TypeOf(opts.sync), v) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--matrices")) {
            opts.matrices = try std.fmt.parseInt(u1, v, 10) != 0;
        } else if (std.mem.eql(u8, a, "--pp")) {
            var it = std.mem.splitScalar(u8, v, ',');
            while (it.next()) |x| try sizes.append(gpa, try std.fmt.parseInt(usize, x, 10));
        } else return error.InvalidArguments;
    }
    if (sizes.items.len == 0 and (!bench or files.items.len == 0)) try sizes.appendSlice(gpa, &.{ 512, 4096 });
    const file = path orelse return error.InvalidArguments;
    if (try archOf(gpa, io, file) == .dense_swa) {
        if (special) |x| {
            try out.print("{s} does not apply to this model\n", .{x});
            return error.InvalidArguments;
        }
        const m = try dense.Model.load(gpa, io, file, .{ .gpus = gpus orelse &.{0}, .context = opts.context, .sync = opts.sync }, out);
        defer m.deinit();
        if (bench) return denseBench(gpa, io, m, sizes.items, files.items, n_gen, reps, out);
        return denseRun(gpa, io, m, prompt, files.items, n_gen, out);
    }
    if (gpus) |x| opts.gpus = x;
    if (parallel) {
        if (!bench or files.items.len == 0 or files.items.len > engine.MAX_STREAMS) return error.InvalidArguments;
        opts.sequences = @intCast(files.items.len);
    }
    if (strength and opts.state_adapter == null) return strengthAlone(out);
    if (fanout > 0) {
        if (!bench or parallel or files.items.len == 0) return error.InvalidArguments;
        opts.sequences = @intCast(fanout);
        opts.checkpoints = @intCast(4 * fanout);
    }
    const m = try engine.Model.load(gpa, io, file, opts, out);
    defer m.deinit();

    if (!bench) {
        var toks = if (files.items.len > 0) try encodeFile(gpa, io, m, files.items[0]) else blk: {
            var list: std.ArrayList(u32) = .empty;
            errdefer list.deinit(gpa);
            try m.tok.encodeWithControls(gpa, prompt orelse return error.InvalidArguments, &list);
            break :blk list;
        };
        defer toks.deinit(gpa);
        const s = try m.open(&.{});
        defer s.close();
        try s.eval(toks.items, true);
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(gpa);
        for (0..n_gen) |n| {
            const id = (try sampler.best(s.logits())).id;
            if (id == m.tok.eos_token_id) break;
            if (n == 0) try s.steer(m.strength(null));
            bytes.clearRetainingCapacity();
            try m.tok.appendBytes(gpa, id, &bytes);
            try out.writeAll(bytes.items);
            try out.flush();
            try s.advance(id);
        }
        try out.writeAll("\n");
        return m.saveProfile();
    }

    // Varied, reproducible token stream: repeated tokens would route to the same few experts.
    var prng = std.Random.DefaultPrng.init(42);
    const toks = try gpa.alloc(u32, opts.context);
    defer gpa.free(toks);
    for (toks) |*t| t.* = prng.random().uintLessThan(u32, 200_000);
    if (verify) return m.verify(toks[0..7], out);
    try m.warmUp();
    for (sizes.items) |n| {
        if (n > opts.context) return error.InvalidArguments;
        const s = try m.open(&.{});
        defer s.close();
        for (0..reps) |r| {
            try s.restart();
            const t0 = Io.Timestamp.now(io, .awake);
            try s.eval(toks[0..n], true);
            const ms = elapsed(io, t0);
            try out.print("pp{d} run {d}: {d:.1} ms, {d:.1} tok/s\n", .{ n, r + 1, ms, @as(f64, @floatFromInt(n)) * 1000 / ms });
            try out.flush();
        }
        if (opts.profile) try m.report(1, out);
        for (0..reps) |r| {
            const t0 = Io.Timestamp.now(io, .awake);
            for (0..n_gen) |_| try s.eval(&.{(try sampler.best(s.logits())).id}, true);
            const ms = elapsed(io, t0);
            try out.print("tg{d} at {d} run {d}: {d:.1} ms, {d:.1} tok/s\n", .{ n_gen, s.position() - n_gen, r + 1, ms, @as(f64, @floatFromInt(n_gen)) * 1000 / ms });
            try out.flush();
        }
        if (opts.profile) try m.report(0, out);
    }
    if (files.items.len > 0 and !parity and fanout == 0) try m.timeBatches(out);
    // If there are texts, a profile is only about them.
    if (files.items.len > 0) try m.forgetUses();
    if (parallel) {
        try together(gpa, io, m, files.items, n_gen, out);
        return m.saveProfile();
    }
    for (files.items) |f| {
        var text = try encodeFile(gpa, io, m, f);
        defer text.deinit(gpa);
        if (fanout > 0) try fanOut(gpa, io, m, text.items, fanout, n_gen, f, out) else if (parity) try prefillParity(gpa, m, text.items, n_gen, f, out) else try compare(gpa, io, m, text.items, n_gen, f, out);
    }
    try m.saveProfile();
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
    var steer_ms: f64 = 0;
    const s = try m.open(&.{});
    defer s.close();
    for (0..2) |pass| {
        try s.restart();
        const p0 = Io.Timestamp.now(io, .awake);
        try s.eval(ids, true);
        if (pass == 0) try out.print("{s}: prompt {d} {d:.1} tok/s", .{ std.fs.path.basename(name), ids.len, @as(f64, @floatFromInt(ids.len)) * 1000 / elapsed(io, p0) });
        s.stats = .{};
        const t0 = Io.Timestamp.now(io, .awake);
        for (want, 0..) |*w, i| {
            const top = try sampler.best(s.logits());
            const id = top.id;
            if (pass == 0) tops[i] = top.logit else drift = @max(drift, @abs(top.logit - tops[i]));
            if (pass == 0) w.* = id else if (id != w.* and same == n_gen) {
                same = i;
                margin = @abs(s.logits()[id] - s.logits()[w.*]);
            }
            if (i == 0) {
                const t1 = Io.Timestamp.now(io, .awake);
                try s.steer(m.strength(null));
                steer_ms = elapsed(io, t1);
            }
            // After a difference the texts are no longer comparable: follow the reference.
            if (pass == 0) try s.eval(&.{id}, true) else try s.advance(w.*);
        }
        ms[pass] = elapsed(io, t0);
    }
    const per_s = @as(f64, @floatFromInt(n_gen)) * 1000;
    const x = s.stats;
    // Of the reference tokens and their logits, to compare builds.
    var hash: std.hash.Crc32 = .init();
    hash.update(std.mem.sliceAsBytes(want));
    hash.update(std.mem.sliceAsBytes(tops));
    try out.print(", decode {d:.1} -> {d:.1} tok/s, {d:.2} tokens per batch, draft {d}/{d}, lookup {d}/{d}, logit drift {d:.5}, hash {x:0>8}, ", .{
        per_s / ms[0], per_s / ms[1], @as(f64, @floatFromInt(n_gen)) / @as(f64, @floatFromInt(@max(1, x.batches))), x.draft.right, x.draft.guessed, x.lookup.right, x.lookup.guessed, drift, hash.final(),
    });
    if (m.strength(null) > 0) try out.print("state edit {d:.3} ms, ", .{steer_ms});
    if (same == n_gen) try out.writeAll("identical\n") else try out.print("first difference at {d} (logit margin {d:.4})\n", .{ same, margin });
    try out.flush();
}

/// A text that a thread of its own continues greedily.
const Writer = struct {
    m: *engine.Model,
    ids: std.ArrayList(u32),
    toks: []u32,
    tops: []f32,
    stats: engine.Model.Stats = .{},
    /// Where the texts of a fan-out part. Null: evaluate everything.
    mark: ?usize = null,
    reused: usize = 0,
    /// Counts down to the end of all prompts, so that generation can be timed on its own.
    busy: *std.atomic.Value(usize),
    failed: ?anyerror = null,

    fn run(w: *Writer) void {
        w.write() catch |e| {
            w.failed = e;
        };
    }

    fn write(w: *Writer) !void {
        const s = blk: {
            defer _ = w.busy.fetchSub(1, .acq_rel);
            if (w.mark) |mark| {
                const s = try w.m.start(w.ids.items, &.{mark});
                w.reused = s.reused;
                break :blk s;
            }
            const s = try w.m.open(&.{});
            errdefer s.close();
            try s.eval(w.ids.items, true);
            break :blk s;
        };
        defer s.close();
        while (w.busy.load(.acquire) > 0) std.Thread.yield() catch {};
        for (w.toks, w.tops, 0..) |*t, *top, i| {
            const best = try sampler.best(s.logits());
            t.* = best.id;
            top.* = best.logit;
            if (i == 0) try s.steer(w.m.strength(null));
            try s.advance(best.id);
        }
        w.stats = s.stats;
    }
};

/// Continues texts one after the other and then all at the same time, and checks that both give the same tokens and logits.
fn together(gpa: std.mem.Allocator, io: Io, m: *engine.Model, paths: []const []const u8, n_gen: usize, out: *Io.Writer) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const alone = try arena.alloc(Writer, paths.len);
    const shared = try arena.alloc(Writer, paths.len);
    var busy: std.atomic.Value(usize) = .init(0);
    var sum: f64 = 0;
    for (alone, shared, paths) |*a, *b, path| {
        a.* = .{ .m = m, .ids = try encodeFile(arena, io, m, path), .toks = try arena.alloc(u32, n_gen), .tops = try arena.alloc(f32, n_gen), .busy = &busy };
        b.* = .{ .m = m, .ids = a.ids, .toks = try arena.alloc(u32, n_gen), .tops = try arena.alloc(f32, n_gen), .busy = &busy };
        busy.store(1, .release);
        const t = try std.Thread.spawn(.{}, Writer.run, .{a});
        while (busy.load(.acquire) > 0) std.Thread.yield() catch {};
        const t0 = Io.Timestamp.now(io, .awake);
        t.join();
        if (a.failed) |e| return e;
        sum += elapsed(io, t0);
    }
    const per_s = @as(f64, @floatFromInt(n_gen * paths.len)) * 1000;
    try out.print("{d} texts of {d} tokens one after the other: {d:.1} tok/s\n", .{ paths.len, n_gen, per_s / sum });
    try out.flush();
    for (0..3) |_| {
        const threads = try arena.alloc(std.Thread, paths.len);
        busy.store(paths.len, .release);
        for (threads, shared) |*t, *w| t.* = try std.Thread.spawn(.{}, Writer.run, .{w});
        while (busy.load(.acquire) > 0) std.Thread.yield() catch {};
        const t0 = Io.Timestamp.now(io, .awake);
        for (threads) |t| t.join();
        const ms = elapsed(io, t0);
        try out.print("at the same time: {d:.1} tok/s;", .{per_s / ms});
        for (alone, shared, paths) |*a, *b, path| {
            if (b.failed) |e| return e;
            const same = std.mem.eql(u32, a.toks, b.toks) and std.mem.eql(f32, a.tops, b.tops);
            try out.print(" {s} {s} ({d:.2} per batch, draft {d}/{d}, lookup {d}/{d})", .{ std.fs.path.basename(path), if (same) "identical" else "DIFFERENT", @as(f64, @floatFromInt(n_gen)) / @as(f64, @floatFromInt(@max(1, b.stats.batches))), b.stats.draft.right, b.stats.draft.guessed, b.stats.lookup.right, b.stats.lookup.guessed });
        }
        try out.writeAll("\n");
        try out.flush();
    }
}

/// Continues one prompt in several ways, each from a cold cache and then all at the same time, and checks that both give the
/// same tokens and logits and that the prompt was evaluated only once.
fn fanOut(gpa: std.mem.Allocator, io: Io, m: *engine.Model, prefix: []const u32, n: usize, n_gen: usize, name: []const u8, out: *Io.Writer) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const alone = try arena.alloc(Writer, n);
    const shared = try arena.alloc(Writer, n);
    var busy: std.atomic.Value(usize) = .init(0);
    var prompts: f64 = 0;
    var needed = prefix.len;
    var total: usize = 0;
    for (alone, shared, 1..) |*a, *b, k| {
        var ids: std.ArrayList(u32) = .empty;
        try ids.appendSlice(arena, prefix);
        const text = try std.fmt.allocPrint(arena, "\n{d}. Agent {d}: look at the text above from point of view number {d} and answer in detail.", .{ k, k, k });
        while (ids.items.len < prefix.len + 80) try m.tok.encodeInto(arena, text, &ids);
        for ([_]*Writer{ a, b }) |w| w.* = .{ .m = m, .ids = ids, .toks = try arena.alloc(u32, n_gen), .tops = try arena.alloc(f32, n_gen), .busy = &busy, .mark = prefix.len };
        needed += ids.items.len - prefix.len;
        total += ids.items.len;
        try m.forget();
        prompts += try race(io, &busy, a[0..1]);
    }
    try m.forget();
    const together_ms = try race(io, &busy, shared);
    var evaluated: usize = 0;
    var same = true;
    for (alone, shared) |*a, *b| {
        evaluated += b.ids.items.len - b.reused;
        same = same and std.mem.eql(u32, a.toks, b.toks) and std.mem.eql(f32, a.tops, b.tops);
    }
    try out.print("{s}: {d} continuations of {d} tokens, prompts one by one {d:.1} ms ({d} tokens), fan-out {d:.1} ms ({d} tokens, {d:.2} times as fast), {s}\n", .{ std.fs.path.basename(name), n, prefix.len, prompts, total, together_ms, evaluated, prompts / together_ms, if (same) "identical" else "DIFFERENT" });
    try out.flush();
    if (!same) return error.Mismatch;
    if (evaluated > needed) return error.PrefixEvaluatedTwice;
}

/// Runs writers at the same time. Returns the milliseconds until all prompts were done.
fn race(io: Io, busy: *std.atomic.Value(usize), writers: []Writer) !f64 {
    var threads: [engine.MAX_STREAMS]std.Thread = undefined;
    const n = writers.len;
    busy.store(n, .release);
    const t0 = Io.Timestamp.now(io, .awake);
    for (threads[0..n], writers) |*t, *w| t.* = try std.Thread.spawn(.{}, Writer.run, .{w});
    while (busy.load(.acquire) > 0) std.Thread.yield() catch {};
    const ms = elapsed(io, t0);
    for (threads[0..n]) |t| t.join();
    for (writers) |*w| if (w.failed) |e| return e;
    return ms;
}

/// Compares the greedy continuation after a prompt evaluated token by token with that after batches, with and without
/// cooperative matrices. Follows the reference text, so all steps are comparable.
fn prefillParity(gpa: std.mem.Allocator, m: *engine.Model, ids: []const u32, n_gen: usize, name: []const u8, out: *Io.Writer) !void {
    const want = try gpa.alloc(u32, n_gen);
    defer gpa.free(want);
    const reference = try gpa.alloc(f32, n_gen * m.n_vocab);
    defer gpa.free(reference);
    const tiles = m.tiles;
    defer m.useTiles(tiles);
    const s = try m.open(&.{});
    defer s.close();
    for ([_]enum { single, full, tiled }{ .single, .full, .tiled }) |mode| {
        if (mode == .tiled and !tiles) continue;
        m.useTiles(mode == .tiled);
        try s.restart();
        if (mode == .single) {
            for (ids) |id| try s.eval(&.{id}, true);
        } else try s.eval(ids, true);
        var other: usize = 0;
        var margin: f32 = 0;
        var kl: f64 = 0;
        var worst: f64 = 0;
        for (want, 0..) |*w, i| {
            const got = s.logits();
            const ref = reference[i * m.n_vocab ..][0..m.n_vocab];
            const id = (try sampler.best(got)).id;
            if (mode == .single) {
                @memcpy(ref, got);
                w.* = id;
            } else {
                if (id != w.*) {
                    other += 1;
                    margin = @max(margin, ref[w.*] - ref[id]);
                }
                const d = divergence(ref, got);
                kl += d;
                worst = @max(worst, d);
            }
            try s.eval(&.{w.*}, true);
        }
        if (mode != .single) {
            try out.print("{s}, {d} tokens, {t} batches: {d} of {d} choices differ (largest margin {d:.3}), KL divergence {e:.2} mean, {e:.2} max\n", .{ std.fs.path.basename(name), ids.len, mode, other, n_gen, margin, kl / @as(f64, @floatFromInt(n_gen)), worst });
            try out.flush();
        }
    }
}

/// KL divergence of the distribution of logits `b` from that of `a`.
fn divergence(a: []const f32, b: []const f32) f64 {
    var sums: [2]f64 = @splat(0);
    var tops: [2]f32 = @splat(-std.math.inf(f32));
    for ([_][]const f32{ a, b }, &tops, &sums) |x, *top, *sum| {
        for (x) |v| top.* = @max(top.*, v);
        for (x) |v| sum.* += @exp(v - top.*);
    }
    var kl: f64 = 0;
    for (a, b) |x, y| {
        const p = @exp(x - tops[0]) / sums[0];
        if (p > 0) kl += p * ((x - tops[0]) - (y - tops[1]) + @log(sums[1] / sums[0]));
    }
    return kl;
}

fn elapsed(io: Io, since: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(since.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
}

pub fn parseStrength(v: []const u8) !f32 {
    return spindle.models.state_adapter.validStrength(try std.fmt.parseFloat(f32, v));
}

pub fn strengthAlone(out: *Io.Writer) !void {
    try out.writeAll("--state-strength needs --state-adapter\n");
    return error.InvalidArguments;
}

/// One adapter index, or two separated by a comma.
pub fn parseGpus(v: []const u8, out: *[2]usize) ![]const usize {
    const comma = std.mem.indexOfScalar(u8, v, ',') orelse {
        out[0] = try std.fmt.parseInt(usize, v, 10);
        return out[0..1];
    };
    out.* = .{ try std.fmt.parseInt(usize, v[0..comma], 10), try std.fmt.parseInt(usize, v[comma + 1 ..], 10) };
    return out;
}

/// Architecture of the model whose first shard is at `path`.
pub fn archOf(gpa: std.mem.Allocator, io: Io, path: []const u8) !spindle.models.spec.Arch {
    var files = try spindle.format.shards.Shards.open(gpa, io, path);
    defer files.close();
    return spindle.models.spec.detectArch(&files.headers[0]);
}

fn denseRun(gpa: std.mem.Allocator, io: Io, m: *dense.Model, prompt: ?[]const u8, files: []const []const u8, n_gen: usize, out: *Io.Writer) !void {
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    if (files.len > 0) {
        try denseFile(gpa, io, m, files[0], &ids);
    } else try m.encode(gpa, prompt orelse return error.InvalidArguments, &ids);
    if (ids.items.len == 0) return error.InvalidArguments;
    try m.engine.eval(ids.items, true);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    for (0..n_gen) |i| {
        const id = (try sampler.best(m.engine.logits())).id;
        if (m.ends(id)) break;
        bytes.clearRetainingCapacity();
        try m.tok.appendBytes(gpa, id, &bytes);
        try out.writeAll(bytes.items);
        try out.flush();
        if (i + 1 < n_gen) try m.engine.eval(&.{id}, true);
    }
    try out.writeAll("\n");
}

fn denseFile(gpa: std.mem.Allocator, io: Io, m: *const dense.Model, path: []const u8, ids: *std.ArrayList(u32)) !void {
    const text = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20));
    defer gpa.free(text);
    try m.encode(gpa, text, ids);
}

fn denseBench(gpa: std.mem.Allocator, io: Io, m: *dense.Model, sizes: []const usize, files: []const []const u8, n_gen: usize, reps: usize, out: *Io.Writer) !void {
    const e = m.engine;
    var prng = std.Random.DefaultPrng.init(42);
    const toks = try gpa.alloc(u32, e.opts.context);
    defer gpa.free(toks);
    for (toks) |*t| t.* = prng.random().uintLessThan(u32, e.n_vocab);
    // Records the decode buffer and compiles its shaders.
    try e.eval(toks[0..1], true);
    for (sizes) |n| {
        if (n == 0 or n + reps * n_gen > toks.len) return error.InvalidArguments;
        e.restart();
        try e.eval(toks[0..n], true);
        for (0..reps) |r| {
            e.restart();
            const t0 = Io.Timestamp.now(io, .awake);
            try e.eval(toks[0..n], true);
            const ms = elapsed(io, t0);
            try out.print("pp{d} run {d}: {d:.1} ms, {d:.1} tok/s\n", .{ n, r + 1, ms, @as(f64, @floatFromInt(n)) * 1000 / ms });
            try out.flush();
        }
        for (0..reps) |r| {
            const t0 = Io.Timestamp.now(io, .awake);
            for (0..n_gen) |_| try e.eval(&.{(try sampler.best(e.logits())).id}, true);
            const ms = elapsed(io, t0);
            try out.print("tg{d} at {d} run {d}: {d:.1} ms, {d:.1} tok/s\n", .{ n_gen, e.position() - n_gen, r + 1, ms, @as(f64, @floatFromInt(n_gen)) * 1000 / ms });
            try out.flush();
        }
    }
    for (files) |f| try denseParity(gpa, io, m, f, n_gen, out);
}

/// Continues a text greedily after evaluating it in batches, and compares that with evaluation token by token.
fn denseParity(gpa: std.mem.Allocator, io: Io, m: *dense.Model, path: []const u8, n_gen: usize, out: *Io.Writer) !void {
    const e = m.engine;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try denseFile(gpa, io, m, path, &ids);
    if (ids.items.len == 0) return error.InvalidArguments;
    const want = try gpa.alloc(u32, n_gen);
    defer gpa.free(want);
    const tops = try gpa.alloc(f32, n_gen);
    defer gpa.free(tops);
    var ms: [2]f64 = undefined;
    var other: usize = 0;
    var drift: f32 = 0;
    for (&ms, 0..) |*t, pass| {
        e.restart();
        const t0 = Io.Timestamp.now(io, .awake);
        if (pass == 0) try e.eval(ids.items, true) else for (ids.items) |id| try e.eval(&.{id}, true);
        t.* = elapsed(io, t0);
        for (want, tops) |*w, *top| {
            const best = try sampler.best(e.logits());
            if (pass == 0) {
                w.* = best.id;
                top.* = best.logit;
            } else {
                other += @intFromBool(best.id != w.*);
                drift = @max(drift, @abs(best.logit - top.*));
            }
            try e.eval(&.{w.*}, true);
        }
    }
    const n = @as(f64, @floatFromInt(ids.items.len)) * 1000;
    try out.print("{s}: {d} tokens, {d:.1} tok/s in batches, {d:.1} one by one; {d} of {d} choices differ, logit drift {d:.5}\n", .{ std.fs.path.basename(path), ids.items.len, n / ms[0], n / ms[1], other, n_gen, drift });
    try out.flush();
}
