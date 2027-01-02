//! `spindle bench` measures prompt processing and generation; `spindle run` continues a raw prompt greedily.
const std = @import("std");
const spindle = @import("spindle");
const engine = spindle.models.deltanet_moe;
const dense = spindle.models.dense_swa;
const vram_budget = spindle.models.vram_budget;
const sampler = spindle.text.sampler;
const Io = std.Io;

pub fn main(gpa: std.mem.Allocator, io: Io, out: *Io.Writer, bench: bool, args: []const []const u8) !void {
    var opts = engine.Options{ .checkpoints = 2, .sequences = 1 };
    var ctx_req: vram_budget.ContextRequest = .{ .fixed = opts.context };
    var estimate_only = false;
    var path: ?[]const u8 = null;
    var prompt: ?[]const u8 = null;
    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);
    var n_gen: usize = 128;
    var reps: usize = 3;
    var verify = false;
    var parity = false;
    var parallel = false;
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
        for ([_][]const u8{ "--profile", "--verify", "--parallel", "--parity", "--blocks", "--draft", "--lookup", "--matrices", "--vram-mb" }) |x| if (std.mem.eql(u8, a, x)) {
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
        if (std.mem.eql(u8, a, "--estimate-memory")) {
            estimate_only = true;
            continue;
        }
        if (i + 1 >= args.len) return error.InvalidArguments;
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--gpus") or std.mem.eql(u8, a, "--device")) {
            gpus = try parseGpus(v, &ids);
            if (gpus.?.len != 1 and a[2] == 'd') return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--vram-mb") or std.mem.eql(u8, a, "--vram-budget")) {
            opts.vram_mb = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--ctx")) {
            ctx_req = try vram_budget.parseContextArg(v);
            if (ctx_req == .fixed) opts.context = ctx_req.fixed;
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
    if (gpus) |x| opts.gpus = x;
    if (estimate_only) {
        const p = try planFromFile(gpa, io, file, opts, ctx_req);
        try p.formatReport(out);
        try out.flush();
        if (!p.fits) return error.InsufficientDeviceMemory;
        return;
    }
    if (ctx_req == .auto) {
        const p = try planFromFile(gpa, io, file, opts, .auto);
        if (!p.fits) {
            try p.formatReport(out);
            try out.flush();
            return error.InsufficientDeviceMemory;
        }
        opts.context = p.recommended_ctx;
        try out.print("auto-context: {d} tokens (usable {d} MiB, reserve {d} MiB)\n", .{
            p.recommended_ctx,
            vram_budget.toMiB(p.usable_bytes),
            vram_budget.toMiB(p.reserve_bytes),
        });
        if (p.draft_auto_disabled and opts.draft > 0) {
            try out.print("auto-disabled speculative draft head: planned context {d} > {d} tokens\n", .{
                p.recommended_ctx,
                vram_budget.DRAFT_MAX_CONTEXT,
            });
            opts.draft = 0;
        }
        try out.flush();
    }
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
    if (parallel) {
        if (!bench or files.items.len == 0 or files.items.len > engine.MAX_STREAMS) return error.InvalidArguments;
        opts.sequences = @intCast(files.items.len);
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
        for (0..n_gen) |_| {
            const id = (try sampler.best(s.logits())).id;
            if (id == m.tok.eos_token_id) break;
            bytes.clearRetainingCapacity();
            try m.tok.appendBytes(gpa, id, &bytes);
            try out.writeAll(bytes.items);
            try out.flush();
            try s.advance(id);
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
    if (files.items.len > 0 and !parity) try m.timeBatches(out);
    if (parallel) return together(gpa, io, m, files.items, n_gen, out);
    for (files.items) |f| {
        var text = try encodeFile(gpa, io, m, f);
        defer text.deinit(gpa);
        if (parity) try prefillParity(gpa, m, text.items, n_gen, f, out) else try compare(gpa, io, m, text.items, n_gen, f, out);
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
            const s = try w.m.open(&.{});
            errdefer s.close();
            try s.eval(w.ids.items, true);
            break :blk s;
        };
        defer s.close();
        while (w.busy.load(.acquire) > 0) std.Thread.yield() catch {};
        for (w.toks, w.tops) |*t, *top| {
            const best = try sampler.best(s.logits());
            t.* = best.id;
            top.* = best.logit;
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

/// Computes a dry-run VRAM budget plan from GGUF headers without loading weights
/// or allocating GPU memory.
pub fn planFromFile(
    gpa: std.mem.Allocator,
    io: Io,
    path: []const u8,
    opts: engine.Options,
    ctx_req: vram_budget.ContextRequest,
) !vram_budget.Plan {
    var files = try spindle.format.shards.Shards.open(gpa, io, path);
    defer files.close();
    const header = &files.headers[0];
    const arch = spindle.models.spec.detectArch(header);

    var budget_bytes: u64 = 0;
    var budget_source: vram_budget.BudgetSource = .unknown;
    if (opts.vram_mb) |mb| {
        budget_bytes = @as(u64, mb) * vram_budget.MiB;
        budget_source = .flag;
    } else {
        var devs: [spindle.vk.loader.MAX_DEVICES]spindle.vk.loader.DeviceInfo = undefined;
        const n = spindle.vk.loader.probeDevices(&devs) catch return error.NoVulkanDevice;
        if (n == 0) return error.NoVulkanDevice;
        const idx = if (opts.gpus.len > 0 and opts.gpus[0] < n) opts.gpus[0] else 0;
        budget_bytes = devs[idx].vram_mib * vram_budget.MiB;
        budget_source = .detected_device;
    }

    switch (arch) {
        .dense_swa => {
            const sp = spindle.models.spec.DenseSwaSpec.fromHeader(header) orelse return error.UnsupportedArchitecture;
            var weights: u64 = 0;
            for (files.headers) |*h| {
                for (h.tensors[0..h.tensor_len]) |*t| {
                    weights +|= (try t.byteSize()) orelse 0;
                }
            }
            const kv_per_tok_layer = 2 * @as(u64, sp.n_head_kv) * @as(u64, sp.head_dim_k) * 2;
            const kv_per_tok = @as(u64, sp.global_layers) * kv_per_tok_layer;
            const ring = @as(u64, sp.sliding_window) + dense.MAX_BATCH - 1;
            const fixed_kv = @as(u64, sp.swa_layers) * kv_per_tok_layer * ring;
            const workspace = @as(u64, dense.MAX_BATCH) * 4 * (3 * @as(u64, sp.n_embd) + 3 * @as(u64, sp.n_head) * 128 + 2 * @as(u64, sp.n_head_kv) * 128 + 2 * @as(u64, sp.n_ff));
            return vram_budget.plan(.{
                .vram_bytes = budget_bytes,
                .budget_source = budget_source,
                .weights_bytes = weights,
                .workspace_bytes = workspace,
                .fixed_kv_bytes = fixed_kv,
                .kv_bytes_per_token = kv_per_tok,
                .sequences = 1,
                .ctx_request = ctx_req,
                .min_ctx = 64,
                .max_ctx = sp.context_length,
                .block_size = 64,
            });
        },
        .deltanet_moe => {
            const sp = spindle.models.spec.DeltaNetMoeSpec.fromHeader(header) orelse return error.UnsupportedArchitecture;
            const trunk = @min(opts.blocks orelse sp.trunkBlocks(), sp.trunkBlocks());
            var attn_layers: u64 = 0;
            var rec_layers: u64 = 0;
            for (0..trunk) |i| {
                if ((i + 1) % sp.full_attention_interval != 0) rec_layers += 1 else attn_layers += 1;
            }
            var weights: u64 = 0;
            var draft_weights: u64 = 0;
            for (files.headers) |*h| {
                for (h.tensors[0..h.tensor_len]) |*t| {
                    const name = t.name();
                    // Host-resident tables stay out of GPU budget.
                    if (std.mem.eql(u8, name, "token_embd.weight") or std.mem.eql(u8, name, "per_layer_token_embd.weight")) continue;
                    // Routed experts spill to host memory as needed; only non-expert weights are hard-fixed.
                    if (std.mem.indexOf(u8, name, "_exps.weight") != null) continue;
                    const sz = (try t.byteSize()) orelse 0;
                    if (std.mem.startsWith(u8, name, "nextn.") or std.mem.startsWith(u8, name, "blk.")) {
                        var is_draft = std.mem.startsWith(u8, name, "nextn.");
                        if (!is_draft and std.mem.startsWith(u8, name, "blk.")) {
                            const rest = name[4..];
                            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse rest.len;
                            if (std.fmt.parseInt(u32, rest[0..dot], 10)) |blk_idx| {
                                if (blk_idx >= trunk) is_draft = true;
                            } else |_| {}
                        }
                        if (is_draft) {
                            draft_weights +|= sz;
                        } else {
                            weights +|= sz;
                        }
                    } else {
                        weights +|= sz;
                    }
                }
            }
            const seqs: u32 = @max(1, opts.sequences);
            const kv_per_tok = 2 * attn_layers * (512 + 512 + 512 / spindle.kernels.sparse_attn.BLOCK);
            const tail_per_rank = attn_layers * spindle.kernels.sparse_attn.TAIL * 128 * 4;
            const fixed_kv = 2 * tail_per_rank * seqs;
            const rope_per_tok: u64 = 64 * 4;
            // Recurrent state size per version (rank 0 + rank 1).
            const hk: u64 = 8;
            const per_rec_bytes = std.mem.alignForward(u64, hk * 2 * 128 * 128 * 4, 256) + std.mem.alignForward(u64, 3 * hk * 512 * 4, 256);
            const version_bytes = rec_layers * per_rec_bytes + std.mem.alignForward(u64, spindle.kernels.ngram_gate.HISTORY * 4 * 2048 * 4, 256);
            const slots: u64 = 8 + @as(u64, @min(seqs, engine.MAX_STREAMS)) - 1;
            const recurrent_state = 2 * slots * version_bytes;
            const ckpt_bytes = 2 * @as(u64, opts.checkpoints) * (version_bytes + tail_per_rank + 4 * 2048 * 4);
            // Fixed per-batch workspace scratch estimate for MAX_BATCH = 1024.
            const workspace: u64 = 160 * vram_budget.MiB;
            return vram_budget.plan(.{
                .vram_bytes = budget_bytes,
                .budget_source = budget_source,
                .weights_bytes = weights,
                .draft_bytes = draft_weights,
                .draft_requested = sp.extra_blocks == 1 and opts.blocks == null and opts.draft > 0,
                .workspace_bytes = workspace,
                .checkpoint_bytes = ckpt_bytes,
                .recurrent_state_bytes = recurrent_state,
                .fixed_kv_bytes = fixed_kv,
                .kv_bytes_per_token = kv_per_tok,
                .rope_bytes_per_token = rope_per_tok,
                .sequences = seqs,
                .ctx_request = ctx_req,
                .min_ctx = engine.MAX_BATCH,
                .max_ctx = sp.context_length,
                .block_size = spindle.kernels.sparse_attn.BLOCK,
            });
        },
        else => return error.UnsupportedArchitecture,
    }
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
