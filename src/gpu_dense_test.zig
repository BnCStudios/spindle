//! Compares the dense engine with a scalar CPU implementation, on small models with random weights: prompt batches and
//! single tokens, rings that wrap around, every kind of panel, on one GPU and divided between two.
const std = @import("std");
const spindle = @import("spindle");
const dense = spindle.models.dense_swa;
const pack = spindle.format.quant_pack;
const quant = spindle.format.quant;
const Type = spindle.format.gguf.GgmlType;
const Spec = spindle.models.spec.DenseSwaSpec;
const Allocator = std.mem.Allocator;

const DIM = 128;

const Weights = struct { rows: usize, cols: usize, x: []f32 };

const Case = struct {
    name: []const u8,
    spec: Spec,
    windowed: []const bool,
    n_vocab: u32,
    context: u32,
    /// Of the matrices in turn.
    types: []const Type,
    /// Tokens of successive evaluations.
    runs: []const usize,
    group: u32 = 4,
};

const Small = struct {
    arena: Allocator,
    r: std.Random,
    c: *const Case,
    tensors: std.ArrayList(dense.Source.Tensor) = .empty,
    weights: std.StringHashMapUnmanaged(Weights) = .empty,
    /// Keys and values of all positions, per block.
    keys: []std.ArrayList(f32),
    values: []std.ArrayList(f32),
    turned: usize = 0,

    fn add(s: *Small, name: []const u8, ty: Type, cols: usize, rows: usize) !void {
        const raw = try s.arena.alloc(u8, pack.nativeBytes(ty, cols) * rows);
        pack.randomBlocks(ty, s.r, raw);
        const x = try s.arena.alloc(f32, rows * cols);
        if (rows == 1) { // a norm
            for (x) |*v| v.* = 0.5 + s.r.float(f32);
            @memcpy(raw, std.mem.sliceAsBytes(x));
        } else try quant.dequantRow(ty, raw, x);
        var info = spindle.format.gguf.TensorInfo{ .name_len = @intCast(name.len), .n_dims = if (rows == 1) 1 else 2, .ggml_type = ty };
        @memcpy(info.name_buf[0..name.len], name);
        info.dims[0] = cols;
        info.dims[1] = rows;
        try s.tensors.append(s.arena, .{ .info = info, .bytes = raw });
        try s.weights.put(s.arena, try s.arena.dupe(u8, name), .{ .rows = rows, .cols = cols, .x = x });
    }

    fn init(arena: Allocator, r: std.Random, c: *const Case) !Small {
        const sp = &c.spec;
        var s = Small{ .arena = arena, .r = r, .c = c, .keys = try arena.alloc(std.ArrayList(f32), sp.block_count), .values = try arena.alloc(std.ArrayList(f32), sp.block_count) };
        @memset(s.keys, .empty);
        @memset(s.values, .empty);
        var next: usize = 0;
        const Names = struct { name: []const u8, cols: u32, rows: u32 };
        const heads = sp.n_head * DIM;
        const kv = sp.n_head_kv * DIM;
        const e = sp.n_embd;
        for (0..sp.block_count) |b| for ([_]Names{
            .{ .name = "attn_norm", .cols = e, .rows = 1 },           .{ .name = "attn_q", .cols = e, .rows = heads },
            .{ .name = "attn_k", .cols = e, .rows = kv },             .{ .name = "attn_v", .cols = e, .rows = kv },
            .{ .name = "attn_gate", .cols = e, .rows = heads },       .{ .name = "attn_q_norm", .cols = DIM, .rows = 1 },
            .{ .name = "attn_k_norm", .cols = DIM, .rows = 1 },       .{ .name = "attn_output", .cols = heads, .rows = e },
            .{ .name = "post_attention_norm", .cols = e, .rows = 1 }, .{ .name = "ffn_norm", .cols = e, .rows = 1 },
            .{ .name = "ffn_gate", .cols = e, .rows = sp.n_ff },      .{ .name = "ffn_up", .cols = e, .rows = sp.n_ff },
            .{ .name = "ffn_down", .cols = sp.n_ff, .rows = e },      .{ .name = "post_ffw_norm", .cols = e, .rows = 1 },
        }) |n| {
            var buf: [64]u8 = undefined;
            try s.add(try std.fmt.bufPrint(&buf, "blk.{d}.{s}.weight", .{ b, n.name }), if (n.rows == 1) .f32 else c.types[next % c.types.len], n.cols, n.rows);
            if (n.rows > 1) next += 1;
        };
        try s.add("token_embd.weight", .bf16, e, c.n_vocab);
        try s.add("output_norm.weight", .f32, e, 1);
        try s.add("output.weight", .f16, e, c.n_vocab);
        return s;
    }

    fn times(s: *Small, block: ?usize, name: []const u8, x: []const f32) ![]f32 {
        const m = try s.get(block, name);
        const out = try s.arena.alloc(f32, m.rows);
        for (out, 0..) |*o, i| o.* = dot(m.x[i * m.cols ..][0..m.cols], x);
        return out;
    }

    fn get(s: *Small, block: ?usize, name: []const u8) !Weights {
        var buf: [64]u8 = undefined;
        return s.weights.get(if (block) |b| try std.fmt.bufPrint(&buf, "blk.{d}.{s}.weight", .{ b, name }) else name) orelse error.MissingTensor;
    }

    fn norm(s: *Small, block: ?usize, name: []const u8, x: []f32, eps: f64) !void {
        const w = (try s.get(block, name)).x;
        const scale = rms(x, eps);
        for (x, w) |*v, g| v.* = v.* * scale * g;
    }

    /// Evaluates the next token and returns its logits.
    fn step(s: *Small, tok: u32) ![]f32 {
        const sp = &s.c.spec;
        const e: usize = sp.n_embd;
        const pos = s.turned;
        s.turned += 1;
        const res = try s.arena.dupe(f32, (try s.get(null, "token_embd.weight")).x[tok * e ..][0..e]);
        const scale = rms(res, sp.rms_eps);
        for (res) |*v| v.* *= scale;
        for (s.c.windowed, 0..) |windowed, b| {
            const x = try s.arena.dupe(f32, res);
            try s.norm(b, "attn_norm", x, sp.rms_eps);
            const q = try s.times(b, "attn_q", x);
            const k = try s.times(b, "attn_k", x);
            const v = try s.times(b, "attn_v", x);
            const gate = try s.times(b, "attn_gate", x);
            for ([_][]f32{ q, k }, [_][]const u8{ "attn_q_norm", "attn_k_norm" }) |y, name| {
                var h: usize = 0;
                while (h < y.len) : (h += DIM) {
                    try s.norm(b, name, y[h..][0..DIM], sp.rms_eps);
                    if (windowed) turn(y[h..][0..DIM], pos, sp);
                }
            }
            for ([_][]f32{ k, v }, [_]*std.ArrayList(f32){ &s.keys[b], &s.values[b] }) |y, list| for (y) |z| try list.append(s.arena, @as(f16, @floatCast(z)));
            const first = if (windowed) pos + 1 -| sp.sliding_window else 0;
            const per = sp.n_head / sp.n_head_kv;
            const weight = try s.arena.alloc(f64, pos + 1);
            for (0..sp.n_head) |h| {
                const at = h / per * DIM;
                var top: f64 = -std.math.inf(f64);
                for (first..pos + 1) |p| {
                    weight[p] = dot(q[h * DIM ..][0..DIM], s.keys[b].items[p * k.len + at ..][0..DIM]) / @sqrt(128.0);
                    top = @max(top, weight[p]);
                }
                var sum: f64 = 0;
                var out: [DIM]f64 = @splat(0);
                for (first..pos + 1) |p| {
                    const f = @exp(weight[p] - top);
                    sum += f;
                    for (&out, s.values[b].items[p * v.len + at ..][0..DIM]) |*o, z| o.* += f * z;
                }
                for (q[h * DIM ..][0..DIM], gate[h * DIM ..][0..DIM], out) |*o, g, z| o.* = @floatCast(z / sum / (1 + @exp(-@as(f64, g))));
            }
            const a = try s.times(b, "attn_output", q);
            try s.norm(b, "post_attention_norm", a, 1e-8);
            for (res, a) |*r, z| r.* += z;
            @memcpy(x, res);
            try s.norm(b, "ffn_norm", x, sp.rms_eps);
            const g = try s.times(b, "ffn_gate", x);
            for (g, try s.times(b, "ffn_up", x)) |*o, u| o.* = o.* / (1 + @exp(-o.*)) * u;
            const f = try s.times(b, "ffn_down", g);
            try s.norm(b, "post_ffw_norm", f, 1e-8);
            for (res, f) |*r, z| r.* += z;
        }
        try s.norm(null, "output_norm.weight", res, sp.rms_eps);
        const out = try s.times(null, "output.weight", res);
        const cap = sp.final_logit_softcapping;
        for (out) |*o| o.* = @floatCast(cap * std.math.tanh(o.* * sp.logit_scale / cap));
        return out;
    }
};

fn dot(a: []const f32, b: []const f32) f32 {
    const V = @Vector(16, f32);
    var sum: V = @splat(0);
    var i: usize = 0;
    while (i < a.len) : (i += 16) sum += @as(V, a[i..][0..16].*) * @as(V, b[i..][0..16].*);
    return @reduce(.Add, sum);
}

fn rms(x: []const f32, eps: f64) f32 {
    var sum: f64 = 0;
    for (x) |v| sum += @as(f64, v) * v;
    return @floatCast(1 / @sqrt(sum / @as(f64, @floatFromInt(x.len)) + eps));
}

fn turn(x: *[DIM]f32, pos: usize, sp: *const Spec) void {
    for (0..sp.rope_dim / 2) |i| {
        const a = @as(f64, @floatFromInt(pos)) / std.math.pow(f64, sp.rope_freq_base_swa, 2 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(sp.rope_dim)));
        const u: f64 = x[2 * i];
        const v: f64 = x[2 * i + 1];
        x[2 * i] = @floatCast(u * @cos(a) - v * @sin(a));
        x[2 * i + 1] = @floatCast(u * @sin(a) + v * @cos(a));
    }
}

fn shape(blocks: u32, embd: u32, ff: u32, heads: u32, window: u32) Spec {
    return .{
        .block_count = blocks,
        .context_length = 4096,
        .n_embd = embd,
        .n_ff = ff,
        .n_head = heads,
        .n_head_kv = 2,
        .head_dim_k = DIM,
        .head_dim_v = DIM,
        .rope_freq_base = 10000,
        .rms_eps = 1e-5,
        .logit_scale = 0.5,
        .final_logit_softcapping = 20,
        .sliding_window = window,
        .swa_layers = 0,
        .global_layers = 0,
        .rope_dim = DIM,
        .rope_freq_base_swa = 10000,
    };
}

pub fn run(gpa: Allocator, io: std.Io, out: *std.Io.Writer, index: usize) !void {
    // Software drivers take minutes to compile wide products of several tokens.
    const small = blk: {
        var gpu = try spindle.vk.tp.Gpu.init(gpa, index);
        defer gpu.deinit();
        break :blk gpu.ctx.subgroup_size < 16;
    };
    const cases = [_]Case{
        .{
            .name = "narrow",
            .spec = shape(3, 512, 768, 4, 70),
            .windowed = &.{ true, false, true },
            .n_vocab = 301,
            .context = 512,
            .types = &.{ .q4_k, .q8_0, .bf16, .f16, .iq4_xs, .q6_k, .q3_k, .q2_k },
            // The rings have 197 places. The last tokens see more than one chunk of the global cache.
            .runs = &.{ 200, 1, 1, 90, 1, 1, 3 },
        },
        .{
            .name = "wide",
            .spec = shape(2, 2304, 2560, 32, 4),
            .windowed = &.{ true, false },
            .n_vocab = 64,
            .context = 300,
            .types = &.{.q4_k},
            .runs = &.{ 5, 1, 1 },
            .group = if (small) 1 else 4,
        },
    };
    for (&cases) |*c| {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var prng = std.Random.DefaultPrng.init(7);
        var s = try Small.init(arena, prng.random(), c);
        var total: usize = 0;
        for (c.runs) |n| total += n;
        const toks = try arena.alloc(u32, total);
        for (toks) |*t| t.* = prng.random().uintLessThan(u32, c.n_vocab);
        const want = try arena.alloc([]f32, total);
        for (toks, want) |t, *w| w.* = try s.step(t);
        for ([_][]const usize{ &.{index}, &.{ index, index } }) |gpus| {
            const e = try dense.Engine.init(gpa, io, .{ .memory = s.tensors.items }, c.spec, c.windowed, c.n_vocab, .{ .gpus = gpus, .context = c.context, .group = c.group });
            defer e.deinit();
            try checkFootprint(arena, &s, c, e);
            var worst: f32 = 0;
            for (0..2) |_| { // the second time, with old values in the caches
                e.restart();
                var at: usize = 0;
                for (c.runs) |n| {
                    try e.eval(toks[at..][0..n], true);
                    at += n;
                    worst = @max(worst, spindle.compare(e.logits(), want[at - 1], 5e-3, 5e-3) catch |err| {
                        const got = e.logits();
                        std.debug.print("  {s}, after {d} tokens on {d} GPUs: got {any} want {any}\n", .{ c.name, at, gpus.len, got[0..4], want[at - 1][0..4] });
                        return err;
                    });
                }
            }
            const long = try arena.alloc(u32, c.context);
            @memset(long, 0);
            if (e.eval(long, false)) |_| return error.MissingRejection else |err| if (err != error.ContextFull) return err;
            try out.print("PASS dense engine, {s}, divided by {d}: max_abs_err={e:.3}\n", .{ c.name, gpus.len, worst });
            try out.flush();
        }
    }
}

/// The memory that `spindle fit` predicts from headers is what the engine has allocated.
fn checkFootprint(arena: Allocator, s: *const Small, c: *const Case, e: *const dense.Engine) !void {
    const footprint = spindle.models.footprint;
    const h = try arena.alloc(spindle.format.gguf.Header, 1);
    h[0].tensor_len = s.tensors.items.len;
    for (s.tensors.items, h[0].tensors[0..h[0].tensor_len]) |t, *to| to.* = t.info;
    var fault: []const u8 = "";
    const m = try footprint.describeDense(arena, .{ .headers = h, .meta = &.{} }, c.spec, c.windowed, c.n_vocab, &fault);
    const u = try m.usage(arena, .{ .n_gpu = @intCast(e.n_gpu), .context = c.context });
    for (e.gpus[0..e.n_gpu], u.device[0..e.n_gpu]) |*g, want| if (g.vram_used != want) {
        std.debug.print("{s}: {d} bytes allocated, {d} predicted\n", .{ c.name, g.vram_used, want });
        return error.FootprintMismatch;
    };
}
