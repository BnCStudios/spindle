//! Runtime for dense transformers whose blocks attend either to a sliding window, with rotary positions, or to the whole
//! text, without positions. Runs on one GPU or on two (`TP=2`).
//!
//! On two GPUs, key heads with their query heads, hidden units and output rows are divided. The residual stream is on
//! both, so the outputs of attention and of the feed-forward part are reduced: two reductions per block.
//!
//! Matrices are stored as panels of 2048 and 256 columns, which are what the packed kernels multiply. Their products are
//! added by `window_attn.sum_panels`.
//!
//! A block with a sliding window keeps `window + MAX_BATCH - 1` positions in a ring, other blocks `Options.context`.
//!
//! Command buffers are recorded once per batch shape: positions, rotations and embeddings come from an input buffer that
//! the CPU fills, so the decode buffer is resubmitted unchanged for every token.
const std = @import("std");
const gguf = @import("../format/gguf.zig");
const pack = @import("../format/quant_pack.zig");
const quant = @import("../format/quant.zig");
const shards = @import("../format/shards.zig");
const bpe = @import("../text/bpe.zig");
const spec = @import("spec.zig");
const tp = @import("../vk/tp.zig");
const shaders = @import("../shaders.zig");
const mm = @import("../kernels/packed_matmul.zig");
const wa = @import("../kernels/window_attn.zig");
const Allocator = std.mem.Allocator;
const Type = gguf.GgmlType;
const Span = tp.Span;
const Io = std.Io;
const bytesOf = std.mem.asBytes;

pub const MAX_BATCH = 128;
const DIM = wa.HEAD_DIM;
pub const WIDE = 2048;
pub const NARROW = 256;
/// Of the norms after attention and the feed-forward part.
const POST_EPS: f32 = 1e-8;
const MAX_PARTS = 32;

pub const Options = struct {
    /// One or two adapters. The same one twice only makes sense for tests.
    gpus: []const usize = &.{0},
    /// Most positions of a text.
    context: u32 = 16384,
    loaders: usize = 6,
    /// How two GPUs wait for each other (see `tp.Sync`).
    sync: tp.Sync = .submit,
    /// Tokens that a workgroup of a matrix product multiplies at once in prompts.
    group: u32 = 4,
};

/// Where weights come from.
pub const Source = union(enum) {
    files: *const shards.Shards,
    memory: []const Tensor,

    pub const Tensor = struct { info: gguf.TensorInfo, bytes: []const u8 };

    fn expect(s: Source, name: []const u8, dims: []const u64) !shards.Located {
        switch (s) {
            .files => |f| return f.expect(name, dims),
            .memory => |list| for (list, 0..) |*t, i| if (std.mem.eql(u8, t.info.name(), name)) {
                for (t.info.dims, 0..) |d, k| if (d != (if (k < dims.len) dims[k] else 1)) return error.UnsupportedShape;
                return .{ .shard = i, .info = &t.info, .offset = 0, .bytes = t.bytes.len };
            },
        }
        return error.MissingTensor;
    }

    fn read(s: Source, t: shards.Located, off: u64, out: []u8) !void {
        switch (s) {
            .files => |f| try f.read(t, off, out),
            .memory => |list| @memcpy(out, list[t.shard].bytes[@intCast(off)..][0..out.len]),
        }
    }
};

/// Equally wide panels, one after the other.
const Panels = struct { n: u32 = 0, data: Span = .{}, head: Span = .{} };
const Matrix = struct { ty: Type = .f32, rows: u32 = 0, cols: u32 = 0, wide: Panels = .{}, narrow: Panels = .{} };

const Block = struct {
    windowed: bool,
    slots: u32,
    norm: Span = .{},
    query: Matrix = .{},
    key: Matrix = .{},
    value: Matrix = .{},
    gate: Matrix = .{},
    query_norm: Span = .{},
    key_norm: Span = .{},
    out: Matrix = .{},
    out_norm: Span = .{},
    ff_norm: Span = .{},
    ff_gate: Matrix = .{},
    ff_up: Matrix = .{},
    ff_down: Matrix = .{},
    ff_out_norm: Span = .{},
    keys: Span = .{},
    values: Span = .{},
};

/// Buffers for a batch of `MAX_BATCH` tokens.
const Work = struct {
    pos: Span,
    turn: Span,
    /// The residual stream, its normalised copy, and what a block adds to it.
    res: Span,
    x: Span,
    out: Span,
    query: Span,
    key: Span,
    value: Span,
    gate: Span,
    attended: Span,
    parts: Span,
    hidden: Span,
    up: Span,
    /// Products of the single panels.
    panels: Span,
};

const Fixed = struct { norm: tp.Pipeline, add: tp.Pipeline, swiglu: tp.Pipeline, turn: tp.Pipeline, keep: tp.Pipeline, attend: tp.Pipeline, join: tp.Pipeline, sum: tp.Pipeline };

const Rank = struct {
    blocks: []Block,
    norm: Span = .{},
    output: Matrix = .{},
    work: Work = undefined,
    pipes: Fixed = undefined,
    products: std.ArrayList(struct { o: mm.Options, p: *tp.Pipeline }) = .empty,
    input: Span = undefined,
    logits: Span = undefined,
};

const Shape = struct { n: u32, logits: bool };
const Recording = struct { cmd: [2]tp.Cmd = undefined, shape: ?Shape = null, ops: u32 = 0 };

const NormPush = extern struct { rows: u32, width: u32, eps: f32 };

/// Evaluates tokens of one text.
pub const Engine = struct {
    gpa: Allocator,
    io: Io,
    arena: std.heap.ArenaAllocator,
    spec: spec.DenseSwaSpec,
    source: Source,
    opts: Options,
    n_vocab: u32,
    /// GPUs in use: the first ones of `gpus`, `ranks` and `Recording.cmd`.
    n_gpu: usize,
    gpus: [2]tp.Gpu,
    ranks: [2]Rank,
    ar: ?tp.AllReduce = null,
    input: tp.HostMem,
    host_logits: tp.HostMem,
    embeddings: shards.Located,
    /// Decode, full prompt batch, and the most recent other shape.
    recordings: [3]Recording = @splat(.{}),
    /// Tokens evaluated.
    seen: u32 = 0,
    /// A batch failed, so the caches may lack positions.
    broken: bool = false,

    // Layout of the input buffer.
    const TURN_AT = 4 * MAX_BATCH;
    const EMB_AT = TURN_AT + MAX_BATCH * DIM * 4;

    /// What the kernels can handle on `n_gpu` GPUs.
    pub fn checkShape(sp: *const spec.DenseSwaSpec, n_windowed: usize, n_vocab: u32, n_gpu: usize) error{UnsupportedShape}!void {
        const g: u32 = @intCast(n_gpu);
        const per_key = sp.n_head / sp.n_head_kv;
        // The upper limits keep a full batch within 65535 workgroups.
        if (sp.head_dim_k != DIM or sp.head_dim_v != DIM or sp.rope_dim % 2 != 0 or sp.rope_dim > DIM or sp.n_head_kv % g != 0 or
            wa.grouped(per_key) == null or sp.n_head / g * DIM % NARROW != 0 or sp.n_head > 256 or
            sp.n_embd == 0 or sp.n_embd % NARROW != 0 or sp.n_embd >= 1 << 15 or sp.n_ff % NARROW != 0 or sp.n_ff < g * NARROW or sp.n_ff >= 1 << 15 or
            sp.block_count == 0 or n_windowed != sp.block_count or sp.sliding_window == 0 or n_vocab < 2) return error.UnsupportedShape;
    }

    /// `windowed` tells which blocks have a sliding window. `source` must outlive the engine.
    pub fn init(gpa: Allocator, io: Io, source: Source, sp: spec.DenseSwaSpec, windowed: []const bool, n_vocab: u32, opts: Options) !*Engine {
        const n_gpu = opts.gpus.len;
        if (n_gpu != 1 and n_gpu != 2) return error.InvalidArguments;
        // Events cannot pass between submissions to the same adapter.
        if (n_gpu == 2 and opts.gpus[0] == opts.gpus[1] and opts.sync == .event) return error.NeedsTwoAdapters;
        try checkShape(&sp, windowed.len, n_vocab, n_gpu);
        if (opts.context == 0 or opts.context > sp.context_length) return error.InvalidContext;
        if (opts.group == 0 or opts.group > 4) return error.InvalidArguments;

        const self = try gpa.create(Engine);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .arena = .init(gpa),
            .spec = sp,
            .source = source,
            .opts = opts,
            .n_vocab = n_vocab,
            .n_gpu = n_gpu,
            .gpus = undefined,
            .ranks = undefined,
            .input = undefined,
            .host_logits = undefined,
            .embeddings = try source.expect("token_embd.weight", &.{ sp.n_embd, n_vocab }),
        };
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();
        self.input = try .alloc(EMB_AT + MAX_BATCH * @as(usize, sp.n_embd) * 4);
        errdefer self.input.free();
        self.host_logits = try .alloc(@as(usize, n_vocab) * 4);
        errdefer self.host_logits.free();
        var opened: usize = 0;
        errdefer for (self.gpus[0..opened]) |*x| x.deinit();
        for (self.gpus[0..n_gpu], opts.gpus) |*x, index| {
            x.* = try .init(gpa, index);
            opened += 1;
        }
        const ring = @as(u64, sp.sliding_window) + MAX_BATCH - 1;
        for (self.ranks[0..n_gpu]) |*r| {
            r.* = .{ .blocks = try arena.alloc(Block, sp.block_count) };
            for (r.blocks, windowed) |*b, w| b.* = .{ .windowed = w, .slots = if (w) @intCast(@min(ring, opts.context)) else opts.context };
        }
        errdefer for (self.ranks[0..n_gpu]) |*r| r.products.deinit(gpa);

        // Caches and buffers first, so that a lack of memory shows before the weights are read.
        for (0..n_gpu) |i| try self.prepare(i);
        var loader = Loader{ .e = self, .arena = arena };
        defer loader.jobs.deinit(gpa);
        try loader.plan();
        try loader.run(opts.loaders);
        for (self.gpus[0..n_gpu]) |*x| x.freeStage();
        if (n_gpu == 2) self.ar = try .init(gpa, &self.gpus, MAX_BATCH * @as(usize, sp.n_embd) * 4, 2 * sp.block_count);
        errdefer if (self.ar) |*a| a.deinit();

        var made: usize = 0;
        errdefer for (0..made) |i| self.recordings[i / n_gpu].cmd[i % n_gpu].deinit();
        for (&self.recordings) |*r| for (r.cmd[0..n_gpu], self.gpus[0..n_gpu]) |*c, *x| {
            c.* = try .init(x, .{ .max_sets = 48 * sp.block_count + 64 });
            c.how = opts.sync;
            made += 1;
        };
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const gpa = self.gpa;
        const n = self.n_gpu;
        for (&self.recordings) |*r| for (r.cmd[0..n]) |*c| c.deinit();
        if (self.ar) |*a| a.deinit();
        for (self.gpus[0..n], self.ranks[0..n]) |*x, *r| {
            r.products.deinit(gpa);
            x.deinit();
        }
        self.input.free();
        self.host_logits.free();
        self.arena.deinit();
        gpa.destroy(self);
    }

    /// Query heads, hidden units and first output row of one GPU.
    fn heads(self: *const Engine) u32 {
        return self.spec.n_head / @as(u32, @intCast(self.n_gpu));
    }
    fn keyHeads(self: *const Engine) u32 {
        return self.spec.n_head_kv / @as(u32, @intCast(self.n_gpu));
    }
    /// Hidden units `[first, last)` of GPU `g`, in whole panels.
    fn units(self: *const Engine, g: usize) [2]u32 {
        return share(self.spec.n_ff, NARROW, self.n_gpu, g);
    }
    fn outputs(self: *const Engine, g: usize) [2]u32 {
        return share(self.n_vocab, 1, self.n_gpu, g);
    }

    /// Workgroups that share the positions of a token.
    fn partsOf(slots: u32, n: u32) u32 {
        return @min(MAX_PARTS, @max(1, 64 / n), std.math.divCeil(u32, slots, wa.CHUNK) catch unreachable);
    }

    fn prepare(self: *Engine, g: usize) !void {
        const x = &self.gpus[g];
        const r = &self.ranks[g];
        const n: u64 = MAX_BATCH * 4;
        const embd: u64 = self.spec.n_embd;
        const q: u64 = self.heads() * DIM;
        const k: u64 = self.keyHeads() * DIM;
        const ff: u64 = self.units(g)[1] - self.units(g)[0];
        const in = panelsOf(@intCast(embd));
        r.input = try x.import(self.input);
        r.logits = try x.import(self.host_logits);
        for (r.blocks) |*b| {
            b.keys = try x.alloc(b.slots * k * 2);
            b.values = try x.alloc(b.slots * k * 2);
        }
        r.work = .{
            .pos = try x.alloc(n),
            .turn = try x.alloc(n * DIM),
            .res = try x.alloc(n * embd),
            .x = try x.alloc(n * embd),
            .out = try x.alloc(n * embd),
            .query = try x.alloc(n * q),
            .key = try x.alloc(n * k),
            .value = try x.alloc(n * k),
            .gate = try x.alloc(n * q),
            .attended = try x.alloc(n * q),
            .parts = try x.alloc(n * self.heads() * wa.PART_VECS * 4),
            .hidden = try x.alloc(n * ff),
            .up = try x.alloc(n * ff),
            .panels = try x.alloc(@max(
                n * @max(in * 2 * (q + k), in * 2 * ff, panelsOf(@intCast(q)) * embd, panelsOf(@intCast(ff)) * embd),
                4 * @as(u64, in) * (self.outputs(g)[1] - self.outputs(g)[0]),
            )),
        };
        var d = mm.Defs{};
        wa.defs(&d, wa.grouped(self.spec.n_head / self.spec.n_head_kv).?, x.ctx.subgroup_size);
        d.add("HEADS", self.keyHeads());
        r.pipes = .{
            .norm = try fixed(x, "rms_norm"),
            .add = try fixed(x, "add_inplace"),
            .swiglu = try fixed(x, "swiglu"),
            .turn = try x.pipeline("turn", wa.turn, d.items()),
            .keep = try x.pipeline("keep", wa.keep, d.items()),
            .attend = try x.pipeline("attend", wa.attend, d.items()),
            .join = try x.pipeline("join", wa.join, d.items()),
            .sum = try x.pipeline("sum_panels", wa.sum_panels, d.items()),
        };
    }

    fn fixed(x: *tp.Gpu, comptime name: []const u8) !tp.Pipeline {
        const sh = comptime shaders.get(name);
        const words = try sh.build(x.gpa);
        defer x.gpa.free(words);
        var p = try x.ctx.createPipeline(words, sh.bindings, sh.push_bytes);
        errdefer p.deinit(&x.ctx);
        try x.pipes.append(x.gpa, p);
        return p;
    }

    /// Logits after the last token of `eval`, valid until the next one.
    pub fn logits(self: *Engine) []f32 {
        return self.host_logits.slice(f32, 0, self.n_vocab);
    }

    pub fn position(self: *const Engine) usize {
        return self.seen;
    }

    /// Begins another text.
    pub fn restart(self: *Engine) void {
        self.seen = 0;
        self.broken = false;
    }

    /// Continues the text. `want` asks for the logits after the last token.
    pub fn eval(self: *Engine, toks: []const u32, want: bool) !void {
        if (self.broken) return error.NeedsRestart;
        if (toks.len > self.opts.context - self.seen) return error.ContextFull;
        for (toks) |t| if (t >= self.n_vocab) return error.InvalidToken;
        var rest = toks;
        while (rest.len > 0) {
            const n: u32 = @intCast(@min(rest.len, MAX_BATCH));
            const shape = Shape{ .n = n, .logits = want and n == rest.len };
            const rec = &self.recordings[if (n == 1 and shape.logits) 0 else if (n == MAX_BATCH and !shape.logits) 1 else 2];
            errdefer self.broken = true;
            try self.fill(rest[0..n]);
            if (!std.meta.eql(rec.shape, @as(?Shape, shape))) {
                rec.shape = null;
                for (0..self.n_gpu) |g| rec.ops = try self.record(g, &rec.cmd[g], shape);
                rec.shape = shape;
            }
            if (self.ar) |*a| {
                try a.run(self.io, .{ &rec.cmd[0], &rec.cmd[1] }, rec.ops);
                for (&rec.cmd) |*c| try c.wait();
            } else try rec.cmd[0].run();
            self.seen += n;
            rest = rest[n..];
        }
    }

    fn fill(self: *Engine, toks: []const u32) !void {
        const embd: usize = self.spec.n_embd;
        const pos = self.input.slice(u32, 0, toks.len);
        const turn = self.input.slice([2]f32, TURN_AT, toks.len * DIM / 2);
        const emb = self.input.slice(f32, EMB_AT, toks.len * embd);
        const ty = self.embeddings.info.ggml_type;
        const raw = try self.gpa.alloc(u8, pack.nativeBytes(ty, embd));
        defer self.gpa.free(raw);
        for (toks, 0..) |t, i| {
            pos[i] = self.seen + @as(u32, @intCast(i));
            for (turn[i * DIM / 2 ..][0 .. DIM / 2], 0..) |*c, j| {
                const rate = std.math.pow(f64, self.spec.rope_freq_base_swa, -2.0 * @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(self.spec.rope_dim)));
                const a = @as(f64, @floatFromInt(pos[i])) * rate;
                c.* = if (2 * j < self.spec.rope_dim) .{ @floatCast(@cos(a)), @floatCast(@sin(a)) } else .{ 1, 0 };
            }
            const e = emb[i * embd ..][0..embd];
            try self.source.read(self.embeddings, t * raw.len, raw);
            try quant.dequantRow(ty, raw, e);
            var sum: f64 = 0;
            for (e) |v| sum += @as(f64, v) * v;
            const scale: f32 = @floatCast(1 / @sqrt(sum / @as(f64, @floatFromInt(embd)) + self.spec.rms_eps));
            for (e) |*v| v.* *= scale;
        }
    }

    fn record(self: *Engine, g: usize, c: *tp.Cmd, shape: Shape) !u32 {
        const r = &self.ranks[g];
        const w = &r.work;
        const p = &r.pipes;
        const n = shape.n;
        const embd = self.spec.n_embd;
        const eps: f32 = @floatCast(self.spec.rms_eps);
        const q_heads = self.heads();
        const k_heads = self.keyHeads();
        const group = wa.grouped(self.spec.n_head / self.spec.n_head_kv).?;
        const ff = self.units(g)[1] - self.units(g)[0];
        var s = Recorder{ .e = self, .g = g, .c = c };
        try c.begin();
        c.copy(r.input.sub(0, n * 4), w.pos);
        c.copy(r.input.sub(TURN_AT, n * DIM * 4), w.turn);
        c.copy(r.input.sub(EMB_AT, n * embd * 4), w.res);
        c.barrier();
        for (r.blocks, 0..) |*b, i| {
            try s.norm(w.res, b.norm, w.x, n, embd, eps);
            c.sync();
            try s.multiply(w.x, n, &.{
                .{ .m = &b.query, .y = w.query, .stride = q_heads * DIM },
                .{ .m = &b.key, .y = w.key, .stride = k_heads * DIM },
                .{ .m = &b.value, .y = w.value, .stride = k_heads * DIM },
                .{ .m = &b.gate, .y = w.gate, .stride = q_heads * DIM },
            });
            try s.norm(w.query, b.query_norm, w.query, n * q_heads, DIM, eps);
            try s.norm(w.key, b.key_norm, w.key, n * k_heads, DIM, eps);
            c.sync();
            if (b.windowed) try c.dispatch(&p.turn, &.{ w.query, w.turn }, bytesOf(&wa.TurnPush{ .heads = q_heads }), .{ q_heads, n, 1 });
            try c.dispatch(&p.keep, &.{ w.key, w.value, w.turn, w.pos, b.keys, b.values }, bytesOf(&wa.KeepPush{ .slots = b.slots, .rotate = @intFromBool(b.windowed) }), .{ k_heads, n, 1 });
            // Later batches only need the caches.
            if (i + 1 == r.blocks.len and !shape.logits) break;
            c.sync();
            const parts = partsOf(b.slots, n);
            try c.dispatch(&p.attend, &.{ w.query, b.keys, b.values, w.pos, w.parts }, bytesOf(&wa.AttendPush{
                .heads = q_heads,
                .window = if (b.windowed) self.spec.sliding_window else std.math.maxInt(u32),
                .slots = b.slots,
                .per = q_heads / k_heads / group,
                .parts = parts,
            }), .{ parts, n, q_heads / group });
            c.sync();
            try c.dispatch(&p.join, &.{ w.parts, w.gate, w.attended }, bytesOf(&wa.JoinPush{ .heads = q_heads, .parts = parts }), .{ q_heads / group, n, 1 });
            c.sync();
            try s.multiply(w.attended, n, &.{.{ .m = &b.out, .y = w.out, .stride = embd }});
            try s.contribute(b.out_norm, n);

            try s.norm(w.res, b.ff_norm, w.x, n, embd, eps);
            c.sync();
            try s.multiply(w.x, n, &.{ .{ .m = &b.ff_gate, .y = w.hidden, .stride = ff }, .{ .m = &b.ff_up, .y = w.up, .stride = ff } });
            try c.dispatch(&p.swiglu, &.{ w.hidden, w.up, w.hidden }, bytesOf(&(n * ff)), .{ groupsOf(n * ff), 1, 1 });
            c.sync();
            try s.multiply(w.hidden, n, &.{.{ .m = &b.ff_down, .y = w.out, .stride = embd }});
            try s.contribute(b.ff_out_norm, n);
        }
        if (shape.logits) {
            const row = @as(u64, embd) * 4;
            try s.norm(w.res.sub((n - 1) * row, row), r.norm, w.x, 1, embd, eps);
            c.sync();
            try s.multiply(w.x, 1, &.{.{ .m = &r.output, .y = r.logits, .stride = 0, .off = self.outputs(g)[0], .scale = @floatCast(self.spec.logit_scale), .cap = @floatCast(self.spec.final_logit_softcapping) }});
        }
        c.barrier();
        try c.end();
        return s.ops;
    }
};

/// Part `[first, last)` of `n` for GPU `g`, in units of `step`.
pub fn share(n: u32, step: u32, n_gpu: usize, g: usize) [2]u32 {
    if (n_gpu == 1) return .{ 0, n };
    const half = n / step / 2 * step;
    return if (g == 0) .{ 0, half } else .{ half, n };
}

pub fn panelsOf(cols: u32) u32 {
    return cols / WIDE + cols % WIDE / NARROW;
}

fn groupsOf(n: u32) u32 {
    return std.math.divCeil(u32, n, 64) catch unreachable;
}

const Recorder = struct {
    e: *Engine,
    g: usize,
    c: *tp.Cmd,
    ops: u32 = 0,

    /// A product `y[t][off..] = cap(scale * m * x[t])`.
    const Term = struct { m: *const Matrix, y: Span, stride: u32, off: u32 = 0, scale: f32 = 1, cap: f32 = 0 };

    /// Multiplies `n` tokens by several matrices at the same time. The results are visible to shaders afterwards.
    fn multiply(s: *Recorder, x: Span, n: u32, terms: []const Term) !void {
        const r = &s.e.ranks[s.g];
        const part = r.work.panels;
        var at: u32 = 0;
        for (terms) |t| {
            const m = t.m;
            const each = n * m.rows;
            for ([_]Panels{ m.wide, m.narrow }, [_]u32{ WIDE, NARROW }, [_]u32{ 0, m.wide.n * WIDE }) |p, cols, x_off| {
                if (p.n == 0) continue;
                const o = mm.Options{ .ty = m.ty, .cols = cols, .k = if (n == 1) 1 else s.e.opts.group, .rows_per_wg = if (cols == WIDE) 12 else 8 };
                const push = mm.Push{ .n_tok = n, .rows = m.rows, .x_stride = m.cols, .x_off = x_off, .y_stride = m.rows, .y_off = at, .z_rows = m.rows, .z_x = cols, .z_y = each };
                try s.c.dispatch(try s.pipeline(o), &.{ p.data, p.head, x, part }, bytesOf(&push), mm.groups(o, m.rows, n, p.n));
                at += p.n * each;
            }
        }
        s.c.sync();
        at = 0;
        for (terms) |t| {
            const push = wa.SumPush{ .n_tok = n, .rows = t.m.rows, .panels = t.m.wide.n + t.m.narrow.n, .x_off = at, .y_stride = t.stride, .y_off = t.off, .scale = t.scale, .cap = t.cap };
            try s.c.dispatch(&r.pipes.sum, &.{ part, t.y }, bytesOf(&push), .{ groupsOf(t.m.rows), n, 1 });
            at += push.panels * n * push.rows;
        }
        s.c.sync();
    }

    fn pipeline(s: *Recorder, o: mm.Options) !*tp.Pipeline {
        const r = &s.e.ranks[s.g];
        for (r.products.items) |x| if (std.meta.eql(x.o, o)) return x.p;
        const gpu = &s.e.gpus[s.g];
        var d = mm.Defs{};
        mm.defs(&d, o, gpu.ctx.subgroup_size);
        const p = try s.e.arena.allocator().create(tp.Pipeline);
        p.* = try gpu.pipeline(@tagName(o.ty), mm.source, d.items());
        try r.products.append(s.e.gpa, .{ .o = o, .p = p });
        return p;
    }

    fn norm(s: *Recorder, x: Span, weight: Span, y: Span, rows: u32, width: u32, eps: f32) !void {
        try s.c.dispatch(&s.e.ranks[s.g].pipes.norm, &.{ x, weight, y }, bytesOf(&NormPush{ .rows = rows, .width = width, .eps = eps }), .{ rows, 1, 1 });
    }

    /// Adds `Work.out`, summed over the GPUs and normalised, to the residual stream.
    fn contribute(s: *Recorder, weight: Span, n: u32) !void {
        const w = &s.e.ranks[s.g].work;
        const len = n * s.e.spec.n_embd;
        if (s.e.ar) |*a| {
            const peer = try a.exchange(s.c, s.g, s.ops, w.out.sub(0, @as(u64, len) * 4), len, .full);
            s.ops += 1;
            try s.add(w.out, peer, len);
            s.c.sync();
        }
        try s.norm(w.out, weight, w.out, n, s.e.spec.n_embd, POST_EPS);
        s.c.sync();
        try s.add(w.res, w.out, len);
        s.c.sync();
    }

    fn add(s: *Recorder, to: Span, x: Span, len: u32) !void {
        try s.c.dispatch(&s.e.ranks[s.g].pipes.add, &.{ to, x }, bytesOf(&len), .{ groupsOf(len), 1, 1 });
    }
};

/// Rows and columns `[first, last)` that a GPU holds of a matrix.
const Cut = struct { rows: [2]u32, cols: [2]u32 };

/// Reads some rows of a matrix and sends each GPU its part.
const Job = struct { t: shards.Located, first: u32, last: u32, cut: [2]Cut, dst: [2]Matrix };

const Loader = struct {
    e: *Engine,
    arena: Allocator,
    jobs: std.ArrayList(Job) = .empty,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    err: ?anyerror = null,
    lock: [2]Io.Mutex = .{ .init, .init },
    /// One reader at a time: interleaved large reads are slow on some disks.
    disk: Io.Mutex = .init,

    fn plan(l: *Loader) !void {
        const e = l.e;
        const sp = &e.spec;
        const embd = sp.n_embd;
        const Side = enum { rows, cols };
        const divide = struct {
            /// Divides rows or columns `parts` between the GPUs, all of the other side goes to each.
            fn f(side: Side, parts: [2][2]u32, other: u32) [2]Cut {
                var out: [2]Cut = undefined;
                for (&out, parts) |*o, x| o.* = if (side == .rows) .{ .rows = x, .cols = .{ 0, other } } else .{ .rows = .{ 0, other }, .cols = x };
                return out;
            }
        }.f;
        var q: [2][2]u32 = undefined;
        var k: [2][2]u32 = undefined;
        var ff: [2][2]u32 = undefined;
        var vocab: [2][2]u32 = undefined;
        for (0..e.n_gpu) |g| {
            q[g] = share(sp.n_head * DIM, e.heads() * DIM, e.n_gpu, g);
            k[g] = share(sp.n_head_kv * DIM, e.keyHeads() * DIM, e.n_gpu, g);
            ff[g] = e.units(g);
            vocab[g] = e.outputs(g);
        }
        for (0..sp.block_count) |i| {
            var b: [2]*Block = undefined;
            for (b[0..e.n_gpu], e.ranks[0..e.n_gpu]) |*x, *r| x.* = &r.blocks[i];
            const vectors = .{ .{ "norm", "attn_norm", embd }, .{ "query_norm", "attn_q_norm", DIM }, .{ "key_norm", "attn_k_norm", DIM }, .{ "out_norm", "post_attention_norm", embd }, .{ "ff_norm", "ffn_norm", embd }, .{ "ff_out_norm", "post_ffw_norm", embd } };
            inline for (vectors) |v| {
                var buf: [64]u8 = undefined;
                const spans = try l.vector(try std.fmt.bufPrint(&buf, "blk.{d}.{s}.weight", .{ i, v[1] }), v[2]);
                for (b[0..e.n_gpu], spans[0..e.n_gpu]) |x, s| @field(x, v[0]) = s;
            }
            const matrices = .{
                .{ "query", "attn_q", embd, sp.n_head * DIM, divide(.rows, q, embd) },
                .{ "key", "attn_k", embd, sp.n_head_kv * DIM, divide(.rows, k, embd) },
                .{ "value", "attn_v", embd, sp.n_head_kv * DIM, divide(.rows, k, embd) },
                .{ "gate", "attn_gate", embd, sp.n_head * DIM, divide(.rows, q, embd) },
                .{ "out", "attn_output", sp.n_head * DIM, embd, divide(.cols, q, embd) },
                .{ "ff_gate", "ffn_gate", embd, sp.n_ff, divide(.rows, ff, embd) },
                .{ "ff_up", "ffn_up", embd, sp.n_ff, divide(.rows, ff, embd) },
                .{ "ff_down", "ffn_down", sp.n_ff, embd, divide(.cols, ff, embd) },
            };
            inline for (matrices) |m| {
                var buf: [64]u8 = undefined;
                const parts = try l.matrix(try std.fmt.bufPrint(&buf, "blk.{d}.{s}.weight", .{ i, m[1] }), m[2], m[3], m[4]);
                for (b[0..e.n_gpu], parts[0..e.n_gpu]) |x, p| @field(x, m[0]) = p;
            }
        }
        const norms = try l.vector("output_norm.weight", embd);
        const out = try l.matrix("output.weight", embd, e.n_vocab, divide(.rows, vocab, embd));
        for (e.ranks[0..e.n_gpu], norms[0..e.n_gpu], out[0..e.n_gpu]) |*r, s, m| {
            r.norm = s;
            r.output = m;
        }
    }

    /// A small tensor, on every GPU as FP32.
    fn vector(l: *Loader, name: []const u8, len: u32) ![2]Span {
        const gpa = l.e.gpa;
        const t = try l.e.source.expect(name, &.{len});
        switch (t.info.ggml_type) {
            .f32, .f16, .bf16 => {},
            else => return error.UnsupportedQuant,
        }
        const raw = try gpa.alloc(u8, @intCast(t.bytes));
        defer gpa.free(raw);
        try l.e.source.read(t, 0, raw);
        const x = try gpa.alloc(f32, len);
        defer gpa.free(x);
        try quant.dequantRow(t.info.ggml_type, raw, x);
        var out: [2]Span = undefined;
        for (out[0..l.e.n_gpu], l.e.gpus[0..l.e.n_gpu]) |*o, *g| {
            o.* = try g.alloc(len * 4);
            try g.upload(o.*, std.mem.sliceAsBytes(x));
        }
        return out;
    }

    fn matrix(l: *Loader, name: []const u8, cols: u32, rows: u32, cut: [2]Cut) ![2]Matrix {
        const t = try l.e.source.expect(name, &.{ cols, rows });
        const ty = t.info.ggml_type;
        const lay = pack.layout(ty) orelse {
            std.debug.print("{s} has unsupported type {s}\n", .{ name, ty.name() });
            return error.UnsupportedQuant;
        };
        var dst: [2]Matrix = undefined;
        for (dst[0..l.e.n_gpu], cut[0..l.e.n_gpu], l.e.gpus[0..l.e.n_gpu]) |*d, c, *g| {
            d.* = .{ .ty = ty, .rows = c.rows[1] - c.rows[0], .cols = c.cols[1] - c.cols[0] };
            d.wide.n = d.cols / WIDE;
            d.narrow.n = d.cols % WIDE / NARROW;
            for ([_]*Panels{ &d.wide, &d.narrow }, [_]usize{ WIDE, NARROW }) |p, width| if (p.n > 0) {
                p.data = try g.alloc(lay.dataWords(d.rows * p.n, width) * 4);
                p.head = try g.alloc(lay.headWords(d.rows * p.n, width) * 4);
            };
        }
        const most: u32 = @intCast(@max(64, (16 << 20) / pack.nativeBytes(ty, cols)));
        var first: u32 = 0;
        while (first < rows) : (first += most) try l.jobs.append(l.e.gpa, .{ .t = t, .first = first, .last = @min(rows, first + most), .cut = cut, .dst = dst });
        return dst;
    }

    fn earlier(_: void, a: Job, b: Job) bool {
        if (a.t.shard != b.t.shard) return a.t.shard < b.t.shard;
        return if (a.t.offset != b.t.offset) a.t.offset < b.t.offset else a.first < b.first;
    }

    fn run(l: *Loader, wanted: usize) !void {
        std.mem.sort(Job, l.jobs.items, {}, earlier);
        const n = @max(1, @min(wanted, std.Thread.getCpuCount() catch 1));
        const threads = try l.arena.alloc(std.Thread, n);
        var started: usize = 0;
        while (started < n) : (started += 1) threads[started] = std.Thread.spawn(.{}, worker, .{l}) catch |e| {
            if (started == 0) return e;
            break;
        };
        for (threads[0..started]) |t| t.join();
        if (l.err) |e| return e;
    }

    fn worker(l: *Loader) void {
        while (!l.failed.load(.acquire)) {
            const i = l.next.fetchAdd(1, .monotonic);
            if (i >= l.jobs.items.len) return;
            l.execute(&l.jobs.items[i]) catch |e| {
                if (!l.failed.swap(true, .acq_rel)) l.err = e;
                return;
            };
        }
    }

    fn execute(l: *Loader, job: *const Job) !void {
        const gpa = std.heap.page_allocator;
        const ty = job.t.info.ggml_type;
        const lay = pack.layout(ty).?;
        const stride = pack.nativeBytes(ty, @intCast(job.t.info.dims[0]));
        const raw = try gpa.alloc(u8, (job.last - job.first) * stride);
        defer gpa.free(raw);
        {
            l.disk.lockUncancelable(l.e.io);
            defer l.disk.unlock(l.e.io);
            try l.e.source.read(job.t, job.first * stride, raw);
        }
        const data = try gpa.alloc(u32, lay.dataWords(job.last - job.first, WIDE));
        defer gpa.free(data);
        const head = try gpa.alloc(u32, @max(1, lay.headWords(job.last - job.first, WIDE)));
        defer gpa.free(head);
        for (0..l.e.n_gpu) |g| {
            const cut = job.cut[g];
            const lo = @max(job.first, cut.rows[0]);
            const hi = @min(job.last, cut.rows[1]);
            if (lo >= hi) continue;
            const m = &job.dst[g];
            var col: usize = cut.cols[0];
            for ([_]Panels{ m.wide, m.narrow }, [_]usize{ WIDE, NARROW }) |p, width| for (0..p.n) |k| {
                const nb = pack.nativeBytes(ty, width);
                const dw = lay.dataWords(1, width);
                const hw = lay.headWords(1, width);
                const rows = hi - lo;
                for (0..rows) |i| {
                    const from = (lo - job.first + i) * stride + pack.nativeBytes(ty, col);
                    try pack.packRow(ty, raw[from..][0..nb], width, data[i * dw ..][0..dw], head[i * hw ..][0..hw]);
                }
                col += width;
                const at = k * m.rows + (lo - cut.rows[0]);
                l.lock[g].lockUncancelable(l.e.io);
                defer l.lock[g].unlock(l.e.io);
                try l.e.gpus[g].upload(p.data.sub(at * dw * 4, rows * dw * 4), std.mem.sliceAsBytes(data[0 .. rows * dw]));
                if (hw > 0) try l.e.gpus[g].upload(p.head.sub(at * hw * 4, rows * hw * 4), std.mem.sliceAsBytes(head[0 .. rows * hw]));
            };
        }
    }
};

/// A model file with its tokenizer.
pub const Model = struct {
    files: shards.Shards,
    tok: bpe.Tokenizer,
    engine: *Engine,
    /// Put before every text.
    bos: ?u32,
    /// Ends an answer, besides `tok.eos_token_id`.
    eot: ?u32,

    pub fn load(gpa: Allocator, io: Io, path: []const u8, opts: Options, log: ?*Io.Writer) !*Model {
        const t0 = Io.Timestamp.now(io, .awake);
        const self = try gpa.create(Model);
        errdefer gpa.destroy(self);
        self.files = try .open(gpa, io, path);
        errdefer self.files.close();
        const header = &self.files.headers[0];
        const sp = spec.DenseSwaSpec.fromHeader(header) orelse return error.UnsupportedArchitecture;
        self.tok = try .loadFromGgufBytes(gpa, self.files.meta, spec.DenseSwaSpec.tokenizer);
        errdefer self.tok.deinit();
        const n_vocab = std.math.cast(u32, self.tok.vocab.len) orelse return error.UnsupportedShape;
        const all_global = try gpa.alloc(bool, sp.block_count);
        defer gpa.free(all_global);
        @memset(all_global, false);
        self.engine = try .init(gpa, io, .{ .files = &self.files }, sp, spec.DenseSwaSpec.windowed(header) orelse all_global, n_vocab, opts);
        errdefer self.engine.deinit();
        const add = if (header.findKv("tokenizer.ggml.add_bos_token")) |e| e.tag == .bool_ and e.bool_val else false;
        self.bos = if (add) tokenId(header, "tokenizer.ggml.bos_token_id") else null;
        self.eot = tokenId(header, "tokenizer.ggml.eot_token_id");
        if (log) |w| {
            try w.print("loaded {d} blocks in {d:.1} s,", .{ sp.block_count, @as(f64, @floatFromInt(t0.durationTo(Io.Timestamp.now(io, .awake)).toMilliseconds())) / 1000 });
            for (self.engine.gpus[0..self.engine.n_gpu]) |*g| try w.print(" {d} MiB on {s},", .{ g.vram_used >> 20, g.ctx.deviceName() });
            try w.print(" context of {d} tokens\n", .{opts.context});
            try w.flush();
        }
        return self;
    }

    pub fn deinit(self: *Model) void {
        const gpa = self.engine.gpa;
        self.engine.deinit();
        self.tok.deinit();
        self.files.close();
        gpa.destroy(self);
    }

    /// Tokens of a whole text.
    pub fn encode(self: *const Model, gpa: Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        if (self.bos) |id| try out.append(gpa, id);
        const at = out.items.len;
        try self.tok.encodeWithControls(gpa, text, out);
        // The text may already begin with it.
        if (self.bos != null and out.items.len > at and out.items[at] == self.bos.?) _ = out.orderedRemove(at);
    }

    pub fn ends(self: *const Model, id: u32) bool {
        return id == self.tok.eos_token_id or id == self.eot;
    }
};

fn tokenId(header: *const gguf.Header, key: []const u8) ?u32 {
    return std.math.cast(u32, header.getU64(key) orelse return null);
}

test "shapes that the kernels cannot handle are rejected before a device is opened" {
    const t = std.testing;
    const good = spec.DenseSwaSpec{
        .block_count = 1,
        .context_length = 4096,
        .n_embd = 512,
        .n_ff = 768,
        .n_head = 4,
        .n_head_kv = 2,
        .head_dim_k = DIM,
        .head_dim_v = DIM,
        .rope_freq_base = 10000,
        .rms_eps = 1e-5,
        .logit_scale = 1,
        .final_logit_softcapping = 0,
        .sliding_window = 64,
        .swa_layers = 1,
        .global_layers = 0,
    };
    const init = struct {
        fn f(sp: spec.DenseSwaSpec, opts: Options) anyerror!*Engine {
            return Engine.init(t.allocator, t.io, .{ .memory = &.{} }, sp, &.{true}, 64, opts);
        }
    }.f;
    const small = Options{ .context = 512 };
    try t.expectError(error.MissingTensor, init(good, small));
    inline for (.{ "head_dim_k", "n_embd", "n_ff", "n_head", "n_head", "block_count", "sliding_window", "rope_dim" }, .{ 64, 500, 1 << 15, 24, 512, 2, 0, 130 }) |field, value| {
        var bad = good;
        @field(bad, field) = value;
        try t.expectError(error.UnsupportedShape, init(bad, small));
    }
    var one = good;
    one.n_head_kv = 1;
    try t.expectError(error.UnsupportedShape, init(one, .{ .context = 512, .gpus = &.{ 0, 1 } }));
    try t.expectError(error.InvalidContext, init(good, .{ .context = 8192 }));
    try t.expectError(error.NeedsTwoAdapters, init(good, .{ .context = 512, .gpus = &.{ 1, 1 }, .sync = .event }));
}

test "matrices are divided into whole panels" {
    const t = std.testing;
    try t.expectEqual([2]u32{ 0, 9984 }, share(19968, NARROW, 2, 0));
    try t.expectEqual([2]u32{ 9984, 19968 }, share(19968, NARROW, 2, 1));
    try t.expectEqual([2]u32{ 0, 256 }, share(768, NARROW, 2, 0));
    try t.expectEqual([2]u32{ 256, 768 }, share(768, NARROW, 2, 1));
    try t.expectEqual([2]u32{ 0, 768 }, share(768, NARROW, 1, 0));
    try t.expectEqual(5, panelsOf(6656));
    try t.expectEqual(32, Engine.partsOf(65536, 1));
    try t.expectEqual(9, Engine.partsOf(2175, 1));
    try t.expectEqual(1, Engine.partsOf(65536, 128));
}
