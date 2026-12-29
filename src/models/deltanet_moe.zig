//! Two-GPU runtime for hybrid Gated DeltaNet / indexed-attention mixture-of-experts models with four-stream
//! hyper-connections and hashed n-gram embeddings.
//!
//! Split between the GPUs: attention and DeltaNet heads, the hidden units of every expert, and the output rows. The
//! residual streams, hyper-connection gates, router, block indexer and n-gram injection are computed on both, bit for bit
//! equal, so only the 2048-wide output of each mixer and each expert layer is reduced (two reductions per block).
//!
//! The n-gram table stays on the host, mapped from its file and kept resident: a token needs only 16 rows of it. (A
//! private copy would count against the Windows commit limit, which all GPU allocations share.) Token embeddings are
//! decoded on the CPU for the same reason. Weights are repacked losslessly while loading.
//!
//! Command buffers are recorded once per batch shape. Positions come from a small input buffer, so the decode buffer is
//! resubmitted unchanged for every token.
const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("../format/gguf.zig");
const pack = @import("../format/quant_pack.zig");
const quant = @import("../format/quant.zig");
const shards = @import("../format/shards.zig");
const bpe = @import("../text/bpe.zig");
const spec = @import("spec.zig");
const tp = @import("../vk/tp.zig");
const mm = @import("../kernels/packed_matmul.zig");
const hyper = @import("../kernels/hyper_conn.zig");
const moe = @import("../kernels/moe.zig");
const dn = @import("../kernels/deltanet_batch.zig");
const sa = @import("../kernels/sparse_attn.zig");
const ng = @import("../kernels/ngram_gate.zig");
const Allocator = std.mem.Allocator;
const Type = gguf.GgmlType;
const Span = tp.Span;
const Io = std.Io;
const bytesOf = std.mem.asBytes;

pub const MAX_BATCH = 512;
const EMBD = 2048;
const STREAMS = 4 * EMBD;
const LOW = 256;
const HK = 8; // key heads per GPU
const TOPK = 512; // attention blocks
const HID = 256; // hidden units per GPU of every expert

pub const Options = struct {
    /// Adapter indices, which must differ: each GPU waits inside its command buffer for the other's results.
    gpus: [2]usize = .{ 0, 1 },
    context: u32 = 16384,
    checkpoints: u32 = 8,
    /// Evaluate only the first blocks (debugging).
    blocks: ?u32 = null,
    profile: bool = false,
    loaders: usize = 6,
};

const Matrix = struct { data: Span = .{}, head: Span = .{}, ty: Type = .f32 };
const Hyper = struct { gamma: Span, down: Matrix, up: Matrix };
const Recurrent = struct { proj: Matrix, rates: Matrix, taps: Span, a_dt: Span, norm: Span, out: Matrix, state: Span, hist: Span };
const Attention = struct { proj: Matrix, index: Matrix, norm: Span, index_norm: Span, out: Matrix, keys: Span, values: Span, pool: Span, tail: Span };
const Ngram = struct { key: Matrix, value: Matrix, norms: Span, taps: Span, hist: Span };

const Block = struct {
    ngram: ?Ngram = null,
    mix: Hyper = undefined,
    ffn: Hyper = undefined,
    mixer: union(enum) { recurrent: Recurrent, attention: Attention } = undefined,
    router: Matrix = undefined,
    experts_in: Matrix = undefined,
    experts_out: Matrix = undefined,
    shared_in: Matrix = undefined,
    shared_out: Matrix = undefined,
};

const Fixed = struct {
    init_norm: tp.Pipeline,
    combine_norm: tp.Pipeline,
    combine: tp.Pipeline,
    combine_norm_half: tp.Pipeline,
    combine_half: tp.Pipeline,
    norm: tp.Pipeline,
    topk: tp.Pipeline,
    topk_lists: tp.Pipeline,
    plan: tp.Pipeline,
    mix: tp.Pipeline,
    conv: tp.Pipeline,
    state: tp.Pipeline,
    gate: tp.Pipeline,
    prep: tp.Pipeline,
    index_query: tp.Pipeline,
    index_pool: tp.Pipeline,
    index_tail: tp.Pipeline,
    select: tp.Pipeline,
    attend: tp.Pipeline,
    ngram_gate: tp.Pipeline,
    ngram_conv: tp.Pipeline,
};

/// Per-batch scratch, sized for `MAX_BATCH` tokens.
const Work = struct {
    prm: Span,
    emb: Span,
    ngram: Span,
    res: Span,
    xn: Span,
    part: Span,
    x: Span,
    out: Span,
    proj: Span,
    rates: Span,
    conv: Span,
    heads: Span,
    query: Span,
    index: Span,
    index_query: Span,
    selected: Span,
    scores: Span,
    logit: Span,
    weight: Span,
    list: Span,
    count: Span,
    groups: Span,
    hidden: Span,
    expert: Span,
    shared_hidden: Span,
    shared: Span,
    key: Span,
    value: Span,
    ngate: Span,
    npart: Span,
    vocab: Span,
};

const Rank = struct {
    blocks: []Block,
    head: Hyper = undefined,
    output: Matrix = undefined,
    rope: Span = undefined,
    recurrent: Span = undefined,
    work: Work = undefined,
    pipes: Fixed = undefined,
    products: std.ArrayList(struct { o: mm.Options, p: *tp.Pipeline }) = .empty,
    input: Span = undefined,
    logits: Span = undefined,
    checkpoints: Span = .{},
};

const Shape = struct { n: u32, logits: bool };
const Recording = struct { cmd: [2]tp.Cmd, shape: ?Shape = null, ops: u32 = 0 };

pub const Model = struct {
    gpa: Allocator,
    io: Io,
    arena: std.heap.ArenaAllocator,
    spec: spec.DeltaNetMoeSpec,
    ngrams: spec.NgramSpec,
    tok: bpe.Tokenizer,
    opts: Options,
    n_vocab: u32,
    gpus: [2]tp.Gpu,
    ar: tp.AllReduce,
    ranks: [2]Rank,
    input: tp.HostMem,
    host_logits: tp.HostMem,
    embeddings: []u8,
    table_map: Io.File.MemoryMap,
    table: []const u8,
    /// Decode, full prefill batch, and the most recent other shape.
    recordings: [3]Recording,
    /// Everything evaluated so far; its length is the next position.
    tokens: std.ArrayList(u32) = .empty,
    saved: []?Saved,
    save_clock: u64 = 0,
    embed_type: Type = undefined,
    table_type: Type = undefined,
    /// A failed submission left the recurrent state undefined.
    dirty: bool = false,
    /// Ends command buffers after this many reductions (see `verify`).
    trace_ops: ?u32 = null,

    const Saved = struct { len: usize, clock: u64 };

    pub fn load(gpa: Allocator, io: Io, path: []const u8, opts: Options, log: ?*Io.Writer) !*Model {
        const t0 = Io.Timestamp.now(io, .awake);
        var files = try shards.Shards.open(gpa, io, path);
        defer files.close();
        const header = &files.headers[0];
        const sp = spec.DeltaNetMoeSpec.fromHeader(header) orelse return error.UnsupportedArchitecture;
        const ngrams = try spec.NgramSpec.fromHeader(header, files.meta);
        if (sp.n_embd != EMBD or sp.n_head != 16 or sp.n_head_kv != 2 or sp.expert_count != moe.EXPERTS or sp.expert_used_count != moe.USED or
            sp.expert_ff != 2 * HID or sp.shared_ff != 2 * HID or sp.hc_count != 4 or sp.hc_low_rank != LOW or sp.rope_dim != 64 or
            sp.indexer_top_k != TOPK * sa.BLOCK or ngrams.dim * ngrams.heads() != EMBD) return error.UnsupportedShape;
        if (opts.context < MAX_BATCH or opts.context % sa.BLOCK != 0 or opts.context > sp.context_length) return error.InvalidContext;

        if (opts.gpus[0] == opts.gpus[1]) return error.NeedsTwoAdapters;

        const self = try gpa.create(Model);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .arena = .init(gpa),
            .spec = sp,
            .ngrams = ngrams,
            .tok = undefined,
            .opts = opts,
            .n_vocab = undefined,
            .gpus = undefined,
            .ar = undefined,
            .ranks = undefined,
            .input = undefined,
            .host_logits = undefined,
            .embeddings = undefined,
            .table_map = undefined,
            .table = undefined,
            .recordings = undefined,
            .saved = undefined,
        };
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();
        self.saved = try arena.alloc(?Saved, opts.checkpoints);
        @memset(self.saved, null);
        self.tok = try .loadFromGgufBytes(gpa, files.meta, spec.DeltaNetMoeSpec.tokenizer);
        errdefer self.tok.deinit();

        const out_t = try files.find("output.weight");
        self.n_vocab = @intCast(out_t.info.dims[1]);
        if (self.n_vocab % 8 != 0 or self.n_vocab != self.tok.vocab.len) return error.UnsupportedShape;
        const emb_t = try files.expect("token_embd.weight", &.{ EMBD, self.n_vocab });
        const table_t = try files.find("per_layer_token_embd.weight");
        if (table_t.info.dims[0] != ngrams.dim or pack.layout(table_t.info.ggml_type) == null) return error.UnsupportedShape;
        for (0..ngrams.heads()) |h| if (ngrams.offsets[h] + ngrams.sizes[h] > table_t.info.dims[1]) return error.UnsupportedShape;
        self.embed_type = emb_t.info.ggml_type;
        self.table_type = table_t.info.ggml_type;

        self.gpus[0] = try tp.Gpu.init(gpa, opts.gpus[0]);
        errdefer self.gpus[0].deinit();
        self.gpus[1] = try tp.Gpu.init(gpa, opts.gpus[1]);
        errdefer self.gpus[1].deinit();
        const n_blocks = @min(opts.blocks orelse sp.trunkBlocks(), sp.trunkBlocks());
        self.ar = try tp.AllReduce.init(gpa, &self.gpus, MAX_BATCH * EMBD, 2 * n_blocks);
        errdefer self.ar.deinit();
        self.input = try tp.HostMem.alloc(INPUT_BYTES);
        errdefer self.input.free();
        self.host_logits = try tp.HostMem.alloc(self.n_vocab * 4);
        errdefer self.host_logits.free();
        self.embeddings = try gpa.alloc(u8, @intCast(emb_t.bytes));
        errdefer gpa.free(self.embeddings);
        self.table_map = try files.files[table_t.shard].createMemoryMap(io, .{ .len = @intCast(table_t.offset + table_t.bytes), .protection = .{ .read = true }, .populate = false });
        errdefer self.table_map.destroy(io);
        self.table = self.table_map.memory[@intCast(table_t.offset)..];
        reserveResident(self.table.len + self.embeddings.len);

        for (&self.ranks) |*r| {
            r.* = .{ .blocks = try arena.alloc(Block, n_blocks) };
            @memset(r.blocks, .{});
        }
        var loader = Loader{ .m = self, .files = &files, .arena = arena };
        defer loader.jobs.deinit(gpa);
        try loader.plan();
        try loader.bulk(emb_t, self.embeddings);
        try loader.resident(table_t, self.table);
        for (0..2) |g| try self.prepare(g);
        try loader.run(opts.loaders);
        for (&self.recordings) |*r| {
            r.* = .{ .cmd = undefined };
            for (&r.cmd, &self.gpus) |*c, *g| c.* = try tp.Cmd.init(g, .{ .max_sets = 4096, .profile = opts.profile });
        }
        try self.reset();
        if (log) |w| {
            try w.print("loaded {d} blocks in {d:.1} s, {d} + {d} MiB of GPU memory, {d} MiB of host memory\n", .{
                n_blocks,
                @as(f64, @floatFromInt(t0.durationTo(Io.Timestamp.now(io, .awake)).toMilliseconds())) / 1000,
                self.gpus[0].vram_used >> 20,
                self.gpus[1].vram_used >> 20,
                (self.table.len + self.embeddings.len) >> 20,
            });
            try w.flush();
        }
        return self;
    }

    pub fn deinit(self: *Model) void {
        const gpa = self.gpa;
        for (&self.recordings) |*r| for (&r.cmd) |*c| c.deinit();
        for (&self.ranks) |*r| r.products.deinit(gpa);
        for (&self.gpus, &self.ranks) |*g, *r| {
            g.release(r.input);
            g.release(r.logits);
        }
        self.ar.deinit();
        for (&self.gpus) |*g| g.deinit();
        self.input.free();
        self.host_logits.free();
        gpa.free(self.embeddings);
        self.table_map.destroy(self.io);
        self.tokens.deinit(gpa);
        self.tok.deinit();
        self.arena.deinit();
        gpa.destroy(self);
    }

    // Input layout: 256 bytes of parameters, token embeddings, n-gram embeddings.
    const EMB_AT = 256;
    const NGRAM_AT = EMB_AT + MAX_BATCH * EMBD * 4;
    const INPUT_BYTES = NGRAM_AT + MAX_BATCH * EMBD * 4;

    /// Scratch, caches and fixed pipelines of one GPU.
    fn prepare(self: *Model, g: usize) !void {
        const gpu = &self.gpus[g];
        const r = &self.ranks[g];
        const sg = gpu.ctx.subgroup_size;
        const cap = self.opts.context;
        r.input = try gpu.import(self.input);
        r.logits = try gpu.import(self.host_logits);
        const scratch = struct {
            gpu: *tp.Gpu,
            fn per(s: @This(), floats: u64) !Span {
                return s.gpu.alloc(MAX_BATCH * floats * 4);
            }
        }{ .gpu = gpu };
        r.work = .{
            .prm = try gpu.alloc(16),
            .emb = try scratch.per(EMBD),
            .ngram = try scratch.per(EMBD),
            .res = try scratch.per(STREAMS),
            .xn = try scratch.per(STREAMS),
            .part = try scratch.per(4 * hyper.LOW),
            .x = try scratch.per(EMBD),
            .out = try scratch.per(EMBD),
            .proj = try scratch.per(HK * 768),
            .rates = try scratch.per(HK * 4),
            .conv = try scratch.per(HK * 512),
            .heads = try scratch.per(EMBD),
            .query = try scratch.per(EMBD),
            .index = try scratch.per(sa.INDEX),
            .index_query = try scratch.per(512),
            .selected = try scratch.per(TOPK),
            .scores = try scratch.per(cap / sa.BLOCK),
            .logit = try scratch.per(moe.LOGITS),
            .weight = try scratch.per(moe.USED),
            .list = try scratch.per(moe.EXPERTS),
            .count = try gpu.alloc(moe.EXPERTS * 4),
            .groups = try gpu.alloc((moe.PLAN_HEAD + MAX_BATCH * moe.USED + moe.EXPERTS) * 4),
            .hidden = try scratch.per(moe.USED * HID),
            .expert = try scratch.per(moe.USED * EMBD),
            .shared_hidden = try scratch.per(HID),
            .shared = try scratch.per(EMBD),
            .key = try scratch.per(STREAMS),
            .value = try scratch.per(EMBD),
            .ngate = try scratch.per(4),
            .npart = try scratch.per(STREAMS),
            .vocab = try gpu.alloc(self.n_vocab / 2 * 4),
        };
        try gpu.clear(r.work.count);

        // Rotary table, exact to FP32 at every position.
        const cs = try self.gpa.alloc(f32, @as(usize, cap) * 64);
        defer self.gpa.free(cs);
        for (0..32) |i| {
            const freq = std.math.pow(f64, self.spec.rope_freq_base, -@as(f64, @floatFromInt(2 * i)) / 64.0);
            for (0..cap) |p| {
                const th = @as(f64, @floatFromInt(p)) * freq;
                cs[p * 64 + i] = @floatCast(@cos(th));
                cs[p * 64 + 32 + i] = @floatCast(@sin(th));
            }
        }
        r.rope = try gpu.alloc(cs.len * 4);
        try gpu.upload(r.rope, std.mem.sliceAsBytes(cs));

        // Recurrent state lies in one span so that a checkpoint is a single copy.
        var total: u64 = 0;
        for (0..2) |pass| {
            var at: u64 = 0;
            const take = struct {
                fn f(all: Span, pos: *u64, floats: u64, real: bool) Span {
                    const n = std.mem.alignForward(u64, floats * 4, 256);
                    defer pos.* += n;
                    return if (real) all.sub(pos.*, n) else .{};
                }
            }.f;
            for (r.blocks) |*b| {
                switch (b.mixer) {
                    .recurrent => |*d| {
                        d.state = take(r.recurrent, &at, HK * 2 * 128 * 128, pass == 1);
                        d.hist = take(r.recurrent, &at, 3 * HK * 512, pass == 1);
                    },
                    .attention => |*a| a.tail = take(r.recurrent, &at, 4 * 128, pass == 1),
                }
                if (b.ngram) |*n| n.hist = take(r.recurrent, &at, ng.HISTORY * STREAMS, pass == 1);
            }
            total = at;
            if (pass == 0) r.recurrent = try gpu.alloc(total);
        }
        r.recurrent.len = total;
        if (self.saved.len > 0) r.checkpoints = try gpu.alloc(total * self.saved.len);
        for (r.blocks) |*b| if (b.mixer == .attention) {
            b.mixer.attention.keys = try gpu.alloc(@as(u64, cap) * 512);
            b.mixer.attention.values = try gpu.alloc(@as(u64, cap) * 512);
            b.mixer.attention.pool = try gpu.alloc(@as(u64, cap) / sa.BLOCK * 512);
        };

        const s = mm.Shape{ .subgroup = sg, .topk = TOPK, .key_heads = HK };
        const one = struct {
            fn f(gp: *tp.Gpu, name: []const u8, src: []const u8, shape: mm.Shape, flags: []const []const u8) !tp.Pipeline {
                var d = mm.Defs{};
                mm.shapeDefs(&d, shape);
                for ([_][]const u8{ "INIT", "COMBINE", "PEER", "PLAIN", "NORM", "LISTS", "HALF" }) |flag| {
                    var on: u32 = 0;
                    for (flags) |x| if (std.mem.eql(u8, x, flag)) {
                        on = 1;
                    };
                    d.add(flag, on);
                }
                return gp.pipeline(name, src, d.items());
            }
        }.f;
        var grouped = s;
        grouped.k = BATCH_K_EXPERT;
        r.pipes = .{
            .init_norm = try one(gpu, "init", hyper.source, s, &.{ "INIT", "NORM" }),
            .combine_norm = try one(gpu, "combine_norm", hyper.source, s, &.{ "COMBINE", "PEER", "NORM" }),
            .combine = try one(gpu, "combine", hyper.source, s, &.{ "COMBINE", "PEER" }),
            .combine_norm_half = try one(gpu, "combine_norm_half", hyper.source, s, &.{ "COMBINE", "PEER", "NORM", "HALF" }),
            .combine_half = try one(gpu, "combine_half", hyper.source, s, &.{ "COMBINE", "PEER", "HALF" }),
            .norm = try one(gpu, "norm", hyper.source, s, &.{ "PLAIN", "NORM" }),
            .topk = try one(gpu, "topk", moe.topk, s, &.{}),
            .topk_lists = try one(gpu, "topk_lists", moe.topk, s, &.{"LISTS"}),
            .plan = try one(gpu, "plan", moe.plan, grouped, &.{}),
            .mix = try one(gpu, "mix", moe.mix, s, &.{}),
            .conv = try one(gpu, "conv", dn.conv, s, &.{}),
            .state = try one(gpu, "state", dn.state, s, &.{}),
            .gate = try one(gpu, "gate", dn.gate, s, &.{}),
            .prep = try one(gpu, "prep", sa.prep, s, &.{}),
            .index_query = try one(gpu, "index_query", sa.index_query, s, &.{}),
            .index_pool = try one(gpu, "index_pool", sa.index_pool, s, &.{}),
            .index_tail = try one(gpu, "index_tail", sa.index_tail, s, &.{}),
            .select = try one(gpu, "select", sa.select, s, &.{}),
            .attend = try one(gpu, "attend", sa.attend, s, &.{}),
            .ngram_gate = try one(gpu, "ngram_gate", ng.gate, s, &.{}),
            .ngram_conv = try one(gpu, "ngram_conv", ng.conv, s, &.{}),
        };
    }

    // --- recording ---------------------------------------------------------------------------------------------------

    const Recorder = struct {
        m: *Model,
        g: usize,
        r: *Rank,
        c: *tp.Cmd,
        w: *const Work,
        n: u32,
        op: u32 = 0,
        peer: Span = undefined,

        fn product(s: *Recorder, o: mm.Options, w: Matrix, x: Span, y: Span, p: mm.Push, z: u32) !void {
            var opt = o;
            opt.ty = w.ty;
            const pipe = try s.pipeline(opt);
            try s.c.dispatch(pipe, &.{ w.data, w.head, x, y }, bytesOf(&p), mm.groups(opt, p.rows, p.n_tok, z));
        }

        fn pipeline(s: *Recorder, o: mm.Options) !*tp.Pipeline {
            for (s.r.products.items) |e| if (std.meta.eql(e.o, o)) return e.p;
            const gpu = &s.m.gpus[s.g];
            var d = mm.Defs{};
            mm.defs(&d, o, gpu.ctx.subgroup_size);
            const p = try s.m.arena.allocator().create(tp.Pipeline);
            p.* = try gpu.pipeline(@tagName(o.ty), mm.source, d.items());
            try s.r.products.append(s.m.gpa, .{ .o = o, .p = p });
            return p;
        }

        fn sync(s: *Recorder, label: []const u8) !void {
            s.c.sync();
            try s.c.mark(label);
        }

        fn k(s: *const Recorder) u32 {
            return if (s.n == 1) 1 else BATCH_K;
        }

        /// Low-rank gates of `h` from the normalised streams, then the gated mean of the streams in `work.x`.
        fn mixStreams(s: *Recorder, h: *const Hyper, rows: u32, n: u32) !void {
            const kk: u32 = if (n == 1) 1 else BATCH_K;
            try s.product(.{ .ty = undefined, .k = kk }, h.down, s.w.xn, s.w.part, .{ .n_tok = n, .rows = rows, .x_stride = STREAMS, .y_stride = 4 * hyper.LOW, .z_rows = rows, .z_x = EMBD, .z_y = hyper.LOW }, 4);
            try s.sync("hc down");
            const o = mm.Options{ .ty = h.up.ty, .mode = .mix_streams, .cols = 256, .k = kk, .rows_per_wg = 64 };
            const push = mm.Push{ .n_tok = n, .rows = EMBD, .x_stride = 4 * hyper.LOW, .aux = hyper.LOW / 4 };
            try s.c.dispatch(try s.pipeline(o), &.{ h.up.data, h.up.head, s.w.part, s.w.x, s.w.xn }, bytesOf(&push), mm.groups(o, EMBD, n, 1));
            try s.sync("hc up");
        }

        fn streams(s: *Recorder, p: *const tp.Pipeline, mine: Span, gamma: Span, t0: u32, n: u32) !void {
            const push = hyper.Push{ .n_tok = n, .t0 = t0, .eps = s.m.spec.rms_eps };
            const peer = if (s.op == 0) mine else s.peer;
            try s.c.dispatch(p, &.{ s.w.res, mine, peer, s.w.part, s.w.xn, gamma }, bytesOf(&push), .{ n, 1, 1 });
            try s.sync("hc combine");
        }

        /// Batches are bound by the PCIe transfer, single tokens by its latency.
        fn precision(s: *const Recorder) tp.AllReduce.Precision {
            return if (s.n > 1) .half else .full;
        }

        fn reduce(s: *Recorder) !void {
            try s.sync("project");
            s.peer = try s.m.ar.exchange(s.c, s.g, s.op, s.w.out, s.n * EMBD, s.precision());
            s.op += 1;
            try s.c.mark("reduce");
        }

        fn stop(s: *Recorder) !u32 {
            s.c.barrier();
            try s.c.end();
            return s.op;
        }

        fn recurrent(s: *Recorder, d: *const Recurrent) !void {
            const w = s.w;
            const eps = s.m.spec.rms_eps;
            const sg = s.m.gpus[s.g].ctx.subgroup_size;
            try s.product(.{ .ty = undefined, .k = s.k() }, d.proj, w.x, w.proj, .{ .n_tok = s.n, .rows = HK * 768, .y_stride = HK * 768 }, 1);
            try s.product(.{ .ty = undefined, .k = s.k() }, d.rates, w.x, w.rates, .{ .n_tok = s.n, .rows = HK * 4, .y_stride = HK * 4 }, 1);
            try s.sync("dn in");
            try s.c.dispatch(&s.r.pipes.conv, &.{ w.proj, d.taps, d.hist, w.conv }, bytesOf(&dn.ConvPush{ .n_tok = s.n }), .{ HK * 128 / sg, 1, 1 });
            try s.sync("dn conv");
            try s.c.dispatch(&s.r.pipes.state, &.{ d.state, w.conv, w.conv, w.rates, d.a_dt, w.heads }, bytesOf(&dn.StatePush{ .n_tok = s.n, .eps = eps }), .{ HK * 256 / sg, 1, 1 });
            try s.sync("dn state");
            // `query` doubles as the gated output here.
            try s.c.dispatch(&s.r.pipes.gate, &.{ w.heads, d.norm, w.proj, w.query }, bytesOf(&dn.GatePush{ .eps = eps }), .{ HK * 2, s.n, 1 });
            try s.sync("dn gate");
            try s.product(.{ .ty = undefined, .k = s.k() }, d.out, w.query, w.out, .{ .n_tok = s.n, .rows = EMBD }, 1);
        }

        fn attention(s: *Recorder, a: *const Attention) !void {
            const w = s.w;
            const p = &s.r.pipes;
            const eps = bytesOf(&sa.EpsPush{ .eps = s.m.spec.rms_eps });
            try s.product(.{ .ty = undefined, .k = s.k() }, a.proj, w.x, w.proj, .{ .n_tok = s.n, .rows = sa.PROJ, .y_stride = sa.PROJ }, 1);
            try s.product(.{ .ty = undefined, .k = s.k() }, a.index, w.x, w.index, .{ .n_tok = s.n, .rows = sa.INDEX, .y_stride = sa.INDEX }, 1);
            try s.sync("attn in");
            try s.c.dispatch(&p.prep, &.{ w.proj, a.norm, s.r.rope, w.prm, w.query, a.keys, a.values }, eps, .{ 9, s.n, 1 });
            try s.c.dispatch(&p.index_query, &.{ w.index, a.index_norm, s.r.rope, w.prm, w.index_query }, eps, .{ 4, s.n, 1 });
            try s.c.dispatch(&p.index_pool, &.{ w.index, a.index_norm, s.r.rope, w.prm, a.tail, a.pool }, bytesOf(&sa.PoolPush{ .n_tok = s.n, .eps = s.m.spec.rms_eps }), .{ s.n / 4 + 1, 1, 1 });
            try s.sync("attn prep");
            try s.c.dispatch(&p.select, &.{ w.index_query, a.pool, w.prm, w.scores, w.selected }, bytesOf(&sa.SelectPush{ .cap = s.m.opts.context / sa.BLOCK }), .{ s.n, 1, 1 });
            try s.c.dispatch(&p.index_tail, &.{ w.index, w.prm, a.tail }, bytesOf(&sa.TokPush{ .n_tok = s.n }), .{ 1, 1, 1 });
            try s.sync("attn select");
            try s.c.dispatch(&p.attend, &.{ w.query, a.keys, a.values, w.selected, w.prm, w.proj, w.heads }, &.{}, .{ HK, s.n, 1 });
            try s.sync("attn");
            try s.product(.{ .ty = undefined, .k = s.k() }, a.out, w.heads, w.out, .{ .n_tok = s.n, .rows = EMBD }, 1);
        }

        fn experts(s: *Recorder, b: *const Block) !void {
            const w = s.w;
            const p = &s.r.pipes;
            const single = s.n == 1;
            const kx: u32 = if (single) 1 else BATCH_K_EXPERT;
            const sh = mm.Options{ .ty = b.shared_in.ty, .mode = .expert_in, .k = s.k(), .group = .dense };
            try s.product(.{ .ty = undefined, .k = s.k() }, b.router, w.x, w.logit, .{ .n_tok = s.n, .rows = moe.EXPERTS + 1, .y_stride = moe.LOGITS }, 1);
            try s.c.dispatch(try s.pipeline(sh), &.{ b.shared_in.data, b.shared_in.head, w.x, w.shared_hidden, w.groups, w.list }, bytesOf(&mm.Push{ .n_tok = s.n, .rows = HID, .y_stride = HID }), mm.groups(sh, HID, s.n, 1));
            try s.sync("router");
            try s.c.dispatch(if (single) &p.topk else &p.topk_lists, &.{ w.logit, w.list, w.weight, w.count }, bytesOf(&moe.TopKPush{ .cap = s.n }), .{ s.n, 1, 1 });
            try s.product(.{ .ty = undefined, .cols = 256, .k = s.k() }, b.shared_out, w.shared_hidden, w.shared, .{ .n_tok = s.n, .rows = EMBD, .x_stride = HID }, 1);
            try s.sync("topk");
            const oi = mm.Options{ .ty = b.experts_in.ty, .mode = .expert_in, .k = kx, .group = if (single) .single else .lists };
            const oo = mm.Options{ .ty = b.experts_out.ty, .mode = .expert_out, .cols = 256, .k = kx, .rows_per_wg = 64, .group = oi.group };
            const pin = try s.pipeline(oi);
            const pout = try s.pipeline(oo);
            const gi = mm.groups(oi, HID, 1, 1)[0];
            const go = mm.groups(oo, EMBD, 1, 1)[0];
            const bi = [_]Span{ b.experts_in.data, b.experts_in.head, w.x, w.hidden, w.groups, w.list };
            const bo = [_]Span{ b.experts_out.data, b.experts_out.head, w.hidden, w.expert, w.groups, w.list };
            const push_in = mm.Push{ .n_tok = s.n, .rows = HID, .y_stride = HID, .aux = s.n };
            const push_out = mm.Push{ .n_tok = s.n, .rows = EMBD, .x_stride = HID, .aux = s.n };
            if (single) {
                try s.c.dispatch(pin, &bi, bytesOf(&push_in), .{ gi, moe.USED, 1 });
                try s.sync("experts in");
                try s.c.dispatch(pout, &bo, bytesOf(&push_out), .{ go, moe.USED, 1 });
            } else {
                try s.c.dispatch(&p.plan, &.{ w.count, w.groups }, bytesOf(&moe.PlanPush{ .in_groups = gi, .out_groups = go }), .{ 1, 1, 1 });
                s.c.barrier();
                try s.c.mark("topk");
                try s.c.dispatchIndirect(pin, &bi, bytesOf(&push_in), w.groups);
                try s.sync("experts in");
                try s.c.dispatchIndirect(pout, &bo, bytesOf(&push_out), w.groups.sub(16, 16));
            }
            try s.sync("experts out");
            try s.c.dispatch(&p.mix, &.{ w.logit, w.weight, w.expert, w.shared, w.out }, &.{}, .{ s.n, 1, 1 });
            try s.sync("mix");
        }

        fn inject(s: *Recorder, x: *const Ngram) !void {
            const w = s.w;
            try s.product(.{ .ty = undefined, .k = s.k() }, x.key, w.ngram, w.key, .{ .n_tok = s.n, .rows = STREAMS, .y_stride = STREAMS }, 1);
            try s.product(.{ .ty = undefined, .k = s.k() }, x.value, w.ngram, w.value, .{ .n_tok = s.n, .rows = EMBD }, 1);
            try s.sync("ngram");
            try s.c.dispatch(&s.r.pipes.ngram_gate, &.{ w.key, w.value, w.res, x.norms, w.ngate, w.npart }, bytesOf(&ng.GatePush{ .eps = s.m.spec.rms_eps }), .{ s.n, 1, 1 });
            try s.sync("ngram");
            try s.c.dispatch(&s.r.pipes.ngram_conv, &.{ w.res, w.value, w.ngate, w.npart, x.taps, x.hist }, bytesOf(&ng.ConvPush{ .n_tok = s.n }), .{ STREAMS / 4 / 64, 1, 1 });
            try s.sync("ngram");
        }
    };

    /// Tokens per workgroup in batched products.
    const BATCH_K = 4;
    const BATCH_K_EXPERT = 4;

    fn record(self: *Model, g: usize, c: *tp.Cmd, shape: Shape) !u32 {
        const r = &self.ranks[g];
        const w = &r.work;
        const n = shape.n;
        var s = Recorder{ .m = self, .g = g, .r = r, .c = c, .w = w, .n = n };
        try c.begin();
        c.copy(r.input.sub(0, 16), w.prm);
        c.copy(r.input.sub(EMB_AT, n * EMBD * 4), w.emb);
        c.copy(r.input.sub(NGRAM_AT, n * EMBD * 4), w.ngram);
        c.barrier();
        try c.mark("input");
        const combine_norm = if (s.precision() == .half) &r.pipes.combine_norm_half else &r.pipes.combine_norm;
        const combine = if (s.precision() == .half) &r.pipes.combine_half else &r.pipes.combine;
        for (r.blocks, 0..) |*b, i| {
            if (i == 0) {
                if (b.ngram != null) return error.UnsupportedShape;
                try s.streams(&r.pipes.init_norm, w.emb, b.mix.gamma, 0, n);
            } else if (b.ngram) |*x| {
                try s.streams(combine, w.out, b.mix.gamma, 0, n);
                try s.inject(x);
                try s.streams(&r.pipes.norm, w.out, b.mix.gamma, 0, n);
            } else try s.streams(combine_norm, w.out, b.mix.gamma, 0, n);
            try s.mixStreams(&b.mix, hyper.LOW, n);
            switch (b.mixer) {
                .recurrent => |*d| try s.recurrent(d),
                .attention => |*a| try s.attention(a),
            }
            try s.reduce();
            if (self.trace_ops == s.op) return s.stop();
            // Without logits, the last expert layer has no effect on any state.
            if (i + 1 == r.blocks.len and !shape.logits) break;
            try s.streams(combine_norm, w.out, b.ffn.gamma, 0, n);
            try s.mixStreams(&b.ffn, hyper.LOW, n);
            try s.experts(b);
            try s.reduce();
            if (self.trace_ops == s.op) return s.stop();
        }
        if (shape.logits) {
            try s.streams(combine_norm, w.out, r.head.gamma, n - 1, 1);
            try s.mixStreams(&r.head, LOW, 1);
            const half = self.n_vocab / 2;
            try s.product(.{ .ty = undefined, .k = 1 }, r.output, w.x, w.vocab, .{ .n_tok = 1, .rows = half }, 1);
            c.barrier();
            c.copy(w.vocab.sub(0, half * 4), r.logits.sub(g * half * 4, half * 4));
            c.barrier();
            try c.mark("output");
        }
        try c.end();
        return s.op;
    }

    // --- evaluation --------------------------------------------------------------------------------------------------

    pub fn position(self: *const Model) usize {
        return self.tokens.items.len;
    }

    pub fn logits(self: *const Model) []f32 {
        return self.host_logits.slice(f32, 0, self.n_vocab);
    }

    fn fillInput(self: *Model, toks: []const u32) !void {
        const pos = self.position();
        self.input.slice(u32, 0, 4)[0] = @intCast(pos);
        const emb = self.input.slice(f32, EMB_AT, toks.len * EMBD);
        const ngr = self.input.slice(f32, NGRAM_AT, toks.len * EMBD);
        const row = pack.nativeBytes(self.embed_type, EMBD);
        const dim: usize = self.ngrams.dim;
        const cell = pack.nativeBytes(self.table_type, dim);
        try self.tokens.appendSlice(self.gpa, toks);
        errdefer self.tokens.shrinkRetainingCapacity(pos);
        const all = self.tokens.items;
        var cells: [spec.NgramSpec.MAX_HEADS]u64 = undefined;
        const heads = self.ngrams.heads();
        for (toks, 0..) |t, i| {
            if (t >= self.n_vocab) return error.InvalidToken;
            try quant.dequantRow(self.embed_type, self.embeddings[t * row ..][0..row], emb[i * EMBD ..][0..EMBD]);
            const p = pos + i;
            self.ngrams.rows(.{ t, if (p > 0) all[p - 1] else null, if (p > 1) all[p - 2] else null }, &cells);
            for (cells[0..heads], 0..) |c, h| {
                try quant.dequantRow(self.table_type, self.table[@as(usize, @intCast(c)) * cell ..][0..cell], ngr[i * EMBD + h * dim ..][0..dim]);
            }
        }
    }

    fn step(self: *Model, toks: []const u32, want_logits: bool) !void {
        const shape = Shape{ .n = @intCast(toks.len), .logits = want_logits };
        const rec = &self.recordings[if (toks.len == 1 and want_logits) 0 else if (toks.len == MAX_BATCH and !want_logits) 1 else 2];
        if (!std.meta.eql(rec.shape, @as(?Shape, shape))) {
            rec.shape = null;
            for (0..2) |g| rec.ops = try self.record(g, &rec.cmd[g], shape);
            rec.shape = shape;
        }
        try self.fillInput(toks);
        errdefer {
            // The recurrent state is no longer known; start over on the next request.
            self.tokens.clearRetainingCapacity();
            @memset(self.saved, null);
            self.dirty = true;
        }
        try self.ar.arm(rec.ops);
        try rec.cmd[0].submit();
        try rec.cmd[1].submit();
        const relayed = self.ar.relay(self.io, rec.ops);
        try rec.cmd[0].wait();
        try rec.cmd[1].wait();
        try relayed;
    }

    /// Appends tokens to the sequence. Afterwards `logits()` holds the prediction after the last one, if requested.
    pub fn eval(self: *Model, toks: []const u32, want_logits: bool) !void {
        if (toks.len == 0) return error.EmptyBatch;
        if (self.position() + toks.len > self.opts.context) return error.ContextFull;
        if (self.dirty) return error.StateLost;
        var at: usize = 0;
        while (at < toks.len) {
            const n = @min(toks.len - at, MAX_BATCH);
            try self.step(toks[at..][0..n], want_logits and at + n == toks.len);
            at += n;
        }
    }

    /// Forgets the sequence.
    pub fn reset(self: *Model) !void {
        for (&self.gpus, &self.ranks) |*g, *r| {
            try g.clear(r.recurrent);
            try g.clear(r.work.count);
        }
        self.tokens.clearRetainingCapacity();
        @memset(self.saved, null);
        self.dirty = false;
    }

    fn copyState(self: *Model, slot: usize, restore: bool) !void {
        for (&self.gpus, &self.ranks) |*g, *r| {
            const there = r.checkpoints.sub(slot * r.recurrent.len, r.recurrent.len);
            try g.copyNow(if (restore) there else r.recurrent, if (restore) r.recurrent else there);
        }
    }

    /// Remembers the state at the current position, replacing the least recently used checkpoint when full.
    pub fn save(self: *Model) !void {
        if (self.saved.len == 0 or self.position() == 0) return;
        self.save_clock += 1;
        var slot: usize = 0;
        for (self.saved, 0..) |s, i| {
            if (s != null and s.?.len == self.position()) {
                self.saved[i].?.clock = self.save_clock;
                return;
            }
            if (self.saved[slot] != null and (s == null or s.?.clock < self.saved[slot].?.clock)) slot = i;
        }
        self.saved[slot] = null;
        try self.copyState(slot, false);
        self.saved[slot] = .{ .len = self.position(), .clock = self.save_clock };
    }

    /// Rewinds to the longest reusable prefix of `want`, always leaving at least one token to evaluate. Returns its
    /// length. Attention caches only grow, so a checkpoint is valid while the sequence still starts with its tokens.
    pub fn rewind(self: *Model, want: []const u32) !usize {
        const have = self.tokens.items;
        var common: usize = 0;
        while (common < have.len and common < want.len and have[common] == want[common]) common += 1;
        if (!self.dirty and common == have.len and common < want.len) return common;
        common = @min(common, want.len -| 1);
        var best: ?usize = null;
        for (self.saved, 0..) |s, i| if (s != null and s.?.len <= common and (best == null or s.?.len > self.saved[best.?].?.len)) {
            best = i;
        };
        const slot = best orelse {
            try self.reset();
            return 0;
        };
        try self.copyState(slot, true);
        self.save_clock += 1;
        const len = self.saved[slot].?.len;
        self.saved[slot].?.clock = self.save_clock;
        for (self.saved) |*s| if (s.* != null and s.*.?.len > len) {
            s.* = null;
        };
        self.tokens.shrinkRetainingCapacity(len);
        return len;
    }

    /// Largest relative difference, after each reduction, between evaluating `toks` in one batch and one by one.
    pub fn verify(self: *Model, toks: []const u32, w: *Io.Writer) !void {
        const probes = [_][]const u8{ "x", "rates", "conv", "heads", "query", "out", "logit", "weight", "expert", "shared" };
        const sizes = [probes.len]usize{ EMBD, HK * 4, HK * 512, EMBD, EMBD, EMBD, moe.EXPERTS + 1, 8, 8 * EMBD, EMBD };
        const strides = [probes.len]usize{ EMBD, HK * 4, HK * 512, EMBD, EMBD, EMBD, moe.LOGITS, 8, 8 * EMBD, EMBD };
        const total = comptime blk: {
            var n: usize = 0;
            for (sizes) |x| n += x;
            break :blk n;
        };
        const seen = try self.gpa.alloc([2][total]f32, 2);
        defer self.gpa.free(seen);
        defer {
            self.trace_ops = null;
            for (&self.recordings) |*r| r.shape = null;
        }
        for (1..2 * self.ranks[0].blocks.len + 1) |op| {
            self.trace_ops = @intCast(op);
            for (0..2) |pass| {
                for (&self.recordings) |*r| r.shape = null;
                try self.reset();
                if (pass == 0) try self.step(toks, false) else for (toks) |t| try self.step(&.{t}, false);
                const last = if (pass == 0) toks.len - 1 else 0;
                for (&self.gpus, &self.ranks, &seen[pass]) |*g, *r, *to| {
                    var at: usize = 0;
                    inline for (probes, sizes, strides) |name, n, stride| {
                        try g.download(@field(r.work, name).sub(last * stride * 4, n * 4), std.mem.sliceAsBytes(to[at..][0..n]));
                        at += n;
                    }
                }
            }
            try w.print("op {d:>2}:", .{op});
            for (0..2) |g| {
                var at: usize = 0;
                for (probes, sizes) |name, n| {
                    var diff: f64 = 0;
                    var norm: f64 = 0;
                    for (seen[0][g][at..][0..n], seen[1][g][at..][0..n]) |a, b| {
                        diff += @as(f64, a - b) * (a - b);
                        norm += @as(f64, b) * b;
                    }
                    at += n;
                    try w.print(" {s} {e:.1}", .{ name, @sqrt(diff / @max(norm, 1e-30)) });
                }
                try w.writeAll(if (g == 0) " |" else "\n");
            }
            try w.flush();
        }
    }

    /// Prints where the GPU time of the last evaluated batch shape went (requires `profile`).
    pub fn report(self: *Model, shape_index: usize, w: *Io.Writer) !void {
        const rec = &self.recordings[shape_index];
        if (rec.shape == null) return;
        const ts = try self.gpa.alloc(u64, 8192);
        defer self.gpa.free(ts);
        for (0..2) |g| {
            const c = &rec.cmd[g];
            const t = try c.timestamps(ts);
            const ns = self.gpus[g].ctx.timestamp_period;
            var names: [48][]const u8 = undefined;
            var sums: [48]f64 = @splat(0);
            var n: usize = 0;
            for (1..t.len) |i| {
                const label = c.labels.items[i];
                const j = for (names[0..n], 0..) |x, j| {
                    if (std.mem.eql(u8, x, label)) break j;
                } else blk: {
                    names[n] = label;
                    n += 1;
                    break :blk n - 1;
                };
                sums[j] += @as(f64, @floatFromInt(t[i] -% t[i - 1])) * ns / 1000;
            }
            try w.print("gpu{d} batch {d}: {d:.0} us total\n", .{ g, rec.shape.?.n, @as(f64, @floatFromInt(t[t.len - 1] -% t[0])) * ns / 1000 });
            for (names[0..n], sums[0..n]) |x, v| try w.print("  {s:<12} {d:>9.0} us\n", .{ x, v });
        }
    }
};

// --- weights ---------------------------------------------------------------------------------------------------------

/// `rows` consecutive destination rows. Per GPU: the first source row and the first column of each half row.
const Piece = struct { src: usize = 0, rows: usize, row: [2]usize, col: [2][2]usize = .{ .{ 0, 0 }, .{ 0, 0 } } };

const Job = union(enum) {
    matrix: struct {
        srcs: []const shards.Located,
        pieces: []const Piece,
        cols: usize,
        /// Column ranges joined into one destination row (1 or 2).
        cuts: usize,
        /// Rows `first..first + rows` of the destination.
        first: usize,
        rows: usize,
        dst: [2]Matrix,
    },
    bytes: struct { src: shards.Located, off: u64, dst: []u8 },
    /// Part of a mapped file to bring into memory.
    pages: struct { src: shards.Located, off: u64, mem: []const u8 },
};

const Loader = struct {
    m: *Model,
    files: *const shards.Shards,
    arena: Allocator,
    jobs: std.ArrayList(Job) = .empty,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    err: ?anyerror = null,
    lock: [2]Io.Mutex = .{ .init, .init },
    /// One reader at a time: interleaved large reads are several times slower on spinning and virtual disks.
    disk: Io.Mutex = .init,
    block: ?usize = null,

    fn tensor(l: *Loader, name: []const u8, dims: []const u64) !shards.Located {
        var buf: [128]u8 = undefined;
        const full = if (l.block) |b| try std.fmt.bufPrint(&buf, "blk.{d}.{s}", .{ b, name }) else name;
        return l.files.expect(full, dims);
    }

    fn matrix(l: *Loader, srcs: []const shards.Located, cols: usize, cuts: usize, pieces: []const Piece) ![2]Matrix {
        const ty = srcs[0].info.ggml_type;
        const lay = pack.layout(ty) orelse return error.UnsupportedQuant;
        for (srcs) |s| if (s.info.ggml_type != ty) return error.MixedTypes;
        var rows: usize = 0;
        for (pieces) |p| rows += p.rows;
        var dst: [2]Matrix = undefined;
        for (&dst, &l.m.gpus) |*d, *g| d.* = .{
            .ty = ty,
            .data = try g.alloc(lay.dataWords(rows, cols) * 4),
            .head = try g.alloc(lay.headWords(rows, cols) * 4),
        };
        // Slices of about 16 MiB keep the loader's own memory small.
        const own = try l.arena.dupe(shards.Located, srcs);
        const most = @max(64, (16 << 20) / (4 * (lay.dataWords(1, cols) + lay.headWords(1, cols))));
        var first: usize = 0;
        var i: usize = 0;
        var used: usize = 0; // rows of pieces[i] already assigned
        while (first < rows) {
            var part: std.ArrayList(Piece) = .empty;
            var n: usize = 0;
            while (n < most and i < pieces.len) {
                var p = pieces[i];
                const take = @min(p.rows - used, most - n);
                for (&p.row) |*r| r.* += used;
                p.rows = take;
                try part.append(l.arena, p);
                n += take;
                used += take;
                if (used == pieces[i].rows) {
                    i += 1;
                    used = 0;
                }
            }
            try l.jobs.append(l.m.gpa, .{ .matrix = .{ .srcs = own, .pieces = part.items, .cols = cols, .cuts = cuts, .first = first, .rows = n, .dst = dst } });
            first += n;
        }
        return dst;
    }

    /// File position of a job's first read; jobs run in this order to keep the disk sequential.
    fn place(job: Job) [2]u64 {
        return switch (job) {
            .bytes => |b| .{ b.src.shard, b.src.offset + b.off },
            .pages => |b| .{ b.src.shard, b.src.offset + b.off },
            .matrix => |x| blk: {
                const s = x.srcs[x.pieces[0].src];
                break :blk .{ s.shard, s.offset + x.pieces[0].row[0] * pack.nativeBytes(s.info.ggml_type, @intCast(s.info.dims[0])) };
            },
        };
    }

    fn earlier(_: void, a: Job, b: Job) bool {
        const x = place(a);
        const y = place(b);
        return if (x[0] != y[0]) x[0] < y[0] else x[1] < y[1];
    }

    fn bulk(l: *Loader, src: shards.Located, dst: []u8) !void {
        const chunk = 64 << 20;
        var off: usize = 0;
        while (off < dst.len) : (off += chunk) {
            const n = @min(chunk, dst.len - off);
            try l.jobs.append(l.m.gpa, .{ .bytes = .{ .src = src, .off = off, .dst = dst[off..][0..n] } });
        }
    }

    fn resident(l: *Loader, src: shards.Located, mem: []const u8) !void {
        const chunk = 64 << 20;
        var off: usize = 0;
        while (off < mem.len) : (off += chunk) {
            const n = @min(chunk, mem.len - off);
            try l.jobs.append(l.m.gpa, .{ .pages = .{ .src = src, .off = off, .mem = mem[off..][0..n] } });
        }
    }

    /// A small tensor decoded to FP32 (arena memory).
    fn floats(l: *Loader, name: []const u8, dims: []const u64) ![]f32 {
        const t = try l.tensor(name, dims);
        const raw = try l.m.gpa.alloc(u8, @intCast(t.bytes));
        defer l.m.gpa.free(raw);
        try l.files.read(t, 0, raw);
        const out = try l.arena.alloc(f32, @intCast(try t.info.elementCount()));
        switch (t.info.ggml_type) {
            .f32 => @memcpy(std.mem.sliceAsBytes(out), raw),
            .f16 => for (out, 0..) |*o, i| {
                o.* = @as(f16, @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)));
            },
            else => return error.UnsupportedQuant,
        }
        return out;
    }

    fn put(l: *Loader, g: usize, x: []const f32) !Span {
        const s = try l.m.gpus[g].alloc(x.len * 4);
        try l.m.gpus[g].upload(s, std.mem.sliceAsBytes(x));
        return s;
    }

    /// Depthwise filters as `[channel/4][tap]` vectors for the listed channel ranges.
    fn taps(l: *Loader, g: usize, w: []const f32, starts: []const usize, len: usize) !Span {
        const out = try l.m.gpa.alloc(f32, starts.len * len * 4);
        defer l.m.gpa.free(out);
        for (0..starts.len * len) |ch| for (0..4) |tap| {
            out[(ch / 4) * 16 + tap * 4 + ch % 4] = w[(starts[ch / len] + ch % len) * 4 + tap];
        };
        return l.put(g, out);
    }

    fn hyperGate(l: *Loader, comptime prefix: []const u8, comptime down: []const u8, rows: u32) ![2]Hyper {
        const gamma = try l.floats(prefix ++ "_norm.weight", &.{STREAMS});
        const d = try l.tensor(prefix ++ "_" ++ down ++ ".weight", &.{ STREAMS, rows });
        const u = try l.tensor(prefix ++ "_up.weight", &.{ LOW, STREAMS });
        var pieces: [4]Piece = undefined;
        for (&pieces, 0..) |*p, s| p.* = .{ .rows = rows, .row = .{ 0, 0 }, .col = @splat(.{ s * EMBD, 0 }) };
        const down_m = try l.matrix(&.{d}, EMBD, 1, &pieces);
        const up_m = try l.matrix(&.{u}, LOW, 1, &.{.{ .rows = STREAMS, .row = .{ 0, 0 } }});
        var out: [2]Hyper = undefined;
        for (&out, 0..) |*o, g| o.* = .{ .gamma = try l.put(g, gamma), .down = down_m[g], .up = up_m[g] };
        return out;
    }

    fn plan(l: *Loader) !void {
        const m = l.m;
        const sp = m.spec;
        for (0..m.ranks[0].blocks.len) |i| {
            l.block = i;
            const b = [2]*Block{ &m.ranks[0].blocks[i], &m.ranks[1].blocks[i] };
            if (i == m.ngrams.layer) {
                const key = try l.matrix(&.{try l.tensor("ple_key.weight", &.{ EMBD, STREAMS })}, EMBD, 1, &.{.{ .rows = STREAMS, .row = .{ 0, 0 } }});
                const value = try l.matrix(&.{try l.tensor("ple_value.weight", &.{ EMBD, EMBD })}, EMBD, 1, &.{.{ .rows = EMBD, .row = .{ 0, 0 } }});
                const norms = try l.arena.alloc(f32, 3 * STREAMS);
                inline for (.{ "key", "query", "conv" }, 0..) |name, j| @memcpy(norms[j * STREAMS ..][0..STREAMS], try l.floats("ple_norm_" ++ name ++ ".weight", &.{STREAMS}));
                const w = try l.floats("ple_conv1d.weight", &.{ 4, STREAMS });
                for (b, 0..) |x, g| x.ngram = .{ .key = key[g], .value = value[g], .norms = try l.put(g, norms), .taps = try l.taps(g, w, &.{0}, STREAMS), .hist = undefined };
            }
            const mix = try l.hyperGate("hc_attn", "down_inject", hyper.LOW);
            const ffn = try l.hyperGate("hc_ffn", "down_inject", hyper.LOW);
            for (b, 0..) |x, g| {
                x.mix = mix[g];
                x.ffn = ffn[g];
            }
            if ((i + 1) % sp.full_attention_interval != 0) try l.recurrentMixer(b) else try l.attentionMixer(b);

            // Router rows, then the shared expert's gate.
            const router = try l.matrix(&.{ try l.tensor("ffn_gate_inp.weight", &.{ EMBD, moe.EXPERTS }), try l.tensor("ffn_gate_inp_shexp.weight", &.{EMBD}) }, EMBD, 1, &.{
                .{ .rows = moe.EXPERTS, .row = .{ 0, 0 } },
                .{ .src = 1, .rows = 1, .row = .{ 0, 0 } },
            });
            const pieces = try l.arena.alloc(Piece, 2 * moe.EXPERTS);
            for (pieces, 0..) |*p, j| p.* = .{ .src = j % 2, .rows = HID, .row = .{ j / 2 * 2 * HID, j / 2 * 2 * HID + HID } };
            const ein = try l.matrix(&.{ try l.tensor("ffn_gate_exps.weight", &.{ EMBD, 2 * HID, moe.EXPERTS }), try l.tensor("ffn_up_exps.weight", &.{ EMBD, 2 * HID, moe.EXPERTS }) }, EMBD, 1, pieces);
            const eout = try l.matrix(&.{try l.tensor("ffn_down_exps.weight", &.{ 2 * HID, EMBD, moe.EXPERTS })}, HID, 1, &.{.{ .rows = EMBD * moe.EXPERTS, .row = .{ 0, 0 }, .col = .{ .{ 0, 0 }, .{ HID, 0 } } }});
            const sin = try l.matrix(&.{ try l.tensor("ffn_gate_shexp.weight", &.{ EMBD, 2 * HID }), try l.tensor("ffn_up_shexp.weight", &.{ EMBD, 2 * HID }) }, EMBD, 1, pieces[0..2]);
            const sout = try l.matrix(&.{try l.tensor("ffn_down_shexp.weight", &.{ 2 * HID, EMBD })}, HID, 1, &.{.{ .rows = EMBD, .row = .{ 0, 0 }, .col = .{ .{ 0, 0 }, .{ HID, 0 } } }});
            for (b, 0..) |x, g| {
                x.router = router[g];
                x.experts_in = ein[g];
                x.experts_out = eout[g];
                x.shared_in = sin[g];
                x.shared_out = sout[g];
            }
        }
        l.block = null;
        const head = try l.hyperGate("output_hc", "down", LOW);
        const half = m.n_vocab / 2;
        const out = try l.matrix(&.{try l.tensor("output.weight", &.{ EMBD, m.n_vocab })}, EMBD, 1, &.{.{ .rows = half, .row = .{ 0, half } }});
        for (&m.ranks, 0..) |*r, g| {
            r.head = head[g];
            r.output = out[g];
        }
    }

    /// Key heads `8g..8g+8`; value heads `h` and `16 + h` for each of them.
    fn recurrentMixer(l: *Loader, b: [2]*Block) !void {
        const share = HK * 128; // one run of heads
        const rows = struct {
            fn f(first: usize, n: usize, per_gpu: usize) Piece {
                return .{ .rows = n, .row = .{ first, first + per_gpu } };
            }
        }.f;
        const proj = try l.matrix(&.{try l.tensor("attn_qkv_gate.weight", &.{ EMBD, 12 * share })}, EMBD, 1, &.{
            rows(0, share, share),
            rows(2 * share, share, share),
            rows(4 * share, share, share),
            rows(6 * share, share, share),
            rows(8 * share, share, share),
            rows(10 * share, share, share),
        });
        const rates = try l.matrix(&.{try l.tensor("ssm_beta_alpha.weight", &.{ EMBD, 8 * HK })}, EMBD, 1, &.{ rows(0, HK, HK), rows(2 * HK, HK, HK), rows(4 * HK, HK, HK), rows(6 * HK, HK, HK) });
        const out = try l.matrix(&.{try l.tensor("ssm_out.weight", &.{ 2 * EMBD, EMBD })}, EMBD, 2, &.{.{ .rows = EMBD, .row = .{ 0, 0 }, .col = .{ .{ 0, EMBD }, .{ share, EMBD + share } } }});
        const w = try l.floats("ssm_conv1d.weight", &.{ 4, 8 * share });
        const a = try l.floats("ssm_a", &.{4 * HK});
        const dt = try l.floats("ssm_dt.bias", &.{4 * HK});
        const norm = try l.floats("ssm_norm.weight", &.{128});
        for (b, 0..) |x, g| {
            var ad: [4 * HK]f32 = undefined;
            for (0..2 * HK) |h| {
                const from = (h / HK) * 2 * HK + g * HK + h % HK;
                ad[h] = a[from];
                ad[2 * HK + h] = dt[from];
            }
            x.mixer = .{ .recurrent = .{
                .proj = proj[g],
                .rates = rates[g],
                .out = out[g],
                .taps = try l.taps(g, w, &.{ g * share, (2 + g) * share, (4 + g) * share, (6 + g) * share }, share),
                .a_dt = try l.put(g, &ad),
                .norm = try l.put(g, norm),
                .state = undefined,
                .hist = undefined,
            } };
        }
    }

    /// Query heads `8g..8g+8` with key/value head `g`.
    fn attentionMixer(l: *Loader, b: [2]*Block) !void {
        const q = try l.tensor("attn_q.weight", &.{ EMBD, 4 * EMBD });
        const k = try l.tensor("attn_k.weight", &.{ EMBD, 512 });
        const v = try l.tensor("attn_v.weight", &.{ EMBD, 512 });
        const proj = try l.matrix(&.{ q, k, v }, EMBD, 1, &.{
            .{ .rows = 2 * EMBD, .row = .{ 0, 2 * EMBD } },
            .{ .src = 1, .rows = 256, .row = .{ 0, 256 } },
            .{ .src = 2, .rows = 256, .row = .{ 0, 256 } },
        });
        const index = try l.matrix(&.{ try l.tensor("indexer.q_proj.weight", &.{ EMBD, 512 }), try l.tensor("indexer.k_proj.weight", &.{ EMBD, 128 }) }, EMBD, 1, &.{
            .{ .rows = 512, .row = .{ 0, 0 } },
            .{ .src = 1, .rows = 128, .row = .{ 0, 0 } },
        });
        const out = try l.matrix(&.{try l.tensor("attn_output.weight", &.{ 2 * EMBD, EMBD })}, EMBD, 1, &.{.{ .rows = EMBD, .row = .{ 0, 0 }, .col = .{ .{ 0, 0 }, .{ EMBD, 0 } } }});
        const norm = try std.mem.concat(l.arena, f32, &.{ try l.floats("attn_q_norm.weight", &.{256}), try l.floats("attn_k_norm.weight", &.{256}) });
        const index_norm = try std.mem.concat(l.arena, f32, &.{ try l.floats("indexer.q_norm.weight", &.{128}), try l.floats("indexer.k_norm.weight", &.{128}) });
        for (b, 0..) |x, g| x.mixer = .{ .attention = .{
            .proj = proj[g],
            .index = index[g],
            .out = out[g],
            .norm = try l.put(g, norm),
            .index_norm = try l.put(g, index_norm),
            .keys = undefined,
            .values = undefined,
            .pool = undefined,
            .tail = undefined,
        } };
    }

    fn run(l: *Loader, wanted: usize) !void {
        std.mem.sort(Job, l.jobs.items, {}, earlier);
        const n = @max(1, @min(wanted, std.Thread.getCpuCount() catch 1));
        const threads = try l.arena.alloc(std.Thread, n);
        var started: usize = 0;
        defer for (threads[0..started]) |t| t.join();
        while (started < n) : (started += 1) threads[started] = std.Thread.spawn(.{}, worker, .{l}) catch |e| {
            if (started == 0) return e;
            break;
        };
        for (threads[0..started]) |t| t.join();
        started = 0;
        if (l.err) |e| return e;
    }

    fn read(l: *Loader, t: shards.Located, off: u64, out: []u8) !void {
        l.disk.lockUncancelable(l.m.io);
        defer l.disk.unlock(l.m.io);
        try l.files.read(t, off, out);
    }

    fn worker(l: *Loader) void {
        while (!l.failed.load(.acquire)) {
            const i = l.next.fetchAdd(1, .monotonic);
            if (i >= l.jobs.items.len) return;
            l.execute(l.jobs.items[i]) catch |e| {
                if (!l.failed.swap(true, .acq_rel)) l.err = e;
                return;
            };
        }
    }

    fn execute(l: *Loader, job: Job) !void {
        switch (job) {
            .bytes => |b| try l.read(b.src, b.off, b.dst),
            .pages => |p| {
                // Large sequential reads fill the file cache far faster than page faults; the mapping shares its pages.
                const buf = try std.heap.page_allocator.alloc(u8, 16 << 20);
                defer std.heap.page_allocator.free(buf);
                var off: usize = 0;
                while (off < p.mem.len) : (off += buf.len) try l.read(p.src, p.off + off, buf[0..@min(buf.len, p.mem.len - off)]);
                var sum: u8 = 0;
                off = 0;
                while (off < p.mem.len) : (off += std.heap.page_size_min) sum +%= p.mem[off];
                std.mem.doNotOptimizeAway(sum);
            },
            .matrix => |x| {
                const gpa = std.heap.page_allocator;
                const ty = x.dst[0].ty;
                // Source rows needed per GPU; overlapping ranges are read once.
                var lo: [2][3]usize = @splat(@splat(std.math.maxInt(usize)));
                var hi: [2][3]usize = @splat(@splat(0));
                for (x.pieces) |p| for (0..2) |g| {
                    lo[g][p.src] = @min(lo[g][p.src], p.row[g]);
                    hi[g][p.src] = @max(hi[g][p.src], p.row[g] + p.rows);
                };
                var raw: [2][3][]u8 = @splat(@splat(&.{}));
                defer for (0..3) |i| {
                    if (raw[1][i].len > 0 and raw[1][i].ptr != raw[0][i].ptr) gpa.free(raw[1][i]);
                    if (raw[0][i].len > 0) gpa.free(raw[0][i]);
                };
                for (x.srcs, 0..) |s, i| {
                    if (hi[0][i] == 0) continue;
                    const stride = pack.nativeBytes(ty, @intCast(s.info.dims[0]));
                    if (lo[0][i] <= hi[1][i] and lo[1][i] <= hi[0][i]) {
                        lo[0][i] = @min(lo[0][i], lo[1][i]);
                        lo[1][i] = lo[0][i];
                        raw[0][i] = try gpa.alloc(u8, (@max(hi[0][i], hi[1][i]) - lo[0][i]) * stride);
                        try l.read(s, lo[0][i] * stride, raw[0][i]);
                        raw[1][i] = raw[0][i];
                    } else for (0..2) |g| {
                        raw[g][i] = try gpa.alloc(u8, (hi[g][i] - lo[g][i]) * stride);
                        try l.read(s, lo[g][i] * stride, raw[g][i]);
                    }
                }
                const lay = pack.layout(ty).?;
                const part = x.cols / x.cuts;
                const dw = lay.dataWords(1, part);
                const hw = lay.headWords(1, part);
                const nb = pack.nativeBytes(ty, part);
                const data = try gpa.alloc(u32, lay.dataWords(x.rows, x.cols));
                defer gpa.free(data);
                const head = try gpa.alloc(u32, @max(1, lay.headWords(x.rows, x.cols)));
                defer gpa.free(head);
                for (0..2) |g| {
                    var at: usize = 0;
                    for (x.pieces) |p| {
                        const stride = pack.nativeBytes(ty, @intCast(x.srcs[p.src].info.dims[0]));
                        for (0..p.rows) |r| for (0..x.cuts) |c| {
                            const from = (p.row[g] - lo[g][p.src] + r) * stride + pack.nativeBytes(ty, p.col[g][c]);
                            try pack.packRow(ty, raw[g][p.src][from..][0..nb], part, data[at * dw ..][0..dw], head[at * hw ..][0..hw]);
                            at += 1;
                        };
                    }
                    l.lock[g].lockUncancelable(l.m.io);
                    defer l.lock[g].unlock(l.m.io);
                    const skip = x.first * x.cuts * 4;
                    try l.m.gpus[g].upload(x.dst[g].data.sub(skip * dw, data.len * 4), std.mem.sliceAsBytes(data));
                    if (hw > 0) try l.m.gpus[g].upload(x.dst[g].head.sub(skip * hw, head.len * 4), std.mem.sliceAsBytes(head));
                }
            },
        }
    }
};

/// Reserves physical memory for `bytes` of mapped pages: Windows never trims a process below a hard minimum working set.
/// (`VirtualLock` would charge the pages to the commit limit as well.)
fn reserveResident(bytes: usize) void {
    if (builtin.os.tag != .windows) return;
    const win = struct {
        extern "kernel32" fn SetProcessWorkingSetSizeEx(*anyopaque, usize, usize, u32) callconv(.winapi) i32;
    };
    const process: *anyopaque = @ptrFromInt(std.math.maxInt(usize));
    const hard_min_soft_max = 0x1 | 0x8;
    if (win.SetProcessWorkingSetSizeEx(process, bytes + (1 << 30), bytes + (4 << 30), hard_min_soft_max) == 0)
        std.debug.print("note: cannot reserve a working set; the n-gram table may be paged out\n", .{});
}
