//! Runtime for hybrid Gated DeltaNet / indexed-attention mixture-of-experts models with four-stream hyper-connections and
//! hashed n-gram embeddings, on two GPUs or one.
//!
//! The model is split into two shares: attention and DeltaNet heads, the hidden units of every expert, and the output rows.
//! With two GPUs, each has one share. The residual streams, hyper-connection gates, router, block indexer and n-gram
//! injection are computed on both, bit for bit equal, so only the 2048-wide output of each mixer and each expert layer is
//! reduced (two reductions per block).
//!
//! A single GPU computes both shares, with the same kernels, and everything else once. Their outputs are added where the
//! peer's would be, without any exchange. Experts that do not fit into its memory stay in pinned host memory (see
//! `expert_placement`), where shaders read what they need over PCIe. The CPU takes no part in it. (Copying a block's experts to
//! the GPU first was slower for every batch size on an RTX 2080 Ti.)
//!
//! A run can count how often each expert is used and save that as a profile. A later run on a single GPU then pins the
//! experts that were used most. Only the places of the weights change: experts are selected and added up as before.
//!
//! The n-gram table stays on the host, mapped from its file and kept resident: a token needs only 16 rows of it. (A
//! private copy would count against the Windows commit limit, which all GPU allocations share.) Token embeddings stay there
//! too and are decoded on the CPU. Weights are repacked losslessly while loading.
//!
//! Command buffers are recorded once per batch shape. Positions come from a small input buffer, so the decode buffer is
//! resubmitted unchanged for every token.
//!
//! Speculative decoding: `Stream.advance` evaluates a token together with a few guessed successors, taken from an earlier
//! occurrence of the same text or from the model's own next-token draft block. Predictions of the wrong guesses are
//! dropped, so results equal those of token-by-token evaluation. Caches are indexed by position and recurrent state is
//! kept after each token of such a batch, so taking tokens back only changes an index.
//!
//! Several threads can each continue a text of their own (`Model.open`). They take turns with the GPUs for batches of a
//! prompt, and their next tokens share one batch, which loads the weights once for all of them. Kernels treat a token the
//! same wherever it is in a batch, so the results do not depend on what else runs.
//!
//! Prompts with a common beginning evaluate it once, even if they arrive together: `Model.start` waits for the state that
//! another stream is about to reach, then copies it with the attention caches to a sequence of its own.
//!
//! A state adapter (see `state_adapter`) edits the recurrent state of a stream once, on the GPU (`Stream.steer`). What
//! follows is never saved, so later texts only reuse what the unedited model computed.
const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("../format/gguf.zig");
const pack = @import("../format/quant_pack.zig");
const quant = @import("../format/quant.zig");
const shards = @import("../format/shards.zig");
const bpe = @import("../text/bpe.zig");
const spec = @import("spec.zig");
const expert_placement = @import("expert_placement.zig");
const guess_policy = @import("guess_policy.zig");
const prefix_cache = @import("prefix_cache.zig");
const state_adapter = @import("state_adapter.zig");
const tp = @import("../vk/tp.zig");
const mm = @import("../kernels/packed_matmul.zig");
const tm = @import("../kernels/tile_matmul.zig");
const hyper = @import("../kernels/hyper_conn.zig");
const moe = @import("../kernels/moe.zig");
const dn = @import("../kernels/deltanet_batch.zig");
const sa = @import("../kernels/sparse_attn.zig");
const ng = @import("../kernels/ngram_gate.zig");
const dh = @import("../kernels/draft_head.zig");
const se = @import("../kernels/state_edit.zig");
const batch_rows = @import("../kernels/batch_rows.zig");
const Allocator = std.mem.Allocator;
const Type = gguf.GgmlType;
const Span = tp.Span;
const Io = std.Io;
const bytesOf = std.mem.asBytes;

pub const MAX_BATCH = 1024;
const EMBD = 2048;
const STREAMS = 4 * EMBD;
const LOW = 256;
const HK = 8; // key heads per share
const TOPK = 512; // attention blocks
const KV_ROWS = 512; // key and value rows per share
const HID = 256; // hidden units per share of every expert
const VH = 2 * HK; // value heads per share
const HD = 128; // keys and values of a head
/// Largest batch evaluated token by token as far as state and predictions are concerned, if there is memory for a version
/// of the recurrent state per token (see `Model.track`). Only repeated text supplies that many guesses.
pub const MAX_TRACK = 32;
/// Such batches always have room for this many tokens. Other batches of up to this size use the same kernels.
const FEW = 8;
/// Most texts continued at the same time.
pub const MAX_STREAMS = 4;
/// Versions of the recurrent state: a stream keeps one for each token of its last batch that it may still go on from, and
/// each other stream needs one.
const MAX_SLOTS = MAX_TRACK + MAX_STREAMS - 1;
/// First row of `Work.hidden` for the draft block's own output, one for each stream.
const DRAFT_ROW = MAX_SLOTS;
/// The draft block only proposes tokens below this ID: rarer ones are not worth the bandwidth of their output rows.
const DRAFT_VOCAB = 65536;
const PICK_BYTES = dh.PICK * 4;
const Row = batch_rows.Row;

pub const Options = struct {
    /// One adapter index, or two different ones: each GPU waits inside its command buffer for the other's results. Only
    /// used while loading.
    gpus: []const usize = &.{ 0, 1 },
    /// Most device memory in MiB to allocate on a single GPU. Without a limit it is what the driver says is available, less
    /// `DEVICE_RESERVE`.
    vram_mb: ?u32 = null,
    /// Positions of each sequence.
    context: u32 = 16384,
    /// Sequences whose attention caches are kept, fewer if memory is short. Up to `MAX_STREAMS` of them can be continued at
    /// the same time.
    sequences: u32 = 4,
    /// Saved recurrent states, shared by all sequences.
    checkpoints: u32 = 12,
    /// Evaluate only the first blocks (debugging).
    blocks: ?u32 = null,
    profile: bool = false,
    loaders: usize = 6,
    /// Most tokens guessed at once by the draft block, up to 7, and from repeated text, up to 31 (0 disables either). By
    /// default, there are more than 7 from repeated text if memory is left over for the additional states.
    draft: u32 = FEW - 1,
    lookup: ?u32 = null,
    /// Evaluate prompts with cooperative matrices, which round inputs and weights to FP16.
    matrices: bool = true,
    /// How the GPUs wait for each other. Events are much faster where the driver supports setting them late, but Vulkan does
    /// not allow it.
    sync: tp.Sync = .submit,
    /// Profile of an earlier run (see `saveProfile`) that decides which experts a single GPU keeps in its memory. Without
    /// one, each block keeps its first ones.
    expert_profile: ?[]const u8 = null,
    /// Where `saveProfile` writes how often this run used each expert.
    save_expert_profile: ?[]const u8 = null,
    /// Learned edit of the recurrent state (see `state_adapter`), and its strength for texts that ask for no other.
    state_adapter: ?[]const u8 = null,
    state_strength: f32 = 1,
};

const Matrix = struct { data: Span = .{}, head: Span = .{}, ty: Type = .f32 };
const Hyper = struct { gamma: Span, down: Matrix, up: Matrix };
const Recurrent = struct { proj: Matrix, rates: Matrix, taps: Span, a_dt: Span, norm: Span, out: Matrix, state: Span, hist: Span };
/// Queries are a matrix of their own, because files often store them in another format than keys and values.
const Attention = struct { query: Matrix, kv: Matrix, index: Matrix, norm: Span, index_norm: Span, out: Matrix, keys: Span, values: Span, pool: Span, tail: Span };
const Ngram = struct { key: Matrix, value: Matrix, norms: Span, taps: Span, hist: Span };

const Experts = struct { in: Matrix = .{}, out: Matrix = .{} };

const Block = struct {
    ngram: ?Ngram = null,
    mix: Hyper = undefined,
    ffn: Hyper = undefined,
    mixer: union(enum) { recurrent: Recurrent, attention: Attention } = undefined,
    router: Matrix = undefined,
    /// Weights in the first `pinned` places are in device memory, and the others in host memory.
    pinned: u32 = moe.EXPERTS,
    /// Place of each expert's weights, and how often each was used, if `Model.profiled`.
    slots: Span = .{},
    uses: Span = .{},
    hot: Experts = .{},
    cold: Experts = .{},
    shared_in: Matrix = undefined,
    shared_out: Matrix = undefined,
};

/// Next-token draft block. Its input joins the residual streams of one token with the embedding of the next.
const Draft = struct { block: Block = .{}, norms: Span = .{}, embed: Matrix = .{}, hidden: Matrix = .{}, head: Hyper = undefined };

const Fixed = struct {
    draft_input: tp.Pipeline,
    draft_join: tp.Pipeline,
    draft_keys: tp.Pipeline,
    draft_pick: tp.Pipeline,
    keep: tp.Pipeline,
    emit: tp.Pipeline,
    conv_track: tp.Pipeline,
    state_track: tp.Pipeline,
    ngram_conv_track: tp.Pipeline,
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
    mix_parts: tp.Pipeline,
    conv: tp.Pipeline,
    state: tp.Pipeline,
    gate: tp.Pipeline,
    prep: tp.Pipeline,
    index_query: tp.Pipeline,
    index_pool: tp.Pipeline,
    index_tail: tp.Pipeline,
    score: tp.Pipeline,
    select: tp.Pipeline,
    attend: tp.Pipeline,
    attend_parts: tp.Pipeline,
    attend_join: tp.Pipeline,
    attend_batch: tp.Pipeline,
    ngram_gate: tp.Pipeline,
    ngram_conv: tp.Pipeline,
    low: tp.Pipeline,
    plan_tiled: tp.Pipeline,
};

/// Per-batch scratch of a share, sized for `MAX_BATCH` tokens. Buffers that are never needed at the same time overlap:
/// - those of a mixer (`proj`, `conv`, `heads`, `scores`), the normalised streams (`xn`), those of the experts (`expert`),
///   of the n-gram injection (`key`, `npart`) and of the draft input (`draft_*`)
/// - the input `x` of a stage and its output `out`
/// - `query` of a mixer, `shared` of the experts and `value` of the n-gram injection
/// - `expert_hidden` of the experts, `rates` of recurrent mixers and the index buffers (`index`, `index_query`, `selected`)
///   of attention
const Work = struct {
    prm: Span,
    emb: Span,
    ngram: Span,
    res: Span,
    xn: Span,
    part: Span,
    low: Span,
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
    expert_hidden: Span,
    expert: Span,
    shared_hidden: Span,
    shared: Span,
    key: Span,
    value: Span,
    ngate: Span,
    npart: Span,
    vocab: Span,
    /// Residual streams after the last block that go with each version of the recurrent state, then the draft block's own.
    hidden: Span,
    draft_embed: Span,
    draft_hidden: Span,
};

const Product = union(enum) { packed_: mm.Options, tiled: tm.Options };

/// One share of the model and what its GPU needs to compute it. On a single GPU, the second share uses the first one's
/// copies of everything that is not split.
const Rank = struct {
    blocks: []Block,
    head: Hyper = undefined,
    output: Matrix = undefined,
    rope: Span = undefined,
    draft: ?Draft = null,
    /// `Model.n_slot` versions of the recurrent state.
    recurrent: Span = undefined,
    /// Raw index keys of all blocks, one sequence after the other.
    tails: Span = .{},
    work: Work = undefined,
    pipes: Fixed = undefined,
    products: std.ArrayList(struct { o: Product, p: *tp.Pipeline }) = .empty,
    input: Span = undefined,
    logits: Span = undefined,
    picks: Span = undefined,
    checkpoints: Span = .{},
    /// `Block.slots` and `Block.uses` of all blocks.
    slots: Span = .{},
    uses: Span = .{},
    /// The state adapter: where the edited matrices are in a version of the state, what is added, and the gains.
    edit: struct { at: Span = .{}, delta: Span = .{}, gain: Span = .{} } = .{},

    /// The draft block comes last.
    fn block(r: *Rank, i: usize) ?*Block {
        return if (i < r.blocks.len) &r.blocks[i] else if (r.draft) |*d| &d.block else null;
    }

    fn attention(r: *Rank, i: usize) ?*Attention {
        const b = r.block(i) orelse return null;
        return if (b.mixer == .attention) &b.mixer.attention else null;
    }
};

/// A tensor read from its file through the page cache.
const Mapped = struct {
    map: Io.File.MemoryMap,
    bytes: []const u8,

    fn open(io: Io, files: *const shards.Shards, t: shards.Located) !Mapped {
        const end: usize = @intCast(t.offset + t.bytes);
        // Pages after the end of the file could not be read.
        if (end > (try files.files[t.shard].stat(io)).size) return error.Truncated;
        const map = try files.files[t.shard].createMemoryMap(io, .{ .len = end, .protection = .{ .read = true }, .populate = false });
        return .{ .map = map, .bytes = map.memory[@intCast(t.offset)..end] };
    }
};

const Shape = struct {
    n: u32,
    /// Predictions after no token, the last one, or each one. The last case also keeps the state after each token.
    logits: enum { none, last, each },
    kind: enum { trunk, draft } = .trunk,

    fn tracked(s: Shape) bool {
        return s.logits == .each and s.n > 1;
    }
};
const Recording = struct { cmd: [2]tp.Cmd = undefined, ready: bool = false, shape: ?Shape = null, ops: u32 = 0 };

pub const Model = struct {
    gpa: Allocator,
    io: Io,
    arena: std.heap.ArenaAllocator,
    spec: spec.DeltaNetMoeSpec,
    ngrams: spec.NgramSpec,
    tok: bpe.Tokenizer,
    opts: Options,
    n_vocab: u32,
    /// GPUs in use: the first ones of `gpus` and `Recording.cmd`.
    n_gpu: usize,
    gpus: [2]tp.Gpu,
    /// Only with two GPUs.
    ar: ?tp.AllReduce = null,
    ranks: [2]Rank,
    input: tp.HostMem,
    host_logits: tp.HostMem,
    embeddings: Mapped,
    table: Mapped,
    /// Applies the state adapter, if there is one.
    editor: ?Editor = null,
    /// Decode, full prefill batch, the most recent other shape, tracked batches of 2 and more, then from `DRAFTS` on two of
    /// the draft block for each number of streams.
    recordings: [DRAFTS + 2 * MAX_STREAMS]Recording = @splat(.{}),
    /// Which of the two recordings of a draft step comes next: the last one may not be known to have finished yet.
    turn: u1 = 0,
    host_picks: tp.HostMem,
    policy: Policy = .init(@splat(1), @splat(1)),
    /// Bytes of one version of the recurrent state.
    version_bytes: u64 = 0,
    n_slot: usize = 0,
    /// Largest batch that keeps the state after each token.
    track: usize = FEW,
    /// Most tokens guessed from repeated text.
    lookup: u32 = FEW - 1,

    // Threads share what follows and the streams, under `gate`. The device belongs to one thread at a time, in the order
    // of `enter`, and with it everything above. Only a thread that has the device starts or saves sequences or takes slots.
    gate: Io.Mutex = .init,
    changed: Io.Condition = .init,
    tickets: u64 = 0,
    serving: u64 = 0,
    /// A waiting stream is about to evaluate a batch for all of them.
    led: bool = false,
    /// Streams that it waits for.
    missing: std.atomic.Value(usize) = .init(0),
    streams: [MAX_STREAMS]Stream = @splat(.{}),
    /// Streams that can be open at the same time.
    places: usize,
    /// Versions of the recurrent state in use. The prediction and the residual streams of a token have the same index.
    slots: [MAX_SLOTS]bool = @splat(false),
    cache: prefix_cache.Cache,
    /// Predictions that belong to the saved states, a row for each.
    saved_logits: []f32 = &.{},
    embed_type: Type = undefined,
    table_type: Type = undefined,
    /// A failed submission left the recurrent state undefined.
    dirty: bool = false,
    /// Use cooperative matrices for large batches.
    tiles: bool = false,
    /// Ends command buffers after this many reductions (see `verify`).
    trace_ops: ?u32 = null,
    /// Expert selection looks up the places of weights and counts uses.
    profiled: bool = false,
    /// What `saveProfile` has collected from the GPU so far. Belongs to the thread that has the device.
    uses: ?expert_placement.Histogram = null,
    /// Tokens evaluated since then. The GPU's 32-bit counters go up by at most one for each.
    uncollected: u64 = 0,

    const Editor = struct { cmd: [2]tp.Cmd, pipe: [2]tp.Pipeline, layers: u32, scale: f32, gains: bool };
    const DRAFTS = 2 + MAX_TRACK;
    const Policy = guess_policy.Policy(MAX_TRACK, MAX_STREAMS);
    pub const Source = struct { guessed: u64 = 0, right: u64 = 0 };
    pub const Stats = struct { batches: u64 = 0, draft: Source = .{}, lookup: Source = .{} };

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

        const n_gpu = opts.gpus.len;
        if (n_gpu != 1 and n_gpu != 2) return error.InvalidArguments;
        if (n_gpu == 2 and opts.gpus[0] == opts.gpus[1]) return error.NeedsTwoAdapters;
        // With two GPUs, all experts are in device memory.
        if (n_gpu == 2 and opts.vram_mb != null) return error.InvalidArguments;
        if (opts.draft >= FEW or (opts.lookup orelse 0) >= MAX_TRACK) return error.InvalidArguments;

        const wanted = @max(1, if (opts.checkpoints < 2) 1 else opts.sequences);
        const places: usize = @min(wanted, MAX_STREAMS);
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
            .n_gpu = n_gpu,
            .gpus = undefined,
            .ranks = undefined,
            .input = undefined,
            .host_logits = undefined,
            .host_picks = undefined,
            .embeddings = undefined,
            .table = undefined,
            .places = places,
            .cache = undefined,
        };
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();
        // Before anything that takes long.
        const profile: ?expert_placement.Histogram = if (opts.expert_profile) |p| self.readProfile(p) catch |e| {
            std.debug.print("cannot use expert profile {s}: {s}\n", .{ p, @errorName(e) });
            return e;
        } else null;
        _ = try state_adapter.validStrength(opts.state_strength);
        const adapter: ?state_adapter.Adapter = if (opts.state_adapter) |p| self.readAdapter(p) catch |e| {
            std.debug.print("cannot use state adapter {s}: {s}\n", .{ p, @errorName(e) });
            return e;
        } else null;
        defer if (adapter) |a| gpa.free(a.bytes);
        if (opts.save_expert_profile != null) self.uses = try .init(arena, sp.block_count, moe.EXPERTS);
        self.profiled = self.uses != null or (profile != null and n_gpu == 1);
        // The draft block continues the trunk, so it needs all of it.
        if (sp.extra_blocks != 1 or opts.blocks != null) self.opts.draft = 0;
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

        self.input = try tp.HostMem.alloc(INPUT_BYTES);
        errdefer self.input.free();
        self.host_logits = try tp.HostMem.alloc((MAX_TRACK + places - 1) * self.n_vocab * 4);
        errdefer self.host_logits.free();
        self.host_picks = try tp.HostMem.alloc(2 * MAX_STREAMS * PICK_BYTES);
        errdefer self.host_picks.free();
        var opened: usize = 0;
        errdefer for (self.gpus[0..opened]) |*g| g.deinit();
        for (self.gpus[0..n_gpu], opts.gpus) |*g, index| {
            g.* = try tp.Gpu.init(gpa, index);
            opened += 1;
        }
        const gpus = self.gpus[0..n_gpu];
        self.tiles = opts.matrices and self.hasMatrices();
        const n_blocks = @min(opts.blocks orelse sp.trunkBlocks(), sp.trunkBlocks());
        // Large batches are sent as FP16 (see `Recorder.precision`), the streams of one token as FP32.
        if (n_gpu == 2) self.ar = try tp.AllReduce.init(gpa, &self.gpus, @max(MAX_BATCH * EMBD * 2, MAX_TRACK * EMBD * 4, STREAMS * 4), 4 * n_blocks + 5);
        errdefer if (self.ar) |*ar| ar.deinit();
        self.embeddings = try .open(io, &files, emb_t);
        errdefer self.embeddings.map.destroy(io);
        self.table = try .open(io, &files, table_t);
        errdefer self.table.map.destroy(io);
        reserveResident(self.table.bytes.len + self.embeddings.bytes.len);

        for (&self.ranks) |*r| {
            r.* = .{ .blocks = try arena.alloc(Block, n_blocks) };
            @memset(r.blocks, .{});
            if (self.opts.draft > 0) r.draft = .{};
        }
        var loader = Loader{ .m = self, .files = &files, .arena = arena };
        defer loader.jobs.deinit(gpa);
        try loader.plan();
        try loader.resident(emb_t, self.embeddings.bytes);
        try loader.resident(table_t, self.table.bytes);
        for (0..2) |g| try self.prepare(g);
        if (self.profiled) for (0..2) |g| try self.prepareUses(g);
        for (gpus) |*g| g.freeStage();
        self.version_bytes = stateBytes(&self.ranks[0]);
        errdefer self.freeEditor();
        if (adapter) |a| try self.prepareEditor(a);
        self.saved_logits = try gpa.alloc(f32, opts.checkpoints * self.n_vocab);
        errdefer gpa.free(self.saved_logits);
        const sizes = try loader.expertLayers();
        const later = self.stateMemory(FEW + places - 1) * 2 + expertBytes(sizes);
        const n_seq: u32 = if (tp.commitAvailable()) |s| @intCast(@min(wanted, 1 + (s -| (later + COMMIT_RESERVE + self.sequenceBytes())) / self.sequenceBytes())) else wanted;
        for (0..2) |g| try self.prepareCaches(g, n_seq);
        self.places = @min(places, n_seq);
        self.chooseTrack(places, expertBytes(sizes));
        for (0..2) |g| try self.prepareState(g);
        const placed = if (sizes.len > 0) try self.placeExperts(&loader, sizes, if (profile) |*p| p else null) else null;
        self.cache = try .init(gpa, n_seq, opts.checkpoints);
        errdefer self.cache.deinit(gpa);
        try loader.run(opts.loaders);
        for (gpus) |*g| g.freeStage();
        try self.reset();
        if (log) |w| {
            try w.print("loaded {d} blocks in {d:.1} s, {d}", .{
                n_blocks,
                @as(f64, @floatFromInt(t0.durationTo(Io.Timestamp.now(io, .awake)).toMilliseconds())) / 1000,
                self.gpus[0].vram_used >> 20,
            });
            if (n_gpu == 2) try w.print(" + {d}", .{self.gpus[1].vram_used >> 20});
            try w.print(" MiB of GPU memory, {d} MiB of host memory, {d} sequences of {d} tokens, up to {d} guesses, {d} MiB left to commit\n", .{
                (self.table.bytes.len + self.embeddings.bytes.len) >> 20,
                n_seq,
                opts.context,
                @max(self.opts.draft, self.lookup),
                (tp.commitAvailable() orelse 0) >> 20,
            });
            if (self.editor) |x| try w.print("state adapter: {d} blocks{s}, strength {d}\n", .{ x.layers, if (x.gains) " with gains" else "", opts.state_strength });
            if (placed) |p| {
                const hot = p.get(.gpu0);
                const cold = p.get(.host);
                try w.print("experts: {d} MiB GPU budget, {d} pinned ({d} MiB), {d} read from host memory ({d} MiB), ", .{
                    self.deviceLimit() >> 20, hot.experts, hot.bytes >> 20, cold.experts, cold.bytes >> 20,
                });
                if (opts.expert_profile) |from| {
                    try w.print("hottest first by profile {s} ({d:.1}% of its uses pinned)\n", .{ from, 100 * @as(f64, @floatFromInt(hot.uses)) / @as(f64, @floatFromInt(@max(1, hot.uses +| cold.uses))) });
                } else try w.writeAll("default order\n");
            } else if (opts.expert_profile != null) try w.writeAll("experts: all in GPU memory, the profile is not needed\n");
            try w.flush();
        }
        return self;
    }

    pub fn deinit(self: *Model) void {
        const gpa = self.gpa;
        self.freeEditor();
        for (&self.recordings) |*r| if (r.ready) for (r.cmd[0..self.n_gpu]) |*c| c.deinit();
        for (self.gpus[0..self.n_gpu], self.ranks[0..self.n_gpu]) |*g, *r| {
            r.products.deinit(gpa);
            g.release(r.input);
            g.release(r.logits);
            g.release(r.picks);
        }
        if (self.ar) |*ar| ar.deinit();
        for (self.gpus[0..self.n_gpu]) |*g| g.deinit();
        self.input.free();
        self.host_logits.free();
        self.host_picks.free();
        self.embeddings.map.destroy(self.io);
        self.table.map.destroy(self.io);
        gpa.free(self.saved_logits);
        self.cache.deinit(gpa);
        self.tok.deinit();
        self.arena.deinit();
        gpa.destroy(self);
    }

    // Input layout: a `Row`, a token embedding and n-gram embeddings for each token.
    const EMB_AT = MAX_BATCH * @sizeOf(Row);
    const NGRAM_AT = EMB_AT + MAX_BATCH * EMBD * 4;
    const INPUT_BYTES = NGRAM_AT + MAX_BATCH * EMBD * 4;

    /// The GPU of share `g`.
    fn gpuOf(self: *Model, g: usize) *tp.Gpu {
        return &self.gpus[if (self.n_gpu == 1) 0 else g];
    }

    fn hasMatrices(self: *const Model) bool {
        return for (self.gpus[0..self.n_gpu]) |*g| {
            if (!g.ctx.matrices) break false;
        } else true;
    }

    /// Device memory that stays free for the driver, pipelines and command buffers.
    const DEVICE_RESERVE = 512 << 20;

    /// Device memory that may be allocated on the first GPU.
    fn deviceLimit(self: *Model) u64 {
        const ctx = &self.gpus[0].ctx;
        if (self.opts.vram_mb) |mb| return @min(@as(u64, mb) << 20, ctx.deviceMemory());
        return ctx.deviceMemory() -| DEVICE_RESERVE;
    }

    /// Scratch of the second share on the same GPU. The buffers of what is not split are those of the first share.
    fn prepareSecond(self: *Model) !void {
        const gpu = &self.gpus[0];
        const a = &self.ranks[0];
        const r = &self.ranks[1];
        r.input = a.input;
        r.picks = a.picks;
        r.rope = a.rope;
        r.pipes = a.pipes;
        r.work = a.work;
        const row = MAX_BATCH * 4;
        const shared = try gpu.alloc(row * @max(moe.USED * EMBD, HK * (768 + 512) + EMBD));
        const inner = try gpu.alloc(row * moe.USED * HID);
        const side = try gpu.alloc(row * EMBD);
        r.work.proj = shared.sub(0, row * HK * 768);
        r.work.conv = shared.sub(row * HK * 768, row * HK * 512);
        r.work.heads = shared.sub(row * HK * (768 + 512), row * EMBD);
        r.work.expert = shared.sub(0, row * moe.USED * EMBD);
        r.work.rates = inner.sub(0, row * HK * 4);
        r.work.expert_hidden = inner;
        r.work.query = side;
        r.work.shared = side;
        r.work.out = try gpu.alloc(row * EMBD);
        r.work.shared_hidden = try gpu.alloc(row * HID);
        r.work.part = try gpu.alloc(MAX_TRACK * HK * ATTEND_PARTS * 65 * 16);
    }

    /// Scratch and fixed pipelines of one share.
    fn prepare(self: *Model, g: usize) !void {
        if (g == 1 and self.n_gpu == 1) return self.prepareSecond();
        const gpu = &self.gpus[g];
        const r = &self.ranks[g];
        const sg = gpu.ctx.subgroup_size;
        const cap = self.opts.context;
        r.input = try gpu.import(self.input);
        r.picks = try gpu.import(self.host_picks);
        const scratch = struct {
            gpu: *tp.Gpu,
            fn per(s: @This(), floats: u64) !Span {
                return s.gpu.alloc(MAX_BATCH * floats * 4);
            }
        }{ .gpu = gpu };
        const front = HK * (768 + 512);
        const shared = try scratch.per(@max(moe.USED * EMBD, front + EMBD + cap / sa.BLOCK));
        const stage = try scratch.per(EMBD);
        const side = try scratch.per(EMBD);
        const inner = try scratch.per(moe.USED * HID);
        comptime std.debug.assert(sa.INDEX + 512 + TOPK <= moe.USED * HID);
        const part = struct {
            fn f(s: Span, from: u64, floats: u64) Span {
                return s.sub(MAX_BATCH * from * 4, MAX_BATCH * floats * 4);
            }
        }.f;
        r.work = .{
            .prm = try gpu.alloc(MAX_BATCH * @sizeOf(Row)),
            .emb = try scratch.per(EMBD),
            .ngram = try scratch.per(EMBD),
            .res = try scratch.per(STREAMS),
            .xn = part(shared, 0, STREAMS),
            .part = try scratch.per(4 * hyper.LOW),
            .low = try scratch.per(hyper.LOW),
            .x = stage,
            .out = stage,
            .proj = part(shared, 0, HK * 768),
            .rates = part(inner, 0, HK * 4),
            .conv = part(shared, HK * 768, HK * 512),
            .heads = part(shared, front, EMBD),
            .query = side,
            .index = part(inner, 0, sa.INDEX),
            .index_query = part(inner, sa.INDEX, 512),
            .selected = part(inner, sa.INDEX + 512, TOPK),
            .scores = part(shared, front + EMBD, cap / sa.BLOCK),
            .logit = try scratch.per(moe.LOGITS),
            .weight = try scratch.per(moe.USED),
            .list = try scratch.per(moe.EXPERTS),
            .count = try gpu.alloc(moe.EXPERTS * 4),
            .groups = try gpu.alloc((moe.PLAN_HEAD + MAX_BATCH * moe.USED + moe.EXPERTS) * 4),
            .expert_hidden = inner,
            .expert = part(shared, 0, moe.USED * EMBD),
            .shared_hidden = try scratch.per(HID),
            .shared = side,
            .key = part(shared, 0, STREAMS),
            .value = side,
            .ngate = try scratch.per(4),
            .npart = part(shared, STREAMS, STREAMS),
            .vocab = undefined,
            .hidden = try gpu.alloc((DRAFT_ROW + MAX_STREAMS) * STREAMS * 4),
            .draft_embed = part(shared, STREAMS, 2 * EMBD),
            .draft_hidden = part(shared, 0, STREAMS),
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

        const s = mm.Shape{ .subgroup = sg, .topk = TOPK, .key_heads = HK };
        const one = struct {
            fn f(gp: *tp.Gpu, name: []const u8, src: []const u8, shape: mm.Shape, flags: []const []const u8) !tp.Pipeline {
                var d = mm.Defs{};
                mm.shapeDefs(&d, shape);
                mm.flagDefs(&d, flags);
                return gp.pipeline(name, src, d.items());
            }
        }.f;
        var grouped = s;
        grouped.k = BATCH_K_EXPERT;
        var parts = s;
        parts.parts = MIX_PARTS;
        var spread = s;
        spread.parts = ATTEND_PARTS;
        var tiled = s;
        tiled.k = tm.TOKENS;
        r.pipes = .{
            .draft_input = try one(gpu, "draft_input", dh.input, s, &.{}),
            .draft_join = try one(gpu, "draft_join", hyper.source, s, &.{ "JOIN", "NORM" }),
            .draft_keys = try one(gpu, "draft_keys", sa.prep, s, &.{"KEYS"}),
            .draft_pick = try one(gpu, "draft_pick", dh.pick, s, &.{}),
            .keep = try one(gpu, "keep", batch_rows.keep, s, &.{}),
            .emit = try one(gpu, "emit", batch_rows.emit, s, &.{}),
            .conv_track = try one(gpu, "conv_track", dn.conv, s, &.{"TRACK"}),
            .state_track = try one(gpu, "state_track", dn.state, s, &.{"TRACK"}),
            .ngram_conv_track = try one(gpu, "ngram_conv_track", ng.conv, s, &.{"TRACK"}),
            .init_norm = try one(gpu, "init", hyper.source, s, &.{ "INIT", "NORM" }),
            .combine_norm = try one(gpu, "combine_norm", hyper.source, s, &.{ "COMBINE", "PEER", "NORM" }),
            .combine = try one(gpu, "combine", hyper.source, s, &.{ "COMBINE", "PEER" }),
            .combine_norm_half = try one(gpu, "combine_norm_half", hyper.source, s, &.{ "COMBINE", "PEER", "NORM", "HALF" }),
            .combine_half = try one(gpu, "combine_half", hyper.source, s, &.{ "COMBINE", "PEER", "HALF" }),
            .norm = try one(gpu, "norm", hyper.source, s, &.{ "PLAIN", "NORM" }),
            .topk = try one(gpu, "topk", moe.topk, s, if (self.profiled) &.{"PROFILE"} else &.{}),
            .topk_lists = try one(gpu, "topk_lists", moe.topk, s, if (self.profiled) &.{ "LISTS", "PROFILE" } else &.{"LISTS"}),
            .plan = try one(gpu, "plan", moe.plan, grouped, &.{}),
            .mix = try one(gpu, "mix", moe.mix, s, &.{}),
            .mix_parts = try one(gpu, "mix_parts", moe.mix, parts, &.{}),
            .conv = try one(gpu, "conv", dn.conv, s, &.{}),
            .state = try one(gpu, "state", dn.state, s, &.{}),
            .gate = try one(gpu, "gate", dn.gate, s, &.{}),
            .prep = try one(gpu, "prep", sa.prep, s, &.{}),
            .index_query = try one(gpu, "index_query", sa.index_query, s, &.{}),
            .index_pool = try one(gpu, "index_pool", sa.index_pool, s, &.{}),
            .index_tail = try one(gpu, "index_tail", sa.index_tail, s, &.{}),
            .score = try one(gpu, "score", sa.score, s, &.{}),
            .select = try one(gpu, "select", sa.select, s, &.{}),
            .attend = try one(gpu, "attend", sa.attend, s, &.{}),
            .attend_parts = try one(gpu, "attend_parts", sa.attend, spread, &.{}),
            .attend_join = try one(gpu, "attend_join", sa.attend_join, spread, &.{}),
            .attend_batch = try one(gpu, "attend_batch", sa.attend_batch, s, &.{}),
            .ngram_gate = try one(gpu, "ngram_gate", ng.gate, s, &.{}),
            .ngram_conv = try one(gpu, "ngram_conv", ng.conv, s, &.{}),
            .low = try one(gpu, "low", tm.low, s, &.{}),
            .plan_tiled = try one(gpu, "plan_tiled", moe.plan, tiled, &.{}),
        };
    }

    /// Places the recurrent state of all blocks in `all`, contiguous so that saving it is a single copy, and returns its size.
    fn layState(r: *Rank, all: ?Span) u64 {
        var at: u64 = 0;
        const take = struct {
            fn f(from: ?Span, pos: *u64, floats: u64) Span {
                const n = std.mem.alignForward(u64, floats * 4, 256);
                defer pos.* += n;
                return if (from) |x| x.sub(pos.*, x.len - pos.*) else .{};
            }
        }.f;
        for (r.blocks) |*b| {
            if (b.mixer == .recurrent) {
                const d = &b.mixer.recurrent;
                d.state = take(all, &at, HK * 2 * 128 * 128);
                d.hist = take(all, &at, 3 * HK * 512);
            }
            if (b.ngram) |*n| n.hist = take(all, &at, ng.HISTORY * STREAMS);
        }
        return at;
    }

    fn stateBytes(r: *Rank) u64 {
        return layState(r, null);
    }

    /// Memory of one share for `slots` versions of the state, and what goes with them.
    fn stateMemory(self: *const Model, slots: usize) u64 {
        return slots * (self.version_bytes + self.n_vocab / 2 * 4) + self.opts.checkpoints * self.savedBytes(&self.ranks[0]);
    }

    /// Decides how many tokens a tracked batch can have. The states of large ones take memory that experts would make better
    /// use of, so by default they only get what is left when `experts` bytes of them have their place.
    fn chooseTrack(self: *Model, places: usize, experts: u64) void {
        const shares = 2 / self.n_gpu;
        var most: u64 = MAX_TRACK - FEW;
        for (self.gpus[0..self.n_gpu]) |*x| {
            const limit = if (self.opts.vram_mb != null) self.deviceLimit() else x.ctx.deviceMemory() -| DEVICE_RESERVE;
            const spare = limit -| (x.vram_used + experts + shares * self.stateMemory(FEW + places - 1));
            most = @min(most, spare / (shares * (self.version_bytes + self.n_vocab / 2 * 4)));
        }
        if (tp.commitAvailable()) |c| {
            const spare = c -| (COMMIT_RESERVE + experts + 2 * self.stateMemory(FEW + places - 1));
            most = @min(most, spare / (2 * (self.version_bytes + self.n_vocab * 4)));
        }
        self.lookup = self.opts.lookup orelse @intCast(FEW - 1 + most);
        self.track = @max(FEW, self.lookup + 1);
        self.n_slot = self.track + places - 1;
    }

    /// Recurrent states, live and saved ones, and predictions of one share.
    fn prepareState(self: *Model, g: usize) !void {
        const gpu = self.gpuOf(g);
        const r = &self.ranks[g];
        r.logits = if (g < self.n_gpu) try gpu.import(self.host_logits) else self.ranks[0].logits;
        r.work.vocab = try gpu.alloc(self.track * self.n_vocab / 2 * 4);
        // One version after the other. Kernels address the others relative to the first.
        r.recurrent = try gpu.alloc(self.n_slot * self.version_bytes);
        _ = layState(r, r.recurrent);
        if (self.opts.checkpoints > 0) r.checkpoints = try gpu.alloc(self.savedBytes(r) * self.opts.checkpoints);
    }

    fn expertBytes(sizes: []const u64) u64 {
        var n: u64 = 0;
        for (sizes) |s| n += s * moe.EXPERTS;
        return n;
    }

    /// Divides the experts between the memory that is left on the only GPU and host memory. Everything else has its place.
    fn placeExperts(self: *Model, loader: *Loader, sizes: []const u64, profile: ?*const expert_placement.Histogram) !expert_placement.Totals {
        const gpu = &self.gpus[0];
        const budget = expert_placement.Budget{ .limit = self.deviceLimit(), .fixed = gpu.vram_used + sizes.len * Loader.EXPERT_PADDING };
        const room = budget.room() catch |e| {
            std.debug.print("{s}: {d} MiB of GPU memory are too few: {d} MiB are needed besides the experts. Try a smaller context, fewer sequences or fewer checkpoints\n", .{ gpu.ctx.deviceName(), budget.limit >> 20, (budget.fixed >> 20) + 1 });
            return e;
        };
        var placement = try expert_placement.Placement.init(loader.arena, sizes, moe.EXPERTS);
        const totals = try placement.place(&.{.{ .room = room }}, profile);
        for (0..sizes.len) |i| try loader.experts(i, placement.layer(i));
        if (self.profiled) {
            const slots = try loader.arena.alloc(u32, placement.homes.len);
            for (0..sizes.len) |i| expert_placement.slotsOf(placement.layer(i), slots[i * moe.EXPERTS ..][0..moe.EXPERTS]);
            try gpu.upload(self.ranks[0].slots, std.mem.sliceAsBytes(slots));
        }
        return totals;
    }

    /// Counters and places of the experts of one share, which are where `Block.pinned` says until `placeExperts`.
    fn prepareUses(self: *Model, g: usize) !void {
        const r = &self.ranks[g];
        const n = r.blocks.len + @intFromBool(r.draft != null);
        const bytes = moe.EXPERTS * 4;
        if (g < self.n_gpu) {
            const gpu = &self.gpus[g];
            r.slots = try gpu.alloc(n * bytes);
            r.uses = try gpu.alloc(n * bytes);
            const slots = try self.gpa.alloc(u32, n * moe.EXPERTS);
            defer self.gpa.free(slots);
            for (slots, 0..) |*s, i| s.* = @intCast(i % moe.EXPERTS);
            try gpu.upload(r.slots, std.mem.sliceAsBytes(slots));
            try gpu.clear(r.uses);
        } else {
            r.slots = self.ranks[0].slots;
            r.uses = self.ranks[0].uses;
        }
        for (0..n) |i| {
            const b = r.block(i).?;
            b.slots = r.slots.sub(i * bytes, bytes);
            b.uses = r.uses.sub(i * bytes, bytes);
        }
    }

    fn readProfile(self: *Model, path: []const u8) !expert_placement.Histogram {
        var h = try expert_placement.Histogram.init(self.arena.allocator(), self.spec.block_count, moe.EXPERTS);
        const bytes = try Io.Dir.cwd().readFileAlloc(self.io, path, self.gpa, .limited(expert_placement.Histogram.MAX_SNAPSHOT + 1));
        defer self.gpa.free(bytes);
        try h.importSnapshot(bytes);
        return h;
    }

    /// The caller frees the bytes.
    fn readAdapter(self: *Model, path: []const u8) !state_adapter.Adapter {
        const blocks = @min(self.opts.blocks orelse MAX_BLOCKS, self.spec.trunkBlocks());
        if (blocks > MAX_BLOCKS) return error.UnsupportedShape;
        const most = state_adapter.mostBytes(blocks, 2 * VH, HD);
        const bytes = Io.Dir.cwd().readFileAlloc(self.io, path, self.gpa, .limited(most + 1)) catch |e| return if (e == error.StreamTooLong) error.StateAdapterMismatch else e;
        errdefer self.gpa.free(bytes);
        const a = try state_adapter.Adapter.parse(bytes);
        var recurrent: [MAX_BLOCKS]bool = undefined;
        for (recurrent[0..blocks], 0..) |*x, i| x.* = self.spec.recurrent(i);
        try a.check(2 * VH, HD, recurrent[0..blocks]);
        return a;
    }

    const MAX_BLOCKS = 1024;

    /// Puts each share of the edits on its GPU.
    fn prepareEditor(self: *Model, a: state_adapter.Adapter) !void {
        const n = VH * HD * HD;
        const deltas = try self.gpa.alloc(f32, n);
        defer self.gpa.free(deltas);
        const gains = try self.gpa.alloc(f32, VH * HD);
        defer self.gpa.free(gains);
        const at = try self.gpa.alloc(u32, a.layers);
        defer self.gpa.free(at);
        for (&self.ranks, 0..) |*r, share| {
            const g = self.gpuOf(share);
            _ = layState(r, .{ .len = self.version_bytes }); // offsets in a version
            for (at, 0..) |*x, i| x.* = @intCast(r.blocks[a.block(i)].mixer.recurrent.state.off / 16);
            r.edit = .{ .at = try g.alloc(at.len * 4), .delta = try g.alloc(a.layers * n * 4), .gain = if (a.gains) try g.alloc(a.layers * VH * HD * 4) else .{} };
            try g.upload(r.edit.at, std.mem.sliceAsBytes(at));
            // The engine has the value heads of all key heads one after the other, the file those of each key head.
            var heads: [VH]u32 = undefined;
            for (&heads, 0..) |*h, i| h.* = @intCast((share * HK + i % HK) * (VH / HK) + i / HK);
            for (0..a.layers) |i| {
                a.lay(i, &heads, deltas, gains);
                try g.upload(r.edit.delta.sub(i * n * 4, n * 4), std.mem.sliceAsBytes(deltas));
                if (a.gains) try g.upload(r.edit.gain.sub(i * VH * HD * 4, VH * HD * 4), std.mem.sliceAsBytes(gains));
            }
        }
        var e = Editor{ .cmd = undefined, .pipe = undefined, .layers = a.layers, .scale = a.scale, .gains = a.gains };
        var made: usize = 0;
        errdefer for (e.cmd[0..made]) |*c| c.deinit();
        for (self.gpus[0..self.n_gpu], 0..) |*g, i| {
            var d = mm.Defs{};
            mm.shapeDefs(&d, .{ .subgroup = g.ctx.subgroup_size, .key_heads = HK });
            mm.flagDefs(&d, if (a.gains) &.{"GAINS"} else &.{});
            e.pipe[i] = try g.pipeline("state_edit", se.source, d.items());
            e.cmd[i] = try .init(g, .{ .max_sets = 2 });
            made += 1;
        }
        self.editor = e;
    }

    fn freeEditor(self: *Model) void {
        if (self.editor) |*e| for (e.cmd[0..self.n_gpu]) |*c| c.deinit();
        self.editor = null;
    }

    /// Edits one version of the recurrent state. The caller has the device.
    fn editState(self: *Model, slot: usize, amount: f32) !void {
        const e = &self.editor.?;
        const push = se.Push{ .s = amount * e.scale };
        for (e.cmd[0..self.n_gpu], 0..) |*c, i| {
            try c.begin();
            c.barrier();
            for (if (self.n_gpu == 1) &self.ranks else self.ranks[i..][0..1]) |*r| {
                const state = r.recurrent.sub(slot * self.version_bytes, self.version_bytes);
                const spans = [_]Span{ state, r.edit.at, r.edit.delta, r.edit.gain };
                try c.dispatch(&e.pipe[i], spans[0..if (e.gains) 4 else 3], bytesOf(&push), .{ se.groups(HK), e.layers, 1 });
            }
            c.barrier();
            try c.end();
            try c.submit();
        }
        for (e.cmd[0..self.n_gpu]) |*c| try c.wait();
    }

    /// Strength of the edit for a text that asks for `wanted`, 0 without an adapter.
    pub fn strength(self: *const Model, wanted: ?f32) f32 {
        return if (self.editor == null) 0 else wanted orelse self.opts.state_strength;
    }

    /// Adds the GPU's counters to `uses` and starts them again. The caller has the device. Both GPUs count the same.
    fn collectUses(self: *Model) !void {
        const h = if (self.uses) |*h| h else return;
        const uses = self.ranks[0].uses;
        const counts = try self.gpa.alloc(u32, @intCast(uses.len / 4));
        defer self.gpa.free(counts);
        try self.gpus[0].download(uses, std.mem.sliceAsBytes(counts));
        try self.gpus[0].clear(uses);
        h.add(counts);
        self.uncollected = 0;
    }

    /// Notes that `n` more tokens will be evaluated, before a counter could overflow. The caller has the device.
    fn countTokens(self: *Model, n: usize) !void {
        if (self.uncollected + n > std.math.maxInt(u32)) try self.collectUses();
        self.uncollected += n;
    }

    /// Forgets which experts were used so far. No stream may be evaluating anything.
    pub fn forgetUses(self: *Model) !void {
        const h = if (self.uses) |*h| h else return;
        self.gate.lockUncancelable(self.io);
        defer self.gate.unlock(self.io);
        self.enter();
        defer self.leave();
        try self.gpus[0].clear(self.ranks[0].uses);
        h.reset();
        self.uncollected = 0;
    }

    /// Writes how often each expert was used since loading (or `forgetUses`) to `Options.save_expert_profile`, if there is
    /// one and any was used since the last time. That includes the evaluation of wrong guesses, which needs weights too.
    pub fn saveProfile(self: *Model) !void {
        const path = self.opts.save_expert_profile orelse return;
        self.writeProfile(path) catch |e| {
            std.debug.print("cannot save expert profile {s}: {s}\n", .{ path, @errorName(e) });
            return e;
        };
    }

    fn writeProfile(self: *Model, path: []const u8) !void {
        const h = &self.uses.?;
        const bytes = try self.gpa.alloc(u8, h.snapshotSize());
        defer self.gpa.free(bytes);
        {
            self.gate.lockUncancelable(self.io);
            defer self.gate.unlock(self.io);
            self.enter();
            defer self.leave();
            if (self.uncollected == 0) return;
            self.gate.unlock(self.io);
            defer self.gate.lockUncancelable(self.io);
            try self.collectUses();
            h.exportSnapshot(bytes);
        }
        // Another file takes the place of the old one only when it is complete.
        var file = try Io.Dir.cwd().createFileAtomic(self.io, path, .{ .replace = true });
        defer file.deinit(self.io);
        try file.file.writeStreamingAll(self.io, bytes);
        try file.replace(self.io);
    }

    /// Bytes of the raw index keys of one block and sequence.
    const TAIL_BYTES = sa.TAIL * 128 * 4;
    /// Attention cache bytes per position and block.
    const CACHE_ROW = .{ .keys = 512, .values = 512, .pool = 512 / sa.BLOCK };
    /// Memory that stays available to the rest of the system.
    const COMMIT_RESERVE = 2 << 30;

    /// Attention cache memory of one sequence for both shares.
    fn sequenceBytes(self: *Model) u64 {
        var layers: u64 = 0;
        for (0..self.ranks[0].blocks.len + 1) |i| layers += @intFromBool(self.ranks[0].attention(i) != null);
        return 2 * layers * self.opts.context * (CACHE_ROW.keys + CACHE_ROW.values + CACHE_ROW.pool);
    }

    fn prepareCaches(self: *Model, g: usize, sequences: u32) !void {
        const r = &self.ranks[g];
        const gpu = self.gpuOf(g);
        const rows = @as(u64, self.opts.context) * sequences;
        for (0..r.blocks.len + 1) |i| if (r.attention(i)) |a| inline for (.{ "keys", "values", "pool" }) |name| {
            // The pooled index keys are not split.
            @field(a, name) = if (g >= self.n_gpu and comptime std.mem.eql(u8, name, "pool")) self.ranks[0].attention(i).?.pool else try gpu.alloc(rows * @field(CACHE_ROW, name));
        };
        r.tails = if (g < self.n_gpu) try gpu.alloc(sequences * tailBytes(r)) else self.ranks[0].tails;
        for (0..r.blocks.len + 1) |i| if (r.attention(i)) |a| {
            a.tail = r.tails.sub(i * TAIL_BYTES, r.tails.len - i * TAIL_BYTES);
        };
    }

    /// Bytes of the raw index keys of one sequence.
    fn tailBytes(r: *const Rank) u64 {
        return (r.blocks.len + 1) * TAIL_BYTES;
    }

    // --- recording ---------------------------------------------------------------------------------------------------

    const Recorder = struct {
        m: *Model,
        g: usize,
        /// The first share that this GPU computes. Work that is not split uses only its buffers.
        r: *Rank,
        /// All of them.
        shares: []Rank,
        c: *tp.Cmd,
        w: *const Work,
        n: u32,
        /// Keep the recurrent state after each token.
        track: bool,
        /// Multiply with cooperative matrices.
        tiled: bool,
        op: u32 = 0,
        peer: Span = .{},
        /// The GPUs hold and mix the residual streams of `own` tokens each, from token `at` on.
        split: bool = false,
        at: u32 = 0,
        own: u32,

        fn product(s: *Recorder, cols: u32, w: Matrix, x: Span, y: Span, p: mm.Push, z: u32) !void {
            if (s.tiled) {
                const pipe = try s.pipeline(.{ .tiled = .{ .ty = w.ty, .cols = cols } });
                return s.c.dispatch(pipe, &.{ w.data, w.head, x, y }, bytesOf(&p), tm.groups(.plain, p.rows, p.n_tok, z));
            }
            const o = mm.Options{ .ty = w.ty, .cols = cols, .k = BATCH_K, .rows_per_wg = if (cols == 256) 8 else 12 };
            try s.c.dispatch(try s.pipeline(.{ .packed_ = o }), &.{ w.data, w.head, x, y }, bytesOf(&p), mm.groups(o, p.rows, p.n_tok, z));
        }

        /// There is no peer.
        fn alone(s: *const Recorder) bool {
            return s.m.ar == null;
        }

        /// Few tokens, or tokens whose results have to equal those of single ones bit for bit.
        fn few(s: *const Recorder) bool {
            return s.track or s.n <= FEW;
        }

        fn pipeline(s: *Recorder, o: Product) !*tp.Pipeline {
            for (s.r.products.items) |e| if (std.meta.eql(e.o, o)) return e.p;
            const gpu = &s.m.gpus[s.g];
            var d = mm.Defs{};
            const p = try s.m.arena.allocator().create(tp.Pipeline);
            switch (o) {
                .packed_ => |x| {
                    mm.defs(&d, x, gpu.ctx.subgroup_size);
                    p.* = try gpu.pipeline(@tagName(x.ty), mm.source, d.items());
                },
                .tiled => |x| {
                    tm.defs(&d, x);
                    p.* = try gpu.pipeline(@tagName(x.ty), tm.source, d.items());
                },
            }
            try s.r.products.append(s.m.gpa, .{ .o = o, .p = p });
            return p;
        }

        fn sync(s: *Recorder, label: []const u8) !void {
            s.c.sync();
            try s.c.mark(label);
        }

        /// Vectors between two versions of the recurrent state.
        fn stride(s: *const Recorder) u32 {
            return @intCast(s.m.version_bytes / 16);
        }

        /// This GPU's tokens of a buffer with `floats` values per token.
        fn part(s: *const Recorder, x: Span, floats: u64) Span {
            return if (s.split) x.sub(s.at * floats * 4, s.own * floats * 4) else x;
        }

        /// From here on, each GPU mixes the streams of half of the tokens. That takes no more transfers than computing
        /// everything twice: a reduction sends only what the peer needs, and the mixed inputs go back.
        fn divide(s: *Recorder) void {
            const first = std.mem.alignForward(u32, s.n / 2, 64);
            s.split = true;
            s.at = if (s.g == 0) 0 else first;
            s.own = if (s.g == 0) first else s.n - first;
        }

        /// Gives both GPUs the residual streams of the last token, and the second those before its first token.
        fn boundary(s: *Recorder) !void {
            const ar = &s.m.ar.?;
            const row = struct {
                fn f(r: *const Recorder, t: u32) Span {
                    return r.w.res.sub(@as(u64, t) * STREAMS * 4, STREAMS * 4);
                }
            }.f;
            const last = [2]u32{ if (s.g == 0) s.own - 1 else s.at - 1, s.n - 1 };
            try ar.put(s.c, s.g, s.op, row(s, last[s.g]), STREAMS, .full);
            ar.publish(s.c, s.g, s.op);
            try ar.receive(s.c, s.g, s.op);
            try ar.get(s.c, s.g, s.op, row(s, last[1 - s.g]), STREAMS, .full);
            s.op += 1;
            try s.sync("reduce");
        }

        /// Low-rank gates of `h` from the normalised streams, then the gated mean of the streams in `work.x`.
        fn mixStreams(s: *Recorder, h: *const Hyper, rows: u32, n: u32) !void {
            const xn = s.part(s.w.xn, STREAMS);
            const low = s.part(s.w.low, hyper.LOW);
            const x = s.part(s.w.x, EMBD);
            const push_down = mm.Push{ .n_tok = n, .rows = rows, .x_stride = STREAMS, .y_stride = hyper.LOW, .z_rows = rows, .z_x = EMBD };
            const push = mm.Push{ .n_tok = n, .rows = EMBD, .x_stride = hyper.LOW };
            if (s.tiled) {
                const four = s.part(s.w.part, 4 * hyper.LOW);
                var each = push_down;
                each.y_stride = 4 * hyper.LOW;
                each.z_y = hyper.LOW;
                try s.product(2048, h.down, xn, four, each, 4);
                s.c.sync();
                try s.c.dispatch(&s.r.pipes.low, &.{ four, low }, &.{}, .{ n, 1, 1 });
            } else {
                const o = mm.Options{ .ty = h.down.ty, .mode = .stream_down, .k = BATCH_K, .rows_per_wg = 12 };
                try s.c.dispatch(try s.pipeline(.{ .packed_ = o }), &.{ h.down.data, h.down.head, xn, low }, bytesOf(&push_down), mm.groups(o, rows, n, 1));
            }
            try s.sync("hc down");
            if (s.tiled) {
                const pipe = try s.pipeline(.{ .tiled = .{ .ty = h.up.ty, .mode = .mix_streams, .cols = LOW } });
                try s.c.dispatch(pipe, &.{ h.up.data, h.up.head, low, x, xn }, bytesOf(&push), tm.groups(.mix_streams, EMBD, n, 1));
            } else {
                const o = mm.Options{ .ty = h.up.ty, .mode = .mix_streams, .cols = LOW, .k = BATCH_K, .rows_per_wg = 16 };
                try s.c.dispatch(try s.pipeline(.{ .packed_ = o }), &.{ h.up.data, h.up.head, low, x, xn }, bytesOf(&push), mm.groups(o, EMBD, n, 1));
            }
            try s.sync("hc up");
        }

        fn streams(s: *Recorder, p: *const tp.Pipeline, mine: Span, gamma: Span, t0: u32, n: u32) !void {
            const push = hyper.Push{ .n_tok = n, .t0 = t0, .eps = s.m.spec.rms_eps };
            const own = s.part(mine, EMBD);
            const peer = if (s.peer.len == 0) own else s.peer;
            try s.c.dispatch(p, &.{ s.part(s.w.res, STREAMS), own, peer, s.part(s.w.low, hyper.LOW), s.part(s.w.xn, STREAMS), gamma }, bytesOf(&push), .{ n, 1, 1 });
            try s.sync("hc combine");
        }

        /// Batches are bound by the PCIe transfer, single tokens by its latency.
        fn precision(s: *const Recorder) tp.AllReduce.Precision {
            return if (s.few() or s.alone()) .full else .half;
        }

        /// Tokens `at..at + n` of a buffer with `floats` values per token.
        fn range(x: Span, floats: u64, at: u32, n: u32) Span {
            return x.sub(at * floats * 4, n * floats * 4);
        }

        /// First token of the other GPU.
        fn other(s: *const Recorder) u32 {
            return if (s.g == 0) s.own else 0;
        }

        const Stage = enum { recurrent, attention, experts, draft_keys };

        /// Products with the mixed inputs `x` that begin a stage of block `i`, for `n` tokens from `at` on.
        fn inputs(s: *Recorder, stage: Stage, i: usize, at: u32, n: u32) !void {
            const x = range(s.w.x, EMBD, at, n);
            for (s.shares) |*r| {
                const w = &r.work;
                const b = r.block(i).?;
                switch (stage) {
                    .recurrent => {
                        const d = &b.mixer.recurrent;
                        const all = HK * 768;
                        try s.product(2048, d.proj, x, range(w.proj, all, at, n), .{ .n_tok = n, .rows = all, .y_stride = all }, 1);
                        try s.product(2048, d.rates, x, range(w.rates, HK * 4, at, n), .{ .n_tok = n, .rows = HK * 4, .y_stride = HK * 4 }, 1);
                    },
                    .attention, .draft_keys => {
                        const a = &b.mixer.attention;
                        const y = range(w.proj, sa.PROJ, at, n);
                        if (stage == .attention) try s.product(2048, a.query, x, y, .{ .n_tok = n, .rows = sa.PROJ - KV_ROWS, .y_stride = sa.PROJ }, 1);
                        try s.product(2048, a.kv, x, y, .{ .n_tok = n, .rows = KV_ROWS, .y_off = sa.PROJ - KV_ROWS, .y_stride = sa.PROJ }, 1);
                    },
                    .experts => {
                        const push = mm.Push{ .n_tok = n, .rows = HID, .y_stride = HID };
                        const y = range(w.shared_hidden, HID, at, n);
                        if (s.tiled) {
                            const pipe = try s.pipeline(.{ .tiled = .{ .ty = b.shared_in.ty, .mode = .expert_in } });
                            try s.c.dispatch(pipe, &.{ b.shared_in.data, b.shared_in.head, x, y }, bytesOf(&push), tm.groups(.expert_in, HID, n, 1));
                        } else {
                            const o = mm.Options{ .ty = b.shared_in.ty, .mode = .expert_in, .k = BATCH_K, .group = .dense, .rows_per_wg = 8 };
                            try s.c.dispatch(try s.pipeline(.{ .packed_ = o }), &.{ b.shared_in.data, b.shared_in.head, x, y, w.groups, w.list }, bytesOf(&push), mm.groups(o, HID, n, 1));
                        }
                    },
                }
            }
            const b = s.r.block(i).?;
            const y = range(s.w.index, sa.INDEX, at, n);
            switch (stage) {
                .recurrent => {},
                .attention => try s.product(2048, b.mixer.attention.index, x, y, .{ .n_tok = n, .rows = sa.INDEX, .y_stride = sa.INDEX }, 1),
                .draft_keys => try s.product(2048, b.mixer.attention.index, x, y, .{ .n_tok = n, .rows = 128, .row0 = sa.INDEX - 128, .y_off = sa.INDEX - 128, .y_stride = sa.INDEX }, 1),
                .experts => try s.product(2048, b.router, x, range(s.w.logit, moe.LOGITS, at, n), .{ .n_tok = n, .rows = moe.EXPERTS + 1, .y_stride = moe.LOGITS }, 1),
            }
        }

        /// Begins a stage. If each GPU has mixed the inputs of its own tokens, both get all of them: they are FP16 values
        /// already. The products of the own tokens run during the transfers.
        fn begin(s: *Recorder, stage: Stage, i: usize, label: []const u8) !void {
            if (s.split) {
                const ar = &s.m.ar.?;
                const at = s.other();
                const n = s.n - s.own;
                try ar.put(s.c, s.g, s.op, s.part(s.w.x, EMBD), s.own * EMBD, .half);
                ar.publish(s.c, s.g, s.op);
                try s.inputs(stage, i, s.at, s.own);
                try ar.receive(s.c, s.g, s.op);
                try ar.get(s.c, s.g, s.op, range(s.w.x, EMBD, at, n), n * EMBD, .half);
                s.op += 1;
                try s.sync("gather");
                try s.inputs(stage, i, at, n);
            } else try s.inputs(stage, i, 0, s.n);
            try s.sync(label);
        }

        /// The operation that computes the partial results `out` of a stage.
        fn output(s: *Recorder, stage: Stage, i: usize, at: u32, n: u32) !void {
            for (s.shares) |*r| {
                const w = &r.work;
                const b = r.block(i).?;
                const y = range(w.out, EMBD, at, n);
                const push = mm.Push{ .n_tok = n, .rows = EMBD };
                switch (stage) {
                    // `query` is the gated output here.
                    .recurrent => try s.product(2048, b.mixer.recurrent.out, range(w.query, EMBD, at, n), y, push, 1),
                    .attention => try s.product(2048, b.mixer.attention.out, range(w.heads, EMBD, at, n), y, push, 1),
                    .experts => try s.c.dispatch(if (s.few()) &s.r.pipes.mix_parts else &s.r.pipes.mix, &.{ range(w.logit, moe.LOGITS, at, n), range(w.weight, moe.USED, at, n), range(w.expert, moe.USED * EMBD, at, n), range(w.shared, EMBD, at, n), y }, &.{}, .{ n, if (s.few()) MIX_PARTS else 1, 1 }),
                    .draft_keys => unreachable,
                }
            }
        }

        /// Ends a stage: exchanges the partial results. What the peer needs is computed first and sent during the rest.
        fn finish(s: *Recorder, stage: Stage, i: usize, label: []const u8) !void {
            if (s.split) {
                const ar = &s.m.ar.?;
                const n = s.n - s.own;
                try s.output(stage, i, s.other(), n);
                try s.sync(label);
                try ar.put(s.c, s.g, s.op, range(s.w.out, EMBD, s.other(), n), n * EMBD, .half);
                ar.publish(s.c, s.g, s.op);
                try s.output(stage, i, s.at, s.own);
                s.c.sync();
                try ar.receive(s.c, s.g, s.op);
                s.peer = ar.theirs(s.g, s.op, s.own * EMBD, .half);
            } else {
                try s.output(stage, i, 0, s.n);
                try s.sync(label);
                s.peer = if (s.m.ar) |*ar| try ar.exchange(s.c, s.g, s.op, s.w.out, s.n * EMBD, s.precision()) else range(s.shares[1].work.out, EMBD, 0, s.n);
            }
            s.op += 1;
            if (!s.alone()) try s.c.mark("reduce");
        }

        /// Lets the CPU go on. There must be no exchanges after this.
        fn signal(s: *Recorder) void {
            if (s.m.ar) |*ar| ar.signal(s.c, s.g, s.op) else s.c.barrier();
            s.op += 1;
        }

        fn stop(s: *Recorder) !u32 {
            s.signal();
            try s.c.end();
            return s.op;
        }

        fn recurrent(s: *Recorder, i: usize) !void {
            const eps = s.m.spec.rms_eps;
            const sg = s.m.gpus[s.g].ctx.subgroup_size;
            const p = &s.r.pipes;
            try s.begin(.recurrent, i, "dn in");
            for (s.shares) |*r| {
                const w = &r.work;
                const d = &r.block(i).?.mixer.recurrent;
                try s.c.dispatch(if (s.track) &p.conv_track else &p.conv, &.{ w.proj, d.taps, d.hist, w.conv, w.prm }, bytesOf(&dn.ConvPush{ .n_tok = s.n, .stride = s.stride() }), .{ HK * 128 / sg, 1, 1 });
            }
            try s.sync("dn conv");
            for (s.shares) |*r| {
                const w = &r.work;
                const d = &r.block(i).?.mixer.recurrent;
                try s.c.dispatch(if (s.track) &p.state_track else &p.state, &.{ d.state, w.conv, w.conv, w.rates, d.a_dt, w.heads, w.prm }, bytesOf(&dn.StatePush{ .n_tok = s.n, .eps = eps, .stride = s.stride() }), .{ HK * 512 / sg, 1, 1 });
            }
            try s.sync("dn state");
            for (s.shares) |*r| {
                const w = &r.work;
                try s.c.dispatch(&p.gate, &.{ w.heads, r.block(i).?.mixer.recurrent.norm, w.proj, w.query }, bytesOf(&dn.GatePush{ .eps = eps }), .{ HK * 2, s.n, 1 });
            }
            try s.sync("dn gate");
            try s.finish(.recurrent, i, "project");
        }

        fn attention(s: *Recorder, i: usize) !void {
            const p = &s.r.pipes;
            const eps = bytesOf(&sa.EpsPush{ .eps = s.m.spec.rms_eps });
            try s.begin(.attention, i, "attn in");
            for (s.shares) |*r| {
                const w = &r.work;
                const a = r.attention(i).?;
                try s.c.dispatch(&p.prep, &.{ w.proj, a.norm, r.rope, w.prm, w.query, a.keys, a.values }, eps, .{ 9, s.n, 1 });
            }
            {
                const w = s.w;
                const a = s.r.attention(i).?;
                try s.c.dispatch(&p.index_query, &.{ w.index, a.index_norm, s.r.rope, w.prm, w.index_query }, eps, .{ 4, s.n, 1 });
                try s.c.dispatch(&p.index_pool, &.{ w.index, a.index_norm, s.r.rope, w.prm, a.tail, a.pool }, eps, .{ s.n, 1, 1 });
                try s.sync("attn prep");
                const cap = s.m.opts.context / sa.BLOCK;
                try s.c.dispatch(&p.score, &.{ w.index_query, a.pool, w.prm, w.scores }, bytesOf(&sa.SelectPush{ .cap = cap }), .{ std.math.divCeil(u32, cap, sa.PART) catch unreachable, s.n, 1 });
                s.c.barrier();
                try s.c.dispatch(&p.select, &.{ w.prm, w.scores, w.selected }, bytesOf(&sa.SelectPush{ .cap = cap }), .{ s.n, 1, 1 });
                try s.c.dispatch(&p.index_tail, &.{ w.index, w.prm, a.tail }, bytesOf(&sa.TokPush{ .n_tok = s.n }), .{ 1, 1, 1 });
                try s.sync("attn select");
            }
            const many = s.n >= ATTEND_BATCH;
            if (s.few()) {
                for (s.shares) |*r| {
                    const w = &r.work;
                    const a = r.attention(i).?;
                    try s.c.dispatch(&p.attend_parts, &.{ w.query, a.keys, a.values, w.selected, w.prm, w.part }, &.{}, .{ HK * ATTEND_PARTS, s.n, 1 });
                }
                s.c.barrier();
                for (s.shares) |*r| try s.c.dispatch(&p.attend_join, &.{ r.work.part, r.work.proj, r.work.heads }, &.{}, .{ HK, s.n, 1 });
            } else for (s.shares) |*r| {
                const w = &r.work;
                const a = r.attention(i).?;
                try s.c.dispatch(if (many) &p.attend_batch else &p.attend, &.{ w.query, a.keys, a.values, w.selected, w.prm, w.proj, w.heads }, &.{}, if (many) .{ s.n, 1, 1 } else .{ HK, s.n, 1 });
            }
            try s.sync("attn");
            try s.finish(.attention, i, "project");
        }

        /// Some of a block's experts, for a share, in the same memory.
        const Pool = struct { r: *Rank, x: Experts, first: u32, n: u32 };

        fn experts(s: *Recorder, i: usize) !void {
            const w = s.w;
            const p = &s.r.pipes;
            const b = s.r.block(i).?;
            // Few tokens rarely share experts, so grouping them would not pay.
            const single = s.few();
            const kx: u32 = if (single) 1 else BATCH_K_EXPERT;
            const tiled = s.tiled and s.n >= TILED_EXPERTS;
            try s.begin(.experts, i, "router");
            const routing = [_]Span{ w.logit, w.list, w.weight, w.count, b.slots, b.uses };
            try s.c.dispatch(if (single) &p.topk else &p.topk_lists, routing[0..if (s.m.profiled) 6 else 4], bytesOf(&moe.TopKPush{ .cap = s.n }), .{ s.n, 1, 1 });
            for (s.shares) |*r| try s.product(256, r.block(i).?.shared_out, r.work.shared_hidden, r.work.shared, .{ .n_tok = s.n, .rows = EMBD, .x_stride = HID }, 1);
            try s.sync("topk");
            var list: [4]Pool = undefined;
            var n: usize = 0;
            for (s.shares) |*r| {
                const x = r.block(i).?;
                if (x.pinned > 0) {
                    list[n] = .{ .r = r, .x = x.hot, .first = 0, .n = x.pinned };
                    n += 1;
                }
                if (x.pinned < moe.EXPERTS) {
                    list[n] = .{ .r = r, .x = x.cold, .first = x.pinned, .n = moe.EXPERTS - x.pinned };
                    n += 1;
                }
            }
            const pools = list[0..n];
            const partial = b.pinned > 0 and b.pinned < moe.EXPERTS;
            const any = pools[0].x;
            const oi = mm.Options{ .ty = any.in.ty, .mode = .expert_in, .k = kx, .rows_per_wg = if (single) 8 else 32, .group = if (single) .single else .lists, .partial = partial };
            const oo = mm.Options{ .ty = any.out.ty, .mode = .expert_out, .cols = 256, .k = kx, .rows_per_wg = 64, .group = oi.group, .partial = partial };
            const pin = try s.pipeline(if (tiled) .{ .tiled = .{ .ty = oi.ty, .mode = oi.mode, .group = .lists, .partial = partial } } else .{ .packed_ = oi });
            const pout = try s.pipeline(if (tiled) .{ .tiled = .{ .ty = oo.ty, .mode = oo.mode, .cols = 256, .group = .lists, .partial = partial } } else .{ .packed_ = oo });
            const gi = if (tiled) tm.rowGroups(.expert_in, HID) else mm.groups(oi, HID, 1, 1)[0];
            const go = if (tiled) tm.rowGroups(.expert_out, EMBD) else mm.groups(oo, EMBD, 1, 1)[0];
            if (!single) {
                try s.c.dispatch(if (tiled) &p.plan_tiled else &p.plan, &.{ w.count, w.groups }, bytesOf(&moe.PlanPush{ .in_groups = gi, .out_groups = go }), .{ 1, 1, 1 });
                s.c.barrier();
                try s.c.mark("topk");
            }
            for (pools) |x| {
                const push = mm.Push{ .n_tok = s.n, .rows = HID, .y_stride = HID, .aux = s.n, .row0 = if (partial) x.first else 0, .z_rows = if (partial) x.n else 0 };
                const spans = [_]Span{ x.x.in.data, x.x.in.head, w.x, x.r.work.expert_hidden, w.groups, w.list };
                if (single) try s.c.dispatch(pin, &spans, bytesOf(&push), .{ gi, moe.USED * s.n, 1 }) else try s.c.dispatchIndirect(pin, &spans, bytesOf(&push), w.groups);
            }
            try s.sync("experts in");
            for (pools) |x| {
                const push = mm.Push{ .n_tok = s.n, .rows = EMBD, .x_stride = HID, .aux = s.n, .row0 = if (partial) x.first else 0, .z_rows = if (partial) x.n else 0 };
                const spans = [_]Span{ x.x.out.data, x.x.out.head, x.r.work.expert_hidden, x.r.work.expert, w.groups, w.list };
                if (single) try s.c.dispatch(pout, &spans, bytesOf(&push), .{ go, moe.USED * s.n, 1 }) else try s.c.dispatchIndirect(pout, &spans, bytesOf(&push), w.groups.sub(16, 16));
            }
            try s.sync("experts out");
            try s.finish(.experts, i, "mix");
        }

        fn inject(s: *Recorder, x: *const Ngram) !void {
            const w = s.w;
            try s.product(2048, x.key, w.ngram, w.key, .{ .n_tok = s.n, .rows = STREAMS, .y_stride = STREAMS }, 1);
            try s.product(2048, x.value, w.ngram, w.value, .{ .n_tok = s.n, .rows = EMBD }, 1);
            try s.sync("ngram");
            try s.c.dispatch(&s.r.pipes.ngram_gate, &.{ w.key, w.value, w.res, x.norms, w.ngate, w.npart }, bytesOf(&ng.GatePush{ .eps = s.m.spec.rms_eps }), .{ s.n, 1, 1 });
            try s.sync("ngram");
            try s.c.dispatch(if (s.track) &s.r.pipes.ngram_conv_track else &s.r.pipes.ngram_conv, &.{ w.res, w.value, w.ngate, w.npart, x.taps, x.hist, w.prm }, bytesOf(&ng.ConvPush{ .n_tok = s.n, .stride = s.stride() }), .{ STREAMS / 4 / 64, 1, 1 });
            try s.sync("ngram");
        }

        /// Input streams of the draft block for all tokens, mixed for its attention. Afterwards `Work.hidden` holds the
        /// streams of the trunk's last tokens.
        fn draftInput(s: *Recorder, d: *const Draft, keep: bool) !void {
            const w = s.w;
            const p = &s.r.pipes;
            const joined = w.draft_embed.sub(MAX_BATCH * EMBD * 4, MAX_BATCH * EMBD * 4);
            try s.c.dispatch(&p.draft_input, &.{ w.emb, w.hidden, w.res, d.norms, w.prm, w.draft_embed, w.draft_hidden }, bytesOf(&dh.InputPush{ .eps = s.m.spec.rms_eps, .t0 = s.at }), .{ s.own, 1, 1 });
            s.c.barrier();
            if (keep) {
                try s.keepStreams(if (s.track) s.n else 1);
                s.c.sync();
            }
            try s.product(2048, d.embed, s.part(w.draft_embed, EMBD), s.part(joined, EMBD), .{ .n_tok = s.own, .rows = EMBD }, 1);
            try s.product(2048, d.hidden, s.part(w.draft_hidden, STREAMS), s.part(w.res, STREAMS), .{ .n_tok = s.own, .rows = EMBD, .x_stride = STREAMS, .y_stride = STREAMS, .z_x = EMBD, .z_y = EMBD }, 4);
            try s.sync("draft");
            s.peer = .{};
            try s.streams(&p.draft_join, joined, d.block.mix.gamma, 0, s.own);
            try s.mixStreams(&d.block.mix, hyper.LOW, s.own);
        }

        /// Saves the residual streams of the last `n` tokens.
        fn keepStreams(s: *Recorder, n: u32) !void {
            try s.c.dispatch(&s.r.pipes.keep, &.{ s.w.res, s.w.hidden, s.w.prm }, bytesOf(&@as(u32, s.n - n)), .{ batch_rows.KEEP_GROUPS, n, 1 });
        }

        /// Fills the draft block's attention caches for the tokens of a trunk batch.
        fn draftKeys(s: *Recorder, d: *const Draft) !void {
            const w = s.w;
            const p = &s.r.pipes;
            const a = &d.block.mixer.attention;
            const eps = s.m.spec.rms_eps;
            try s.draftInput(d, true);
            try s.begin(.draft_keys, s.r.blocks.len, "draft");
            for (s.shares) |*r| {
                const own = r.attention(r.blocks.len).?;
                try s.c.dispatch(&p.draft_keys, &.{ r.work.proj, own.norm, r.rope, w.prm, r.work.query, own.keys, own.values }, bytesOf(&sa.EpsPush{ .eps = eps }), .{ 1, s.n, 1 });
            }
            try s.c.dispatch(&p.index_pool, &.{ w.index, a.index_norm, s.r.rope, w.prm, a.tail, a.pool }, bytesOf(&sa.EpsPush{ .eps = eps }), .{ s.n, 1, 1 });
            try s.sync("draft");
            try s.c.dispatch(&p.index_tail, &.{ w.index, w.prm, a.tail }, bytesOf(&sa.TokPush{ .n_tok = s.n }), .{ 1, 1, 1 });
            try s.sync("draft");
        }
    };

    /// Tokens per workgroup in products. Batches of all sizes use the same kernels, whose rounding is then the same too:
    /// a tracked batch gives bit for bit the predictions of single tokens.
    /// Few rows per workgroup (`rows_per_wg`, here and below) keep the whole GPU busy even with one token.
    const BATCH_K = 4;
    const MIX_PARTS = 4;
    const ATTEND_PARTS = 8;
    /// Smallest batches for which decoding whole weight tiles pays off, in general and for the experts, each of which
    /// sees only a few of the tokens.
    const TILED = 96;
    const TILED_EXPERTS = 448;
    /// Smallest batches with enough tokens to keep a GPU busy with one attention workgroup each.
    const ATTEND_BATCH = 64;
    const BATCH_K_EXPERT = 4;

    fn record(self: *Model, g: usize, c: *tp.Cmd, shape: Shape) !u32 {
        const r = &self.ranks[g];
        const w = &r.work;
        const n = shape.n;
        const shares = if (self.n_gpu == 1) &self.ranks else self.ranks[g..][0..1];
        var s = Recorder{ .m = self, .g = g, .r = r, .shares = shares, .c = c, .w = w, .n = n, .own = n, .track = shape.tracked(), .tiled = n >= TILED and self.tiles };
        try c.begin();
        if (shape.kind == .draft) return self.recordDraft(&s);
        c.copy(r.input.sub(0, n * @sizeOf(Row)), w.prm);
        c.copy(r.input.sub(EMB_AT, n * EMBD * 4), w.emb);
        c.copy(r.input.sub(NGRAM_AT, n * EMBD * 4), w.ngram);
        c.barrier();
        try c.mark("input");
        const combine_norm = if (s.precision() == .half) &r.pipes.combine_norm_half else &r.pipes.combine_norm;
        const combine = if (s.precision() == .half) &r.pipes.combine_half else &r.pipes.combine;
        for (r.blocks, 0..) |*b, i| {
            // Operating systems reset a GPU that works on one submission for too long.
            if (s.alone() and n > FEW and i > 0) try c.pause();
            if (i == 0) {
                if (b.ngram != null) return error.UnsupportedShape;
                try s.streams(&r.pipes.init_norm, w.emb, b.mix.gamma, 0, n);
            } else if (b.ngram) |*x| {
                try s.streams(combine, w.out, b.mix.gamma, 0, n);
                try s.inject(x); // convolves the streams of successive tokens
                if (s.tiled and !s.alone()) s.divide();
                try s.streams(&r.pipes.norm, w.out, b.mix.gamma, 0, s.own);
            } else try s.streams(combine_norm, w.out, b.mix.gamma, 0, s.own);
            try s.mixStreams(&b.mix, hyper.LOW, s.own);
            switch (b.mixer) {
                .recurrent => try s.recurrent(i),
                .attention => try s.attention(i),
            }
            if (self.trace_ops == s.op) return s.stop();
            // Without predictions, the last expert layer has no effect on any state.
            if (i + 1 == r.blocks.len and shape.logits == .none and r.draft == null) break;
            try s.streams(combine_norm, w.out, b.ffn.gamma, 0, s.own);
            try s.mixStreams(&b.ffn, hyper.LOW, s.own);
            try s.experts(i);
            if (self.trace_ops == s.op) return s.stop();
        }
        const rows: u32 = switch (shape.logits) {
            .none => 0,
            .last => 1,
            .each => n,
        };
        const split = s.split;
        if (split and (rows > 0 or r.draft != null)) {
            try s.streams(combine, w.out, r.head.gamma, 0, s.own);
            try s.boundary();
            s.split = false;
            if (rows > 0) try s.streams(&r.pipes.norm, w.out, r.head.gamma, n - 1, 1);
        } else if (rows == n) {
            try s.streams(combine_norm, w.out, r.head.gamma, 0, n);
        } else if (r.draft != null) {
            try s.streams(combine, w.out, r.head.gamma, 0, n);
            if (rows > 0) try s.streams(&r.pipes.norm, w.out, r.head.gamma, n - 1, 1);
        } else if (rows > 0) try s.streams(combine_norm, w.out, r.head.gamma, n - 1, 1);
        if (rows > 0) {
            try s.mixStreams(&r.head, LOW, rows);
            const half = self.n_vocab / 2;
            for (shares) |*x| try s.product(2048, x.output, w.x, x.work.vocab, .{ .n_tok = rows, .rows = half, .y_stride = half }, 1);
            c.sync();
            for (shares, g..) |*x, me| {
                const push = batch_rows.EmitPush{ .t0 = n - rows, .half = half, .lead = self.leadRows(), .me = @intCast(me) };
                try c.dispatch(&r.pipes.emit, &.{ x.work.vocab, r.logits, w.prm }, bytesOf(&push), .{ std.math.divCeil(u32, half, 4 * 64) catch unreachable, rows, 1 });
            }
            // What follows is only for the next batch, which will wait for it on the GPU.
            if (!split) s.signal() else c.barrier();
            try c.mark("output");
        }
        s.split = split;
        if (r.draft) |*d| try s.draftKeys(d);
        if (split or rows == 0) return s.stop();
        c.barrier();
        try c.end();
        return s.op;
    }

    /// Output rows are split between the shares in two runs: tokens below `2 leadRows()`, which the draft block can
    /// propose, then the others.
    fn leadRows(self: *const Model) u32 {
        return @min(DRAFT_VOCAB, self.n_vocab / 512 * 512) / 2;
    }

    /// One token of each of some streams through the draft block: its input is a row of `Work.hidden` and an embedding.
    fn recordDraft(self: *Model, s: *Recorder) !u32 {
        const r = s.r;
        const c = s.c;
        const w = s.w;
        const n = s.n;
        const d = &r.draft.?;
        c.copy(r.input.sub(0, n * @sizeOf(Row)), w.prm);
        c.copy(r.input.sub(EMB_AT, n * EMBD * 4), w.emb);
        c.barrier();
        try s.draftInput(d, false);
        try s.attention(r.blocks.len);
        try s.streams(&r.pipes.combine_norm, w.out, d.block.ffn.gamma, 0, n);
        try s.mixStreams(&d.block.ffn, hyper.LOW, n);
        try s.experts(r.blocks.len);
        try s.streams(&r.pipes.combine_norm, w.out, d.head.gamma, 0, n);
        try s.keepStreams(n);
        try s.mixStreams(&d.head, LOW, n);
        const lead = self.leadRows();
        for (s.shares) |*x| try s.product(2048, x.output, w.x, x.work.vocab, .{ .n_tok = n, .rows = lead, .y_stride = lead }, 1);
        try s.sync("output");
        for (s.shares, s.g..) |*x, me| try c.dispatch(&r.pipes.draft_pick, &.{ x.work.vocab, r.picks.sub(me * MAX_STREAMS * PICK_BYTES, n * PICK_BYTES) }, bytesOf(&dh.PickPush{ .rows = lead }), .{ n, 1, 1 });
        try c.mark("output");
        return s.stop();
    }

    // --- evaluation --------------------------------------------------------------------------------------------------

    fn prediction(self: *const Model, slot: usize) []f32 {
        return self.host_logits.slice(f32, slot * self.n_vocab * 4, self.n_vocab);
    }

    fn tokens(self: *const Model, seq: usize) *std.ArrayList(u32) {
        return &self.cache.sequences[seq].tokens;
    }

    /// Turns cooperative matrices on or off, if the GPUs have them.
    pub fn useTiles(self: *Model, on: bool) void {
        self.tiles = on and self.hasMatrices();
        for (&self.recordings) |*r| r.shape = null;
    }

    /// Waits until the device belongs to this thread. The caller holds `gate`.
    fn enter(self: *Model) void {
        const mine = self.tickets;
        self.tickets += 1;
        while (self.serving != mine) self.changed.waitUncancelable(self.io, &self.gate);
    }

    fn leave(self: *Model) void {
        self.serving += 1;
        self.changed.broadcast(self.io);
    }

    /// Consecutive tokens that continue a sequence.
    const Run = struct {
        seq: usize,
        toks: []const u32,
        /// The state before the first token is in the first of these slots. The state after each token goes to its own, or if
        /// there is only one slot, the last state goes there.
        slots: []const u8,
    };

    /// Evaluates one batch. The caller has the device and adds the tokens to their sequences.
    fn step(self: *Model, runs: []const Run, want: @FieldType(Shape, "logits")) !void {
        var n: usize = 0;
        for (runs) |r| {
            for (r.toks, 0..) |_, i| {
                self.input.slice(Row, 0, MAX_BATCH)[n + i] = self.rowOf(r.seq, self.tokens(r.seq).items.len + i, .{
                    .store = r.slots[@min(i, r.slots.len - 1)],
                    .load = if (i == 0) r.slots[0] else batch_rows.NONE,
                    .before = if (i == 0) r.slots[0] else batch_rows.NONE,
                    .first = @intCast(n),
                });
            }
            try self.embed(r, n);
            n += r.toks.len;
        }
        const shape = Shape{ .n = @intCast(n), .logits = if (n == 1 and want == .last) .each else want };
        const rec = &self.recordings[if (shape.tracked()) 1 + n else if (shape.logits == .each) 0 else if (want != .none) 2 else if (n == MAX_BATCH) 1 else 2];
        try self.prepareRecording(rec, shape);
        try self.countTokens(n);
        try self.submit(rec);
    }

    const Slots = struct { store: u32, load: u32 = batch_rows.NONE, before: u32, first: u32 };

    fn rowOf(self: *const Model, seq: usize, pos: usize, s: Slots) Row {
        std.debug.assert(pos < self.opts.context);
        return .{
            .pos = @intCast(pos),
            .cache = @intCast(seq * self.opts.context),
            .tail = @intCast(seq * (tailBytes(&self.ranks[0]) / 512)),
            .load = s.load,
            .store = s.store,
            .before = s.before,
            .first = s.first,
        };
    }

    /// Host-side embeddings of a run whose first token is number `at` of the batch.
    fn embed(self: *Model, r: Run, at: usize) !void {
        const emb = self.input.slice(f32, EMB_AT + at * EMBD * 4, r.toks.len * EMBD);
        const ngr = self.input.slice(f32, NGRAM_AT + at * EMBD * 4, r.toks.len * EMBD);
        const row = pack.nativeBytes(self.embed_type, EMBD);
        const dim: usize = self.ngrams.dim;
        const cell = pack.nativeBytes(self.table_type, dim);
        var cells: [spec.NgramSpec.MAX_HEADS]u64 = undefined;
        const heads = self.ngrams.heads();
        const seen = self.tokens(r.seq).items;
        var last = [2]?u32{ if (seen.len > 0) seen[seen.len - 1] else null, if (seen.len > 1) seen[seen.len - 2] else null };
        for (r.toks, 0..) |t, i| {
            if (t >= self.n_vocab) return error.InvalidToken;
            try quant.dequantRow(self.embed_type, self.embeddings.bytes[t * row ..][0..row], emb[i * EMBD ..][0..EMBD]);
            self.ngrams.rows(.{ t, last[0], last[1] }, &cells);
            last[1] = last[0];
            last[0] = t;
            for (cells[0..heads], 0..) |c, h| {
                try quant.dequantRow(self.table_type, self.table.bytes[@as(usize, @intCast(c)) * cell ..][0..cell], ngr[i * EMBD + h * dim ..][0..dim]);
            }
        }
    }

    fn prepareRecording(self: *Model, rec: *Recording, shape: Shape) !void {
        if (std.meta.eql(rec.shape, @as(?Shape, shape))) return;
        rec.shape = null;
        if (!rec.ready) {
            var made: usize = 0;
            errdefer for (rec.cmd[0..made]) |*c| c.deinit();
            for (rec.cmd[0..self.n_gpu], self.gpus[0..self.n_gpu]) |*c, *g| {
                c.* = try tp.Cmd.init(g, .{ .max_sets = if (shape.kind == .trunk) 4096 else 256, .profile = self.opts.profile });
                c.how = self.opts.sync;
                // A large batch may move all host experts and has no reductions after which a stall would show.
                if (self.n_gpu == 1) c.timeout_s = 120;
                made += 1;
            }
            rec.ready = true;
        }
        for (0..self.n_gpu) |g| rec.ops = try self.record(g, &rec.cmd[g], shape);
        rec.shape = shape;
    }

    /// After a failure, the states of all streams are unknown.
    fn submit(self: *Model, rec: *Recording) !void {
        (if (self.ar) |*ar| ar.run(self.io, .{ &rec.cmd[0], &rec.cmd[1] }, rec.ops) else rec.cmd[0].run()) catch |e| {
            self.fail();
            return e;
        };
    }

    fn fail(self: *Model) void {
        self.gate.lockUncancelable(self.io);
        defer self.gate.unlock(self.io);
        self.dirty = true;
    }

    /// A text that one thread continues.
    pub const Stream = struct {
        m: *Model = undefined,
        /// `decoding` ones need another batch soon, `waiting` ones now.
        phase: enum { closed, idle, decoding, waiting, taken } = .closed,
        /// The next batch waits for this stream.
        awaited: bool = false,
        /// Did not come back in time for the last batch: do not wait for it again.
        late: bool = false,
        failed: ?anyerror = null,
        seq: usize = undefined,
        /// Its tokens in the last batch, and where the state and the prediction after each are.
        toks: [MAX_TRACK]u32 = undefined,
        slots: [MAX_TRACK]u8 = undefined,
        n: usize = 1,
        /// The last of them that belongs to the text.
        row: usize = 0,
        guesses: Guesses = .{},
        /// Text that the next tokens may resemble, for example an earlier answer to a similar prompt. The caller owns it.
        prior: []const u32 = &.{},
        stats: Stats = .{},
        /// The prompt that `start` evaluates.
        prefill: prefix_cache.Prefill = .{},
        /// Tokens that needed no evaluation when the stream was opened.
        reused: usize = 0,

        pub fn position(s: *const Stream) usize {
            return s.m.tokens(s.seq).items.len;
        }

        pub fn logits(s: *const Stream) []f32 {
            return s.m.prediction(s.slots[s.row]);
        }

        /// The stream stops decoding, or wants another batch.
        fn arrive(s: *Stream, phase: @FieldType(Stream, "phase")) void {
            s.phase = phase;
            if (s.awaited) _ = s.m.missing.fetchSub(1, .acq_rel);
            s.awaited = false;
        }

        /// Gives up the states of guesses that were not taken.
        fn settle(s: *Stream) void {
            for (s.slots[s.row + 1 .. s.n]) |x| s.m.slots[x] = false;
            s.slots[0] = s.slots[s.row];
            s.n = 1;
            s.row = 0;
        }

        fn run(s: *const Stream, toks: []const u32) Run {
            return .{ .seq = s.seq, .toks = toks, .slots = s.slots[0..s.n] };
        }

        /// Appends tokens to the text. Afterwards `logits()` holds the prediction after the last one, if requested.
        pub fn eval(s: *Stream, toks: []const u32, want_logits: bool) !void {
            const m = s.m;
            if (toks.len == 0) return error.EmptyBatch;
            if (s.position() + toks.len > m.opts.context) return error.ContextFull;
            m.gate.lockUncancelable(m.io);
            defer m.gate.unlock(m.io);
            s.arrive(.idle);
            s.settle();
            s.guesses = .{};
            var at: usize = 0;
            while (at < toks.len) {
                const part = toks[at..][0..@min(toks.len - at, MAX_BATCH)];
                at += part.len;
                m.enter(); // others get their turn between the batches
                defer m.leave();
                if (m.dirty) return error.StateLost;
                try m.tokens(s.seq).ensureUnusedCapacity(m.gpa, part.len);
                {
                    m.gate.unlock(m.io);
                    defer m.gate.lockUncancelable(m.io);
                    try m.step(&.{s.run(part)}, if (want_logits and at == toks.len) .last else .none);
                }
                m.tokens(s.seq).appendSliceAssumeCapacity(part);
            }
        }

        /// Edits the recurrent state with the state adapter. Call this once per answer, between the choice of its first token
        /// and the evaluation of that token. `logits()` stays as it is. Strength 0 does nothing at all.
        pub fn steer(s: *Stream, amount: f32) !void {
            const m = s.m;
            if (try state_adapter.validStrength(amount) == 0) return;
            if (m.editor == null) return error.NoStateAdapter;
            m.gate.lockUncancelable(m.io);
            defer m.gate.unlock(m.io);
            s.arrive(.idle);
            s.settle(); // guesses were evaluated without the edit
            s.guesses = .{};
            m.enter();
            defer m.leave();
            if (m.dirty) return error.StateLost;
            m.cache.sequences[s.seq].edited = true;
            m.gate.unlock(m.io);
            defer m.gate.lockUncancelable(m.io);
            errdefer m.fail();
            try m.editState(s.slots[0], amount);
        }

        /// Evaluates the rest of `prefill`, and saves the states that it says.
        fn finishPrompt(s: *Stream) !void {
            const m = s.m;
            const p = &s.prefill;
            m.gate.lockUncancelable(m.io);
            defer m.gate.unlock(m.io);
            defer p.* = .{};
            while (s.position() < p.want.len) {
                m.enter(); // others get their turn between the batches
                defer m.leave();
                if (m.dirty) return error.StateLost;
                if (p.asked(s.position())) try s.saveNow(false);
                const part = p.want[s.position()..p.end(s.position())];
                p.at += part.len;
                const last = p.at == p.want.len;
                try m.tokens(s.seq).ensureUnusedCapacity(m.gpa, part.len);
                {
                    m.gate.unlock(m.io);
                    defer m.gate.lockUncancelable(m.io);
                    try m.step(&.{s.run(part)}, if (last) .last else .none);
                }
                m.tokens(s.seq).appendSliceAssumeCapacity(part);
                if (p.saves(p.at)) try s.saveNow(last);
            }
        }

        /// Appends one token, like `eval(&.{id}, true)`, and also evaluates guesses of the tokens after it. If the caller
        /// goes on with a guessed token, its prediction is already there. Streams that need a batch at about the same time
        /// share one.
        pub fn advance(s: *Stream, id: u32) !void {
            const m = s.m;
            m.gate.lockUncancelable(m.io);
            defer m.gate.unlock(m.io);
            if (m.dirty) return error.StateLost;
            if (s.row + 1 < s.n and s.toks[s.row + 1] == id) {
                try m.tokens(s.seq).append(m.gpa, id);
                m.slots[s.slots[s.row]] = false;
                s.row += 1;
                switch (s.guesses.from) {
                    .draft => s.stats.draft.right += 1,
                    .lookup => s.stats.lookup.right += 1,
                    .none => {},
                }
                return;
            }
            if (s.position() + 1 > m.opts.context) return error.ContextFull;
            if (id >= m.n_vocab) return error.InvalidToken;
            s.guesses.made = s.n - 1;
            s.guesses.right = s.row;
            s.settle();
            s.toks[0] = id;
            s.failed = null;
            s.late = false;
            s.arrive(.waiting);
            if (m.led) {
                while (s.phase != .decoding) m.changed.waitUncancelable(m.io, &m.gate);
            } else m.serveWaiting();
            if (s.failed) |e| return e;
        }

        /// Remembers the state at the current position, replacing one that is unlikely to be needed. `with_logits`:
        /// `logits()` holds the unchanged prediction for this position, which is kept too.
        pub fn save(s: *Stream, with_logits: bool) !void {
            const m = s.m;
            m.gate.lockUncancelable(m.io);
            defer m.gate.unlock(m.io);
            m.enter();
            defer m.leave();
            if (m.dirty) return error.StateLost;
            try s.saveNow(with_logits);
        }

        /// The caller has the device and holds `gate`.
        fn saveNow(s: *Stream, with_logits: bool) !void {
            const m = s.m;
            const i = m.cache.slotToSave(s.seq) orelse return;
            m.cache.saved[i] = null;
            {
                m.gate.unlock(m.io);
                defer m.gate.lockUncancelable(m.io);
                errdefer m.fail();
                try m.copyState(i, s, false);
                if (with_logits) @memcpy(m.savedLogits(i), s.logits());
            }
            m.cache.noteSaved(i, s.seq, with_logits);
        }

        /// Goes back to an empty text and forgets the present one.
        pub fn restart(s: *Stream) !void {
            const m = s.m;
            m.gate.lockUncancelable(m.io);
            defer m.gate.unlock(m.io);
            s.arrive(.idle);
            s.settle();
            s.guesses = .{};
            m.enter();
            defer m.leave();
            m.cache.restart(s.seq);
            m.gate.unlock(m.io);
            defer m.gate.lockUncancelable(m.io);
            errdefer m.fail();
            try m.clearState(s.slots[0]);
        }

        /// Ends the use of the stream. Later texts can still continue this one.
        pub fn close(s: *Stream) void {
            const m = s.m;
            m.gate.lockUncancelable(m.io);
            defer m.gate.unlock(m.io);
            s.arrive(.idle);
            if (!m.dirty) {
                m.enter();
                defer m.leave();
                if (!m.dirty) s.saveNow(false) catch {};
            }
            s.settle();
            s.release();
        }

        fn release(s: *Stream) void {
            const m = s.m;
            m.slots[s.slots[0]] = false;
            m.cache.sequences[s.seq].busy = false;
            s.phase = .closed;
            m.changed.broadcast(m.io);
        }
    };

    /// Where the guesses of a stream's last batch came from and what became of them.
    const Guesses = struct {
        from: enum { none, draft, lookup } = .none,
        /// The draft block's probabilities.
        stated: [MAX_TRACK - 1]f32 = undefined,
        made: usize = 0,
        right: usize = 0,
        /// Streams in the batch, and what it took for each of them.
        texts: usize = 1,
        ms: f32 = 0,
    };

    /// Starts a stream with the text that shares the most reusable tokens with `want`, or an empty one in place of the least
    /// recently used. Its `position()` is the number of tokens that need no evaluation. If that is all of them, `logits()`
    /// holds the prediction after the last one.
    /// Attention caches only grow, so a saved state is valid while its sequence still starts with the same tokens.
    pub fn open(self: *Model, want: []const u32) !*Stream {
        return self.openFor(want, null);
    }

    /// A stream with the text `want` and the prediction after it. What `want` shares with earlier texts, or with one that
    /// another thread is starting, is copied instead of evaluated: streams that begin the same way evaluate that part once.
    /// `marks` are positions, ascending, where later texts are likely to go on differently. `want` must stay valid until this
    /// returns.
    pub fn start(self: *Model, want: []const u32, marks: []const usize) !*Stream {
        if (want.len == 0) return error.EmptyBatch;
        if (want.len > self.opts.context) return error.ContextFull;
        const s = try self.openFor(want, marks);
        errdefer s.close();
        try s.finishPrompt();
        return s;
    }

    /// Asks the stream that will have the most of `want` evaluated for that state, if it is worth waiting for. The caller
    /// holds `gate`.
    fn awaits(self: *Model, want: []const u32) bool {
        for (self.streams[0..self.places]) |*s| {
            if (s.phase == .closed) break;
        } else return false; // `open` will fail
        var most = self.cache.find(want).len + prefix_cache.Prefill.LEAST;
        var from: ?*Stream = null;
        for (&self.streams) |*s| if (s.phase != .closed) if (s.prefill.offer(want)) |n| if (n >= most) {
            most = n;
            from = s;
        };
        return if (from) |s| s.prefill.ask(most) else false;
    }

    fn openFor(self: *Model, want: []const u32, marks: ?[]const usize) !*Stream {
        self.gate.lockUncancelable(self.io);
        defer self.gate.unlock(self.io);
        while (true) {
            // Every batch wakes this up.
            while (marks != null and !self.dirty and self.awaits(want)) self.changed.waitUncancelable(self.io, &self.gate);
            self.enter();
            if (!self.dirty) {
                if (marks == null or !self.awaits(want)) break;
                self.leave();
                continue;
            }
            // Start over once the streams that lost their state are gone.
            if (for (&self.streams) |*s| {
                if (s.phase != .closed) break false;
            } else true) {
                errdefer self.leave();
                self.reset() catch return error.DeviceLost;
                break;
            }
            self.leave();
            self.changed.waitUncancelable(self.io, &self.gate);
        }
        defer self.leave();
        const s = for (self.streams[0..self.places]) |*s| {
            if (s.phase == .closed) break s;
        } else return error.Busy;
        const plan = self.cache.find(want);
        s.* = .{ .m = self, .phase = .idle, .seq = plan.seq, .reused = plan.len };
        s.slots[0] = self.takeSlot();
        errdefer s.release();
        {
            self.gate.unlock(self.io);
            defer self.gate.lockUncancelable(self.io);
            errdefer self.fail();
            if (plan.fork) |from| try self.copyCaches(from, plan.seq, plan.len);
            if (plan.saved) |i| {
                try self.copyState(i, s, true);
                if (plan.len == want.len) @memcpy(s.logits(), self.savedLogits(i));
            } else try self.clearState(s.slots[0]);
        }
        errdefer self.dirty = true;
        try self.cache.apply(self.gpa, plan, want);
        if (plan.fork != null) try s.saveNow(plan.len == want.len);
        if (marks) |x| s.prefill = .init(want, plan.len, x, MAX_BATCH);
        return s;
    }

    /// There is always one: see `MAX_SLOTS` and `freeRows`.
    fn takeSlot(self: *Model) u8 {
        const i = std.mem.indexOfScalar(bool, self.slots[0..self.n_slot], false).?;
        self.slots[i] = true;
        return @intCast(i);
    }

    /// Most tokens in the next batch of `texts` streams. It leaves a slot for each stream that may still be opened.
    fn freeRows(self: *const Model, texts: usize) usize {
        var unopened: usize = 0;
        for (self.streams[0..self.places]) |*s| unopened += @intFromBool(s.phase == .closed);
        const free = std.mem.count(bool, self.slots[0..self.n_slot], &.{false});
        return @min(self.track, texts + (free -| unopened));
    }

    /// Evaluates a batch for all waiting streams. The caller holds `gate`.
    fn serveWaiting(self: *Model) void {
        self.led = true;
        self.enter();
        self.gather();
        self.led = false;
        var set: [MAX_STREAMS]*Stream = undefined;
        var n: usize = 0;
        for (&self.streams) |*s| if (s.phase == .waiting) {
            s.phase = .taken;
            set[n] = s;
            n += 1;
        };
        const limit = self.freeRows(n);
        const lost = self.dirty;
        self.gate.unlock(self.io);
        const failed: ?anyerror = if (lost) error.StateLost else if (self.decode(set[0..n], limit)) null else |e| e;
        self.gate.lockUncancelable(self.io);
        for (set[0..n]) |s| {
            if (failed == null) {
                s.phase = .decoding;
                self.tokens(s.seq).appendAssumeCapacity(s.toks[0]);
            } else {
                self.dirty = true;
                s.failed = failed;
                s.phase = .decoding;
            }
        }
        self.leave();
    }

    /// Waits for the streams that are about to need a batch, but for no longer than half of the time of one: a batch of their
    /// own would take longer.
    fn gather(self: *Model) void {
        var n: usize = 0;
        for (&self.streams) |*s| if (s.phase == .decoding and !s.late) {
            s.awaited = true;
            n += 1;
        };
        if (n == 0) return;
        self.missing.store(n, .release);
        self.gate.unlock(self.io);
        const t0 = Io.Timestamp.now(self.io, .awake);
        while (self.missing.load(.acquire) > 0 and millis(t0, Io.Timestamp.now(self.io, .awake)) < self.policy.batch[1] / 2) std.atomic.spinLoopHint();
        self.gate.lockUncancelable(self.io);
        for (&self.streams) |*s| if (s.awaited) {
            s.awaited = false;
            s.late = true;
        };
    }

    /// The next token of each stream, with guesses for up to `limit` tokens in total. The caller has the device.
    fn decode(self: *Model, set: []const *Stream, limit: usize) !void {
        for (set) |s| {
            const g = &s.guesses;
            switch (g.from) {
                .draft => self.policy.learnDraft(g.texts, g.ms, g.stated[0..g.made], g.right),
                .lookup => self.policy.learnRepeat(g.texts, g.ms, g.made, g.right),
                .none => {},
            }
            g.* = .{};
        }
        var assigned: [MAX_STREAMS]usize = @splat(1);
        var committed = false;
        errdefer if (!committed) {
            for (set, assigned[0..set.len]) |s, k| s.n = k;
        };
        const drafts = try self.guess(set, limit);
        var runs: [MAX_STREAMS]Run = undefined;
        var total: usize = 0;
        {
            self.gate.lockUncancelable(self.io);
            defer self.gate.unlock(self.io);
            for (set, runs[0..set.len], assigned[0..set.len]) |s, *r, *a| {
                // Appending cannot fail once the batch is done.
                try self.tokens(s.seq).ensureUnusedCapacity(self.gpa, 1);
                for (s.slots[1..s.n]) |*x| {
                    x.* = self.takeSlot();
                    a.* += 1;
                }
                r.* = s.run(s.toks[0..s.n]);
                total += s.n;
            }
        }
        committed = true;
        try self.step(runs[0..set.len], .each);
        for (set) |s| {
            s.guesses.texts = set.len;
            s.guesses.ms = self.policy.cost(set.len, total, drafts);
            s.stats.batches += 1;
        }
    }

    /// Adds likely successors to the tokens of each stream. Returns how long the draft block usually takes for that.
    fn guess(self: *Model, set: []const *Stream, limit: usize) !f32 {
        const policy = &self.policy;
        var total = set.len;
        // Most guesses for each stream, and how many of them come from repeated text.
        var most: [MAX_STREAMS]usize = undefined;
        var found: [MAX_STREAMS]usize = undefined;
        for (set, most[0..set.len], found[0..set.len]) |s, *m, *f| {
            const room = @min(limit - total, self.opts.context - s.position() - 1);
            const seen = self.tokens(s.seq).items;
            f.* = policy.repeat(set.len, total, limit, lookup(seen, s.prior, s.toks[0], s.toks[1..][0..@min(room, self.lookup)]));
            m.* = if (f.* > 0) f.* else @min(room, self.opts.draft);
        }
        // Places go to the guesses that are usually the most likely.
        var part: [MAX_STREAMS]usize = @splat(0);
        for (total..limit) |_| {
            var pick: ?usize = null;
            var top: f32 = 0;
            for (0..set.len) |i| {
                const p = std.math.pow(f32, if (found[i] > 0) policy.repeated else policy.next, @floatFromInt(part[i] + 1));
                if (part[i] < most[i] and p > top) {
                    top = p;
                    pick = i;
                }
            }
            part[pick orelse break] += 1;
        }
        // Texts for which the draft block goes on, those with the most certain guesses first.
        var going: [MAX_STREAMS]usize = undefined;
        var sure: [MAX_STREAMS]f32 = @splat(1);
        var n: usize = 0;
        for (set, 0..) |s, i| {
            if (found[i] > 0) {
                s.guesses.from = .lookup;
                s.n += part[i];
                total += part[i];
                s.stats.lookup.guessed += part[i];
            } else if (most[i] > 0) {
                s.guesses.from = .draft;
                going[n] = i;
                n += 1;
            }
        }
        // The draft block's guesses are not certain enough for more.
        const drafts = @min(limit, total + FEW - set.len);
        var ms: f32 = 0;
        while (true) {
            n = policy.draftFor(set.len, total, drafts, sure[0..n]).n;
            if (n == 0) break;
            var in: [MAX_STREAMS]DraftInput = undefined;
            for (in[0..n], going[0..n]) |*x, i| {
                const s = set[i];
                x.* = .{ .id = s.toks[s.n - 1], .seq = s.seq, .pos = s.position() + s.n - 1, .before = if (s.n == 1) s.slots[0] else DRAFT_ROW + i, .store = DRAFT_ROW + i };
            }
            var picks: [MAX_STREAMS]Pick = undefined;
            try self.draftStep(in[0..n], picks[0..n]);
            ms += policy.draft[n];
            for (0..n) |k| {
                const next = .{ sure[k] * policy.chance(picks[k].p), going[k], picks[k] };
                var j = k;
                while (j > 0 and sure[j - 1] < next[0]) : (j -= 1) {
                    sure[j] = sure[j - 1];
                    going[j] = going[j - 1];
                    picks[j] = picks[j - 1];
                }
                sure[j] = next[0];
                going[j] = next[1];
                picks[j] = next[2];
            }
            const kept = policy.keep(set.len, total, drafts, sure[0..n]);
            n = 0;
            for (0..kept) |k| {
                const s = set[going[k]];
                s.guesses.stated[s.n - 1] = picks[k].p;
                s.toks[s.n] = picks[k].id;
                s.n += 1;
                s.stats.draft.guessed += 1;
                total += 1;
                if (s.n > most[going[k]]) continue;
                going[n] = going[k];
                sure[n] = sure[k];
                n += 1;
            }
        }
        return ms;
    }

    /// A token at `pos` of a sequence. `before` and `store` are rows of `Work.hidden`: for the token before and the result.
    const DraftInput = struct { id: u32, seq: usize, pos: usize, before: usize, store: usize };
    const Pick = struct { id: u32, p: f32 };

    /// The draft block's choices after some tokens.
    fn draftStep(self: *Model, in: []const DraftInput, out: []Pick) !void {
        const rec = &self.recordings[DRAFTS + self.turn * @as(usize, MAX_STREAMS) + in.len - 1];
        self.turn ^= 1;
        try self.prepareRecording(rec, .{ .n = @intCast(in.len), .logits = .last, .kind = .draft });
        const row = pack.nativeBytes(self.embed_type, EMBD);
        for (in, 0..) |x, i| {
            self.input.slice(Row, 0, MAX_STREAMS)[i] = self.rowOf(x.seq, x.pos, .{ .before = @intCast(x.before), .store = @intCast(x.store), .first = @intCast(i) });
            try quant.dequantRow(self.embed_type, self.embeddings.bytes[x.id * row ..][0..row], self.input.slice(f32, EMB_AT + i * EMBD * 4, EMBD));
        }
        try self.countTokens(in.len);
        try self.submit(rec);
        for (out, 0..) |*o, i| {
            var best: struct { id: u32, logit: f32, sum: f32 } = .{ .id = 0, .logit = -std.math.inf(f32), .sum = 0 };
            for (0..2) |g| {
                const x = self.host_picks.slice(u32, (g * MAX_STREAMS + i) * PICK_BYTES, 3);
                const v: f32 = @bitCast(x[0]);
                const sum: f32 = @bitCast(x[2]);
                if (x[1] >= self.leadRows()) return error.NonFiniteLogits;
                if (v > best.logit) {
                    best = .{ .id = x[1] + @as(u32, @intCast(g)) * self.leadRows(), .logit = v, .sum = sum + best.sum * @exp(best.logit - v) };
                } else best.sum += sum * @exp(v - best.logit);
            }
            o.* = .{ .id = best.id, .p = 1 / best.sum };
        }
    }

    /// Forgets all sequences. No stream may be open.
    fn reset(self: *Model) !void {
        for (self.gpus[0..self.n_gpu], self.ranks[0..self.n_gpu]) |*g, *r| try g.clear(r.work.count);
        self.cache.clear();
        self.dirty = false;
    }

    /// Forgets all earlier texts. Fails while a stream is open.
    pub fn forget(self: *Model) !void {
        self.gate.lockUncancelable(self.io);
        defer self.gate.unlock(self.io);
        self.enter();
        defer self.leave();
        for (&self.streams) |*s| if (s.phase != .closed) return error.Busy;
        self.cache.clear();
    }

    fn clearState(self: *Model, slot: usize) !void {
        for (&self.ranks, 0..) |*r, share| {
            const g = self.gpuOf(share);
            try g.clear(r.recurrent.sub(slot * self.version_bytes, self.version_bytes));
            try g.clear(r.work.hidden.sub(slot * STREAMS * 4, STREAMS * 4));
        }
    }

    fn savedBytes(self: *const Model, r: *const Rank) u64 {
        return self.version_bytes + tailBytes(r) + STREAMS * 4;
    }

    /// Copies the last state of a stream to saved state `i`, or back.
    fn copyState(self: *Model, i: usize, s: *const Stream, restore: bool) !void {
        const slot = s.slots[s.row];
        for (&self.ranks, 0..) |*r, share| {
            const g = self.gpuOf(share);
            const there = r.checkpoints.sub(i * self.savedBytes(r), self.savedBytes(r));
            const live = [_]Span{ r.recurrent.sub(slot * self.version_bytes, self.version_bytes), r.tails.sub(s.seq * tailBytes(r), tailBytes(r)), r.work.hidden.sub(@as(u64, slot) * STREAMS * 4, STREAMS * 4) };
            var pairs: [live.len][2]Span = undefined;
            var at: u64 = 0;
            for (live, &pairs) |x, *p| {
                const y = there.sub(at, x.len);
                p.* = if (restore) .{ y, x } else .{ x, y };
                at += x.len;
            }
            try g.copyNow(&pairs);
        }
    }

    fn savedLogits(self: *Model, slot: usize) []f32 {
        return self.saved_logits[slot * self.n_vocab ..][0..self.n_vocab];
    }

    /// Copies the attention caches of the first `len` positions of a sequence.
    fn copyCaches(self: *Model, from: usize, to: usize, len: usize) !void {
        const cap = self.opts.context;
        for (&self.ranks, 0..) |*r, share| {
            const g = self.gpuOf(share);
            var pairs: std.ArrayList([2]Span) = .empty;
            defer pairs.deinit(self.gpa);
            for (0..r.blocks.len + 1) |i| if (r.attention(i)) |a| inline for (.{ "keys", "values", "pool" }) |name| {
                const split = comptime !std.mem.eql(u8, name, "pool");
                if (split or share < self.n_gpu) {
                    const row = @field(CACHE_ROW, name);
                    const all = @field(a, name);
                    try pairs.append(self.gpa, .{ all.sub(from * cap * row, len * row), all.sub(to * cap * row, len * row) });
                }
            };
            try g.copyNow(pairs.items);
        }
    }

    /// Largest relative difference, after each reduction, between evaluating `toks` in one batch and one by one.
    pub fn verify(self: *Model, toks: []const u32, w: *Io.Writer) !void {
        const probes = [_][]const u8{ "rates", "conv", "heads", "query", "out", "logit", "weight", "expert", "shared" };
        const sizes = [probes.len]usize{ HK * 4, HK * 512, EMBD, EMBD, EMBD, moe.EXPERTS + 1, 8, 8 * EMBD, EMBD };
        const strides = [probes.len]usize{ HK * 4, HK * 512, EMBD, EMBD, EMBD, moe.LOGITS, 8, 8 * EMBD, EMBD };
        const total = comptime blk: {
            var n: usize = 0;
            for (sizes) |x| n += x;
            break :blk n;
        };
        const s = try self.open(&.{});
        defer s.close();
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
                try s.restart();
                if (pass == 0) try s.eval(toks, false) else for (toks) |t| try s.eval(&.{t}, false);
                const last = if (pass == 0) toks.len - 1 else 0;
                for (&self.ranks, &seen[pass], 0..) |*r, *to, share| {
                    const g = self.gpuOf(share);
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
                for (probes, sizes, 0..) |name, n, i| {
                    var diff: f64 = 0;
                    var norm: f64 = 0;
                    for (seen[0][g][at..][0..n], seen[1][g][at..][0..n]) |a, b| {
                        diff += @as(f64, a - b) * (a - b);
                        norm += @as(f64, b) * b;
                    }
                    at += n;
                    // Buffers of the other stage may be overwritten: mixers end with odd operations, experts with even ones.
                    const mixer = i <= 3;
                    if ((mixer and op % 2 == 0) or (i > 4 and op % 2 == 1)) continue;
                    try w.print(" {s} {e:.1}", .{ name, @sqrt(diff / @max(norm, 1e-30)) });
                }
                try w.writeAll(if (g == 0) " |" else "\n");
            }
            try w.flush();
        }
    }

    /// The first use of each buffer and command recording is slow. This takes that time in advance, then measures how long
    /// batches take, on which the number of guesses depends.
    pub fn warmUp(self: *Model) !void {
        const s = try self.open(&.{});
        defer s.close();
        var toks: [MAX_BATCH]u32 = undefined;
        for (&toks, 0..) |*t, i| t.* = @intCast(i * 97 % self.n_vocab);
        try s.eval(&toks, true);
        try s.eval(&toks, false);
        // One batch for each choice of kernels.
        for ([_]usize{ TILED, MAX_TRACK + 1 }) |n| {
            if (s.position() + n > self.opts.context) try s.restart();
            try s.eval(toks[0..n], true);
        }
        try s.restart(); // batches take a little longer further on
        var policy = Policy.init(@splat(1), @splat(1));
        const largest = @max(self.opts.draft, self.lookup) + 1;
        const sizes = if (self.places > 1) @max(largest, self.places) else largest;
        var known: usize = 0;
        for (policy.batch[1..], 1..) |*ms, n| {
            if (n > sizes) ms.* = policy.batch[n - 1] else if (n <= FEW or n % 4 == 0 or n == sizes) {
                ms.* = try self.typical(s, toks[0..n], true);
                guess_policy.interpolate(&policy.batch, known, n);
                known = n;
            }
        }
        for (policy.draft[1..], 1..) |*ms, n| ms.* = if (self.opts.draft == 0) 0 else if (n <= self.places) try self.typical(s, toks[0..n], false) else policy.draft[n - 1];
        self.policy = .init(policy.batch, policy.draft);
        try s.restart();
        try self.forgetUses(); // these tokens mean nothing
    }

    /// Usual milliseconds of a tracked batch or a draft step with these tokens.
    fn typical(self: *Model, s: *Stream, toks: []const u32, trunk: bool) !f32 {
        var runs: [8]f32 = undefined;
        for (&runs) |*r| {
            const t0 = Io.Timestamp.now(self.io, .awake);
            try self.trial(s, toks, trunk);
            r.* = millis(t0, Io.Timestamp.now(self.io, .awake));
        }
        const steady = runs[3..]; // the first ones record
        std.mem.sort(f32, steady, {}, std.sort.asc(f32));
        return steady[steady.len / 2];
    }

    /// One tracked batch or draft step. The text does not matter, and no other stream may be open.
    fn trial(self: *Model, s: *Stream, toks: []const u32, trunk: bool) !void {
        if (trunk) {
            if (s.position() + toks.len > self.opts.context) try s.restart();
            s.settle();
            for (s.slots[1..toks.len]) |*x| x.* = self.takeSlot();
            s.n = toks.len;
            try self.step(&.{s.run(toks)}, .each);
            try self.tokens(s.seq).appendSlice(self.gpa, toks);
            for (s.slots[0 .. s.n - 1]) |x| self.slots[x] = false;
            s.row = s.n - 1;
            return;
        }
        var in: [MAX_STREAMS]DraftInput = undefined;
        for (in[0..toks.len], toks, 0..) |*x, t, i| x.* = .{ .id = t, .seq = s.seq, .pos = i, .before = s.slots[s.row], .store = DRAFT_ROW + i };
        var picks: [MAX_STREAMS]Pick = undefined;
        try self.draftStep(in[0..toks.len], picks[0..toks.len]);
    }

    /// Prints how long draft steps and batches of each tracked size take.
    pub fn timeBatches(self: *Model, w: *Io.Writer) !void {
        try w.print("measured by warmUp: draft steps {any:.2} ms, batches {any:.2}\n", .{ self.policy.draft[1..][0..self.places], self.policy.batch[1..][0..self.track] });
        const s = try self.open(&.{});
        defer s.close();
        const reps = 12;
        var toks: [MAX_TRACK]u32 = undefined;
        for ([_]bool{ false, true }) |trunk| {
            if (!trunk and self.opts.draft == 0) continue;
            try w.writeAll(if (trunk) ", batches" else "draft steps");
            for (1..(if (trunk) self.track else self.places) + 1) |n| {
                if (n > FEW and n % 8 != 0) continue;
                var t0 = Io.Timestamp.now(self.io, .awake);
                for (0..reps + 1) |r| {
                    if (r == 1) t0 = Io.Timestamp.now(self.io, .awake); // the first one records
                    for (&toks, 0..) |*t, i| t.* = @intCast((r * 1009 + i * 7919 + n * 131) % 60_000);
                    try self.trial(s, toks[0..n], trunk);
                }
                try w.print(" {d:.2}", .{millis(t0, Io.Timestamp.now(self.io, .awake)) / reps});
            }
        }
        try w.writeAll(" ms\n");
        try w.flush();
    }

    /// Prints where the GPU time of the last evaluated batch shape went (requires `profile`).
    pub fn report(self: *Model, shape_index: usize, w: *Io.Writer) !void {
        const rec = &self.recordings[shape_index];
        if (rec.shape == null) return;
        const ts = try self.gpa.alloc(u64, 8192);
        defer self.gpa.free(ts);
        for (0..self.n_gpu) |g| {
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
                    if (n == names.len) continue;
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

fn millis(from: Io.Timestamp, to: Io.Timestamp) f32 {
    return @as(f32, @floatFromInt(from.durationTo(to).toMicroseconds())) / 1000;
}

/// Where the longest suffix of `seen ++ id`, of at least `least` tokens, last occurs before the end of `text`: its length
/// and the position after it.
fn findSuffix(text: []const u32, seen: []const u32, id: u32, least: usize) struct { len: usize = 0, end: usize = 0 } {
    const MOST = 32;
    var best: usize = least - 1;
    var end: usize = 0;
    var i = text.len; // `text[i - 1]` is compared with `id`; later occurrences win ties
    while (i > 1) {
        i -= 1;
        if (text[i - 1] != id) continue;
        var n: usize = 1;
        while (n < MOST and n < i and n <= seen.len and text[i - 1 - n] == seen[seen.len - n]) n += 1;
        if (n > best) {
            best = n;
            end = i;
            if (n == MOST) break;
        }
    }
    return if (end == 0) .{} else .{ .len = best, .end = end };
}

/// Continues `seen ++ id` the way its longest repeated suffix went on before, there or in `prior`, for at most the length of
/// that suffix. If that reaches the end of `seen`, the text repeats itself with some period and goes on doing so.
/// Returns the number of tokens guessed.
fn lookup(seen: []const u32, prior: []const u32, id: u32, out: []u32) usize {
    if (out.len == 0) return 0;
    // Below 8 tokens, the draft block guesses better, but `prior` is known to be similar.
    const own = findSuffix(seen, seen, id, 8);
    const other = findSuffix(prior, seen, id, 4);
    if (other.len >= own.len) {
        const n = @min(out.len, other.len, prior.len - other.end);
        @memcpy(out[0..n], prior[other.end..][0..n]);
        return n;
    }
    const n = @min(out.len, own.len);
    for (out[0..n], own.end..) |*o, at| o.* = if (at < seen.len) seen[at] else if (at == seen.len) id else out[at - seen.len - 1];
    return n;
}

test "repeated text is continued" {
    const t = std.testing;
    var out: [4]u32 = undefined;
    const run = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try t.expectEqual(4, lookup(&(run ++ .{ 9, 10, 11, 12, 13 } ++ run[0..7].*), &.{}, 8, &out));
    try t.expectEqualSlices(u32, &.{ 9, 10, 11, 12 }, &out);
    // The match reaches the end of the text, which has a period of one or three tokens.
    try t.expectEqual(4, lookup(&@as([10]u32, @splat(1)), &.{}, 1, &out));
    try t.expectEqualSlices(u32, &.{ 1, 1, 1, 1 }, &out);
    try t.expectEqual(4, lookup(&.{ 5, 6, 7, 5, 6, 7, 5, 6, 7, 5 }, &.{}, 6, &out));
    try t.expectEqualSlices(u32, &.{ 7, 5, 6, 7 }, &out);
    // Too short a match, and no match.
    try t.expectEqual(0, lookup(&(.{0} ++ run[1..8].* ++ .{9} ++ run[0..7].*), &.{}, 8, &out));
    try t.expectEqual(0, lookup(&run, &.{}, 9, &out));
    // The longer match wins over the later one.
    try t.expectEqual(1, lookup(&(.{20} ++ run ++ .{ 21, 0 } ++ run ++ .{ 22, 20 } ++ run[0..7].*), &.{}, 8, out[0..1]));
    try t.expectEqual(21, out[0]);
    // Known similar text needs a shorter match, wins ties and is not continued past its end.
    try t.expectEqual(4, lookup(&run, &.{ 0, 6, 7, 8, 9, 30, 31, 32, 33, 34 }, 9, &out));
    try t.expectEqualSlices(u32, &.{ 30, 31, 32, 33 }, &out);
    try t.expectEqual(1, lookup(&run, &.{ 0, 6, 7, 8, 9, 30 }, 9, &out));
    try t.expectEqual(0, lookup(&run, &.{ 0, 7, 8, 9, 30 }, 9, &out));
    try t.expectEqual(0, lookup(&.{9}, &.{ 9, 9, 9, 9, 9 }, 9, &out));
}

// --- weights ---------------------------------------------------------------------------------------------------------

/// `rows` consecutive destination rows. Per share: the first source row and the first column of each half row.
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
        /// The second share uses the first one's matrix.
        same: bool,
    },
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
        const same = l.m.n_gpu == 1 and shared(pieces);
        var dst: [2]Matrix = undefined;
        for (&dst, 0..) |*d, g| d.* = if (same and g == 1) dst[0] else .{
            .ty = ty,
            .data = try l.m.gpuOf(g).alloc(lay.dataWords(rows, cols) * 4),
            .head = try l.m.gpuOf(g).alloc(lay.headWords(rows, cols) * 4),
        };
        try l.fill(dst, 0, same, srcs, cols, cuts, pieces);
        return dst;
    }

    /// Both shares need the same values, so one copy is enough on a single GPU.
    fn shared(pieces: []const Piece) bool {
        return for (pieces) |p| {
            if (p.row[0] != p.row[1] or !std.meta.eql(p.col[0], p.col[1])) break false;
        } else true;
    }

    /// Plans to load rows into memory that a matrix already has, from its row `at` on.
    fn fill(l: *Loader, dst: [2]Matrix, at: usize, same: bool, srcs: []const shards.Located, cols: usize, cuts: usize, pieces: []const Piece) !void {
        const lay = pack.layout(dst[0].ty).?;
        var rows: usize = 0;
        for (pieces) |p| rows += p.rows;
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
            try l.jobs.append(l.m.gpa, .{ .matrix = .{ .srcs = own, .pieces = part.items, .cols = cols, .cuts = cuts, .first = at + first, .rows = n, .dst = dst, .same = same } });
            first += n;
        }
    }

    /// File position of a job's first read; jobs run in this order to keep the disk sequential.
    fn place(job: Job) [2]u64 {
        return switch (job) {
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
            .f32, .f16, .bf16 => try quant.dequantRow(t.info.ggml_type, raw, out),
            else => return error.UnsupportedQuant,
        }
        return out;
    }

    fn put(l: *Loader, g: usize, x: []const f32) !Span {
        const s = try l.m.gpuOf(g).alloc(x.len * 4);
        try l.m.gpuOf(g).upload(s, std.mem.sliceAsBytes(x));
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
            try l.blockWeights(.{ &m.ranks[0].blocks[i], &m.ranks[1].blocks[i] }, sp.recurrent(i));
        }
        if (m.opts.draft > 0) {
            l.block = sp.trunkBlocks();
            const d = [2]*Draft{ &m.ranks[0].draft.?, &m.ranks[1].draft.? };
            try l.blockWeights(.{ &d[0].block, &d[1].block }, false);
            const head = try l.hyperGate("nextn.hc_head", "down", LOW);
            const norms = try std.mem.concat(l.arena, f32, &.{ try l.floats("nextn.enorm.weight", &.{EMBD}), try l.floats("nextn.hnorm.weight", &.{STREAMS}) });
            const join = try l.tensor("nextn.eh_proj.weight", &.{ 2 * EMBD, EMBD });
            const embed = try l.matrix(&.{join}, EMBD, 1, &.{.{ .rows = EMBD, .row = .{ 0, 0 } }});
            const hidden = try l.matrix(&.{join}, EMBD, 1, &.{.{ .rows = EMBD, .row = .{ 0, 0 }, .col = @splat(.{ EMBD, 0 }) }});
            for (d, 0..) |x, g| {
                x.head = head[g];
                x.norms = try l.put(g, norms);
                x.embed = embed[g];
                x.hidden = hidden[g];
            }
        }
        l.block = null;
        const head = try l.hyperGate("output_hc", "down", LOW);
        const half = m.n_vocab / 2;
        const lead = m.leadRows();
        const out = try l.matrix(&.{try l.tensor("output.weight", &.{ EMBD, m.n_vocab })}, EMBD, 1, &.{
            .{ .rows = lead, .row = .{ 0, lead } },
            .{ .rows = half - lead, .row = .{ 2 * lead, half + lead } },
        });
        for (&m.ranks, 0..) |*r, g| {
            r.head = head[g];
            r.output = out[g];
        }
    }

    fn blockWeights(l: *Loader, b: [2]*Block, recurrent: bool) !void {
        const m = l.m;
        if (l.block == m.ngrams.layer) {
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
        if (recurrent) try l.recurrentMixer(b) else try l.attentionMixer(b);

        // Router rows, then the shared expert's gate.
        const router = try l.matrix(&.{ try l.tensor("ffn_gate_inp.weight", &.{ EMBD, moe.EXPERTS }), try l.tensor("ffn_gate_inp_shexp.weight", &.{EMBD}) }, EMBD, 1, &.{
            .{ .rows = moe.EXPERTS, .row = .{ 0, 0 } },
            .{ .src = 1, .rows = 1, .row = .{ 0, 0 } },
        });
        if (m.n_gpu == 2) {
            const t = try l.expertTensors();
            const in = try l.matrix(&t.in, EMBD, 1, try l.hiddenRows(0, moe.EXPERTS));
            const out = try l.matrix(&t.out, HID, 1, &projection(0, moe.EXPERTS));
            for (b, in, out) |x, i, o| x.hot = .{ .in = i, .out = o };
        } // else `experts` follows when all other memory is known
        const pieces = try l.hiddenRows(0, 1);
        const sin = try l.matrix(&.{ try l.tensor("ffn_gate_shexp.weight", &.{ EMBD, 2 * HID }), try l.tensor("ffn_up_shexp.weight", &.{ EMBD, 2 * HID }) }, EMBD, 1, pieces);
        const sout = try l.matrix(&.{try l.tensor("ffn_down_shexp.weight", &.{ 2 * HID, EMBD })}, HID, 1, &.{.{ .rows = EMBD, .row = .{ 0, 0 }, .col = .{ .{ 0, 0 }, .{ HID, 0 } } }});
        for (b, 0..) |x, g| {
            x.router = router[g];
            x.shared_in = sin[g];
            x.shared_out = sout[g];
        }
    }

    const ExpertTensors = struct { in: [2]shards.Located, out: [1]shards.Located };

    /// Those of the present block: gate and up projection, and down projection.
    fn expertTensors(l: *Loader) !ExpertTensors {
        const t = ExpertTensors{
            .in = .{ try l.tensor("ffn_gate_exps.weight", &.{ EMBD, 2 * HID, moe.EXPERTS }), try l.tensor("ffn_up_exps.weight", &.{ EMBD, 2 * HID, moe.EXPERTS }) },
            .out = .{try l.tensor("ffn_down_exps.weight", &.{ 2 * HID, EMBD, moe.EXPERTS })},
        };
        for ([_]shards.Located{ t.in[0], t.in[1], t.out[0] }) |x| if (pack.layout(x.info.ggml_type) == null) return error.UnsupportedQuant;
        if (t.in[0].info.ggml_type != t.in[1].info.ggml_type) return error.MixedTypes;
        return t;
    }

    /// Rows of the gate and the up projection of `n` experts in turn, each share its hidden units.
    fn hiddenRows(l: *Loader, first: usize, n: usize) ![]Piece {
        const pieces = try l.arena.alloc(Piece, 2 * n);
        for (pieces, 0..) |*p, j| {
            const row = (first + j / 2) * 2 * HID;
            p.* = .{ .src = j % 2, .rows = HID, .row = .{ row, row + HID } };
        }
        return pieces;
    }

    /// Rows of the down projection of `n` experts, each share the columns of its hidden units.
    fn projection(first: usize, n: usize) [1]Piece {
        return .{.{ .rows = EMBD * n, .row = @splat(EMBD * first), .col = .{ .{ 0, 0 }, .{ HID, 0 } } }};
    }

    /// Bytes of data and head of the two matrices with `n` experts, for one share.
    fn expertSizes(t: *const ExpertTensors, n: usize) [4]u64 {
        const in = pack.layout(t.in[0].info.ggml_type).?;
        const out = pack.layout(t.out[0].info.ggml_type).?;
        return .{ in.dataWords(n * 2 * HID, EMBD) * 4, in.headWords(n * 2 * HID, EMBD) * 4, out.dataWords(n * EMBD, HID) * 4, out.headWords(n * EMBD, HID) * 4 };
    }

    /// Most bytes that aligning the matrices of a block can take, in both kinds of memory.
    const EXPERT_PADDING = 2 * 2 * 4 * 256;

    /// Bytes of one expert of every block, the draft block last, if they are to be divided between device and host memory.
    fn expertLayers(l: *Loader) ![]u64 {
        const m = l.m;
        if (m.n_gpu == 2) return &.{};
        const n = m.ranks[0].blocks.len + @intFromBool(m.ranks[0].draft != null);
        const sizes = try l.arena.alloc(u64, n);
        for (sizes, 0..) |*x, i| {
            l.block = i;
            const t = try l.expertTensors();
            x.* = 0;
            for (expertSizes(&t, 1)) |s| x.* += 2 * s;
        }
        l.block = null;
        return sizes;
    }

    /// Allocates the experts of block `i` where they belong, in the places of `slotsOf`, and plans to load them.
    fn experts(l: *Loader, i: usize, homes: []const expert_placement.Home) !void {
        const m = l.m;
        l.block = i;
        defer l.block = null;
        const t = try l.expertTensors();
        const b = [2]*Block{ m.ranks[0].block(i).?, m.ranks[1].block(i).? };
        for ([_]expert_placement.Home{ .gpu0, .host }, [_]tp.Gpu.Home{ .device, .host }) |which, home| {
            const n = std.mem.countScalar(expert_placement.Home, homes, which);
            if (home == .device) for (b) |x| {
                x.pinned = @intCast(n);
            };
            if (n == 0) continue;
            var sizes = expertSizes(&t, n);
            var total: u64 = 0;
            for (&sizes) |*s| {
                s.* = std.mem.alignForward(u64, @max(16, s.*), 256);
                total += 2 * s.*;
            }
            const all = try m.gpus[0].reserve(total, home);
            var in: [2]Matrix = undefined;
            var out: [2]Matrix = undefined;
            var at: u64 = 0;
            for (&in, &out) |*x, *y| {
                x.ty = t.in[0].info.ggml_type;
                y.ty = t.out[0].info.ggml_type;
                for ([_]*Span{ &x.data, &x.head, &y.data, &y.head }, sizes) |s, len| {
                    s.* = all.sub(at, len);
                    at += len;
                }
            }
            for (b, in, out) |x, xi, xo| {
                const e = Experts{ .in = xi, .out = xo };
                if (home == .device) x.hot = e else x.cold = e;
            }
            // Experts that are not next to each other in the file are read separately.
            var runs = expert_placement.Runs{ .homes = homes, .home = which };
            while (runs.next()) |r| {
                try l.fill(in, r.at * 2 * HID, false, &t.in, EMBD, 1, try l.hiddenRows(r.first, r.n));
                try l.fill(out, r.at * EMBD, false, &t.out, HID, 1, &projection(r.first, r.n));
            }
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
        comptime std.debug.assert(sa.PROJ == 2 * EMBD + KV_ROWS);
        const query = try l.matrix(&.{q}, EMBD, 1, &.{.{ .rows = 2 * EMBD, .row = .{ 0, 2 * EMBD } }});
        const kv = try l.matrix(&.{ k, v }, EMBD, 1, &.{
            .{ .rows = KV_ROWS / 2, .row = .{ 0, KV_ROWS / 2 } },
            .{ .src = 1, .rows = KV_ROWS / 2, .row = .{ 0, KV_ROWS / 2 } },
        });
        const index = try l.matrix(&.{ try l.tensor("indexer.q_proj.weight", &.{ EMBD, 512 }), try l.tensor("indexer.k_proj.weight", &.{ EMBD, 128 }) }, EMBD, 1, &.{
            .{ .rows = 512, .row = .{ 0, 0 } },
            .{ .src = 1, .rows = 128, .row = .{ 0, 0 } },
        });
        const out = try l.matrix(&.{try l.tensor("attn_output.weight", &.{ 2 * EMBD, EMBD })}, EMBD, 1, &.{.{ .rows = EMBD, .row = .{ 0, 0 }, .col = .{ .{ 0, 0 }, .{ EMBD, 0 } } }});
        const norm = try std.mem.concat(l.arena, f32, &.{ try l.floats("attn_q_norm.weight", &.{256}), try l.floats("attn_k_norm.weight", &.{256}) });
        const index_norm = try std.mem.concat(l.arena, f32, &.{ try l.floats("indexer.q_norm.weight", &.{128}), try l.floats("indexer.k_norm.weight", &.{128}) });
        for (b, 0..) |x, g| x.mixer = .{ .attention = .{
            .query = query[g],
            .kv = kv[g],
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
                // Source rows needed per share; overlapping ranges are read once.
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
                for (0..if (x.same) 1 else 2) |g| {
                    var at: usize = 0;
                    for (x.pieces) |p| {
                        const stride = pack.nativeBytes(ty, @intCast(x.srcs[p.src].info.dims[0]));
                        for (0..p.rows) |r| for (0..x.cuts) |c| {
                            const from = (p.row[g] - lo[g][p.src] + r) * stride + pack.nativeBytes(ty, p.col[g][c]);
                            try pack.packRow(ty, raw[g][p.src][from..][0..nb], part, data[at * dw ..][0..dw], head[at * hw ..][0..hw]);
                            at += 1;
                        };
                    }
                    const gpu = l.m.gpuOf(g);
                    const lock = &l.lock[if (l.m.n_gpu == 1) 0 else g];
                    lock.lockUncancelable(l.m.io);
                    defer lock.unlock(l.m.io);
                    const skip = x.first * x.cuts * 4;
                    try gpu.upload(x.dst[g].data.sub(skip * dw, data.len * 4), std.mem.sliceAsBytes(data));
                    if (hw > 0) try gpu.upload(x.dst[g].head.sub(skip * hw, head.len * 4), std.mem.sliceAsBytes(head));
                }
            },
        }
    }
};

test "two shares, and experts on the device and in host memory, divide the weights without gaps or overlaps" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var l = Loader{ .m = undefined, .files = undefined, .arena = arena.allocator() };
    const whole = try l.hiddenRows(0, moe.EXPERTS);
    // Both shares together hold every row of the gate and of the up projection once.
    const seen = try arena.allocator().alloc([2]u8, 2 * HID * moe.EXPERTS);
    @memset(seen, @splat(0));
    for (whole) |p| for (p.row) |first| for (seen[first..][0..p.rows]) |*x| {
        x[p.src] += 1;
    };
    for (seen) |x| try t.expectEqual([2]u8{ 1, 1 }, x);
    // The down projection has the same rows for both, and the columns of their hidden units.
    const down = Loader.projection(0, moe.EXPERTS)[0];
    try t.expectEqual(EMBD * moe.EXPERTS, down.rows);
    try t.expectEqual([2]usize{ 0, 0 }, down.row);
    try t.expectEqual([2][2]usize{ .{ 0, 0 }, .{ HID, 0 } }, down.col);
    // Neither can be stored once. The router can.
    try t.expect(!Loader.shared(whole) and !Loader.shared(&.{down}));
    try t.expect(Loader.shared(&.{.{ .rows = moe.EXPERTS, .row = .{ 0, 0 } }}));

    var info = [3]gguf.TensorInfo{ .{}, .{}, .{} };
    for (&info, [_]Type{ .iq3_s, .iq3_s, .q2_k }) |*x, ty| x.ggml_type = ty;
    const at = struct {
        fn f(x: *const gguf.TensorInfo) shards.Located {
            return .{ .shard = 0, .info = x, .offset = 0, .bytes = 0 };
        }
    }.f;
    const tensors = Loader.ExpertTensors{ .in = .{ at(&info[0]), at(&info[1]) }, .out = .{at(&info[2])} };
    const all = Loader.expertSizes(&tensors, moe.EXPERTS);
    for ([_]usize{ 0, 1, 100, moe.EXPERTS }) |pinned| {
        const parts = try std.mem.concat(arena.allocator(), Piece, &.{ try l.hiddenRows(0, pinned), try l.hiddenRows(pinned, moe.EXPERTS - pinned) });
        try t.expectEqualDeep(whole, parts);
        const hot = Loader.projection(0, pinned)[0];
        const cold = Loader.projection(pinned, moe.EXPERTS - pinned)[0];
        try t.expectEqual(cold.row[0], hot.row[0] + hot.rows);
        try t.expectEqual(down.rows, hot.rows + cold.rows);
        for (all, Loader.expertSizes(&tensors, pinned), Loader.expertSizes(&tensors, moe.EXPERTS - pinned)) |a, x, y| try t.expectEqual(a, x + y);
    }
}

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
