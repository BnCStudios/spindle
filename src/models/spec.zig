const std = @import("std");
const gguf = @import("../format/gguf.zig");
const bpe = @import("../text/bpe.zig");

// Wire names used only for GGUF metadata matching.
const dense_swa_key = "muse-glimmer";
const deltanet_gqa_key = "qwen35";
const deltanet_moe_key = "qwen4exp";

// A default applies only when metadata is absent. A present signed negative
// or out-of-range count must never silently select a supported kernel shape.
fn count(h: *const gguf.Header, key: []const u8, fallback: ?u64) !u32 {
    const value = h.getU64(key) orelse blk: {
        if (h.findKv(key) != null) return error.UnsupportedShape;
        break :blk fallback orelse return error.MissingMetadata;
    };
    return std.math.cast(u32, value) orelse error.UnsupportedShape;
}

fn validHeads(heads: u32, kv: u32) bool {
    return heads != 0 and kv != 0 and heads % kv == 0;
}

pub const Arch = enum {
    dense_swa,
    deltanet_gqa,
    deltanet_moe,
    unknown,

    pub fn name(self: Arch) []const u8 {
        return @tagName(self);
    }

    /// Its name in GGUF metadata, which is also the prefix of its keys.
    pub fn wireName(self: Arch) ?[]const u8 {
        return switch (self) {
            .dense_swa => dense_swa_key,
            .deltanet_gqa => deltanet_gqa_key,
            .deltanet_moe => deltanet_moe_key,
            .unknown => null,
        };
    }
};

pub const DenseSwaSpec = struct {
    block_count: u32,
    context_length: u32,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim_k: u32,
    head_dim_v: u32,
    rope_freq_base: f64,
    rms_eps: f64,
    logit_scale: f64,
    final_logit_softcapping: f64,
    sliding_window: u32,
    swa_layers: u32,
    global_layers: u32,
    /// Rotated dimensions of each head, and the frequency base in the layers with a sliding window. Others use no positions.
    rope_dim: u32 = 128,
    rope_freq_base_swa: f64 = 500000.0,

    /// Tokenizer rules that go with this architecture.
    pub const tokenizer: bpe.Config = .{ .split = .cased_words };

    /// Whether each block attends to the sliding window only.
    pub fn windowed(h: *const gguf.Header) ?[]const bool {
        return h.getBoolArray(dense_swa_key ++ ".attention.sliding_window_pattern");
    }

    pub fn fromHeader(h: *const gguf.Header) ?DenseSwaSpec {
        const arch = h.getString("general.architecture") orelse return null;
        if (!std.mem.eql(u8, arch, dense_swa_key)) return null;
        const blocks: u32 = count(h, dense_swa_key ++ ".block_count", null) catch return null;
        var swa: u32 = 0;
        var global: u32 = 0;
        if (h.getBoolArray(dense_swa_key ++ ".attention.sliding_window_pattern")) |pat| {
            for (pat) |is_swa| {
                if (is_swa) swa += 1 else global += 1;
            }
        } else {
            global = blocks;
        }
        const head_dim = count(h, dense_swa_key ++ ".attention.key_length", 128) catch return null;
        const freq_base = h.getF64(dense_swa_key ++ ".rope.freq_base") orelse 500000.0;
        const result: DenseSwaSpec = .{
            .block_count = blocks,
            .context_length = count(h, dense_swa_key ++ ".context_length", 65536) catch return null,
            .n_embd = count(h, dense_swa_key ++ ".embedding_length", null) catch return null,
            .n_ff = count(h, dense_swa_key ++ ".feed_forward_length", null) catch return null,
            .n_head = count(h, dense_swa_key ++ ".attention.head_count", null) catch return null,
            .n_head_kv = count(h, dense_swa_key ++ ".attention.head_count_kv", null) catch return null,
            .head_dim_k = head_dim,
            .head_dim_v = count(h, dense_swa_key ++ ".attention.value_length", 128) catch return null,
            .rope_freq_base = freq_base,
            .rms_eps = h.getF64(dense_swa_key ++ ".attention.layer_norm_rms_epsilon") orelse 1e-5,
            .logit_scale = h.getF64(dense_swa_key ++ ".logit_scale") orelse 1.0,
            .final_logit_softcapping = h.getF64(dense_swa_key ++ ".final_logit_softcapping") orelse 0.0,
            .sliding_window = count(h, dense_swa_key ++ ".attention.sliding_window", 2048) catch return null,
            .swa_layers = swa,
            .global_layers = global,
            .rope_dim = count(h, dense_swa_key ++ ".rope.dimension_count", head_dim) catch return null,
            .rope_freq_base_swa = h.getF64(dense_swa_key ++ ".rope.freq_base_swa") orelse freq_base,
        };
        if (!validHeads(result.n_head, result.n_head_kv)) return null;
        return result;
    }

    pub const KvBudget = struct {
        global_bytes: u64,
        swa_bytes: u64,
        total_bytes: u64,
    };

    pub fn kvBudget(self: DenseSwaSpec, seq_len: u64, bytes_per_elem: u64) KvBudget {
        const kv_per_tok_layer = 2 * @as(u64, self.n_head_kv) * @as(u64, self.head_dim_k) * bytes_per_elem;
        const global_bytes = @as(u64, self.global_layers) * kv_per_tok_layer * seq_len;
        const swa_bytes = @as(u64, self.swa_layers) * kv_per_tok_layer * @as(u64, self.sliding_window);
        return .{
            .global_bytes = global_bytes,
            .swa_bytes = swa_bytes,
            .total_bytes = global_bytes + swa_bytes,
        };
    }
};

pub const DeltaNetMoeSpec = struct {
    block_count: u32,
    context_length: u32,
    n_embd: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim_k: u32,
    head_dim_v: u32,
    rope_dim: u32,
    rope_freq_base: f64,
    expert_count: u32,
    expert_used_count: u32,
    expert_ff: u32,
    shared_ff: u32,
    full_attention_interval: u32,
    hc_count: u32,
    hc_low_rank: u32,
    indexer_top_k: u32,
    /// Trailing prediction blocks that ordinary decoding does not use.
    extra_blocks: u32,
    rms_eps: f32,
    split_no: u32,
    split_count: u32,

    /// Tokenizer rules that go with this architecture.
    pub const tokenizer: bpe.Config = .{ .split = .unicode_words, .whole_chunks = true };

    /// Blocks evaluated per token.
    pub fn trunkBlocks(self: DeltaNetMoeSpec) u32 {
        return self.block_count - self.extra_blocks;
    }

    pub fn fromHeader(h: *const gguf.Header) ?DeltaNetMoeSpec {
        const arch = h.getString("general.architecture") orelse return null;
        if (!std.mem.eql(u8, arch, deltanet_moe_key)) return null;
        const result: DeltaNetMoeSpec = .{
            .block_count = count(h, deltanet_moe_key ++ ".block_count", null) catch return null,
            .context_length = count(h, deltanet_moe_key ++ ".context_length", 65536) catch return null,
            .n_embd = count(h, deltanet_moe_key ++ ".embedding_length", null) catch return null,
            .n_head = count(h, deltanet_moe_key ++ ".attention.head_count", null) catch return null,
            .n_head_kv = count(h, deltanet_moe_key ++ ".attention.head_count_kv", null) catch return null,
            .head_dim_k = count(h, deltanet_moe_key ++ ".attention.key_length", 256) catch return null,
            .head_dim_v = count(h, deltanet_moe_key ++ ".attention.value_length", 256) catch return null,
            .rope_dim = count(h, deltanet_moe_key ++ ".rope.dimension_count", 64) catch return null,
            .rope_freq_base = h.getF64(deltanet_moe_key ++ ".rope.freq_base") orelse 10_000_000.0,
            .expert_count = count(h, deltanet_moe_key ++ ".expert_count", 0) catch return null,
            .expert_used_count = count(h, deltanet_moe_key ++ ".expert_used_count", 0) catch return null,
            .expert_ff = count(h, deltanet_moe_key ++ ".expert_feed_forward_length", 0) catch return null,
            .shared_ff = count(h, deltanet_moe_key ++ ".expert_shared_feed_forward_length", 0) catch return null,
            .full_attention_interval = count(h, deltanet_moe_key ++ ".full_attention_interval", 4) catch return null,
            .hc_count = count(h, deltanet_moe_key ++ ".hyper_connection.count", 0) catch return null,
            .hc_low_rank = count(h, deltanet_moe_key ++ ".hyper_connection.low_rank", 0) catch return null,
            .indexer_top_k = count(h, deltanet_moe_key ++ ".attention.indexer.top_k", 0) catch return null,
            .extra_blocks = count(h, deltanet_moe_key ++ ".nextn_predict_layers", 0) catch return null,
            .rms_eps = @floatCast(h.getF64(deltanet_moe_key ++ ".attention.layer_norm_rms_epsilon") orelse 1e-6),
            .split_no = count(h, "split.no", 0) catch return null,
            .split_count = count(h, "split.count", 1) catch return null,
        };
        if (result.full_attention_interval == 0 or !validHeads(result.n_head, result.n_head_kv) or
            result.head_dim_k != 256 or result.head_dim_v != 256 or result.extra_blocks >= result.block_count or
            result.rope_dim > 64 or result.rope_dim % 2 != 0) return null;
        return result;
    }
};

/// Hashed n-gram embeddings: every token looks up one table row per (n-gram length, head).
pub const NgramSpec = struct {
    pub const ORDERS = 3;
    pub const MAX_HEADS = 32;

    layer: u32,
    heads_per_order: u32,
    dim: u32,
    /// Resets the n-gram context.
    boundary_token: u32,
    multipliers: [ORDERS]u64,
    /// Hash modulus and first table row per head.
    sizes: [MAX_HEADS]u64,
    offsets: [MAX_HEADS]u64,

    /// `bytes` is the buffer `h` was parsed from.
    pub fn fromHeader(h: *const gguf.Header, bytes: []const u8) !NgramSpec {
        const key = deltanet_moe_key ++ ".ple.";
        var s: NgramSpec = .{
            .layer = undefined,
            .heads_per_order = try count(h, key ++ "heads_per_ngram", null),
            .dim = try count(h, deltanet_moe_key ++ ".embedding_length_per_layer_input", null),
            .boundary_token = try count(h, key ++ "eos_token_id", null),
            .multipliers = undefined,
            .sizes = @splat(0),
            .offsets = @splat(0),
        };
        if (try count(h, key ++ "ngram_size", null) != ORDERS or try count(h, key ++ "conv_kernel", null) != 4) return error.UnsupportedShape;
        var layers: [1]u64 = undefined;
        if ((try h.readIntArray(bytes, key ++ "layers", &layers) orelse return error.MissingMetadata).len != 1) return error.UnsupportedShape;
        s.layer = std.math.cast(u32, layers[0]) orelse return error.UnsupportedShape;
        const n = std.math.mul(u32, s.heads_per_order, ORDERS - 1) catch return error.UnsupportedShape;
        if (n == 0 or n > MAX_HEADS) return error.UnsupportedShape;
        const m = try h.readIntArray(bytes, key ++ "layer_multipliers", &s.multipliers) orelse return error.MissingMetadata;
        const v = try h.readIntArray(bytes, key ++ "head_vocab_sizes", &s.sizes) orelse return error.MissingMetadata;
        const o = try h.readIntArray(bytes, key ++ "head_offsets", &s.offsets) orelse return error.MissingMetadata;
        if (m.len != ORDERS or v.len != n or o.len != n) return error.UnsupportedShape;
        for (v) |x| if (x == 0) return error.UnsupportedShape;
        return s;
    }

    pub fn heads(s: *const NgramSpec) usize {
        return s.heads_per_order * (ORDERS - 1);
    }

    /// Table rows of the token `ctx[0]`, preceded by `ctx[1]`, `ctx[2]` (null before the start of the text).
    pub fn rows(s: *const NgramSpec, ctx: [ORDERS]?u32, out: []u64) void {
        var seen: [ORDERS]u64 = undefined;
        var cut = false;
        for (ctx, &seen, 0..) |c, *o, i| {
            if (i > 0 and (c == null or c.? == s.boundary_token)) cut = true;
            o.* = if (cut) s.boundary_token else c.?;
        }
        var mixed = seen[0] *% s.multipliers[0];
        for (1..ORDERS) |n| {
            mixed ^= seen[n] *% s.multipliers[n];
            for (0..s.heads_per_order) |g| {
                const h = (n - 1) * s.heads_per_order + g;
                out[h] = mixed % s.sizes[h] + s.offsets[h];
            }
        }
    }
};

/// Tokenizer rules of the architecture named in the header.
pub fn tokenizerConfig(h: *const gguf.Header) bpe.Config {
    return switch (detectArch(h)) {
        .deltanet_moe => DeltaNetMoeSpec.tokenizer,
        .dense_swa => DenseSwaSpec.tokenizer,
        else => .{},
    };
}

pub const DeltaNetGqaSpec = struct {
    n_layer: usize,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    rotary_dim: u32,
    rope_freq_base: f32,
    rms_eps: f32,
    full_interval: usize,
    ssm_heads: u32,
    ssm_hd: u32,
    ssm_inner: u32,

    pub fn fromHeader(header: *const gguf.Header) !DeltaNetGqaSpec {
        const ssm_heads: u32 = try count(header, deltanet_gqa_key ++ ".ssm.group_count", 16);
        const ssm_hd: u32 = try count(header, deltanet_gqa_key ++ ".ssm.state_size", 128);
        const result: DeltaNetGqaSpec = .{
            .n_layer = try count(header, deltanet_gqa_key ++ ".block_count", null),
            .n_embd = try count(header, deltanet_gqa_key ++ ".embedding_length", null),
            .n_ff = try count(header, deltanet_gqa_key ++ ".feed_forward_length", null),
            .n_head = try count(header, deltanet_gqa_key ++ ".attention.head_count", null),
            .n_kv_head = try count(header, deltanet_gqa_key ++ ".attention.head_count_kv", null),
            .head_dim = try count(header, deltanet_gqa_key ++ ".attention.key_length", 256),
            .rotary_dim = try count(header, deltanet_gqa_key ++ ".rope.dimension_count", 64),
            .rope_freq_base = @floatCast(header.getF64(deltanet_gqa_key ++ ".rope.freq_base") orelse 10_000_000.0),
            .rms_eps = @floatCast(header.getF64(deltanet_gqa_key ++ ".attention.layer_norm_rms_epsilon") orelse 1.0e-6),
            .full_interval = try count(header, deltanet_gqa_key ++ ".full_attention_interval", 4),
            .ssm_heads = ssm_heads,
            .ssm_hd = ssm_hd,
            .ssm_inner = try count(header, deltanet_gqa_key ++ ".ssm.inner_size", (@as(u64, ssm_heads) * ssm_hd)),
        };
        if (try count(header, deltanet_gqa_key ++ ".attention.value_length", 256) != 256) return error.UnsupportedShape;
        try result.validate();
        return result;
    }

    pub fn validate(self: DeltaNetGqaSpec) !void {
        if (self.n_layer == 0 or self.n_layer > gguf.MAX_TENSORS or self.full_interval == 0 or
            self.n_head > 65535 or !validHeads(self.n_head, self.n_kv_head) or
            self.head_dim != 256 or self.rotary_dim > 64 or self.rotary_dim % 2 != 0 or
            self.ssm_hd != 128 or self.ssm_heads == 0 or self.ssm_heads > 65535 or
            self.ssm_inner != @as(u64, self.ssm_heads) * self.ssm_hd or
            self.n_embd > 65535 * 64 or self.n_ff > 65535 * 64) return error.UnsupportedShape;
        const quant = @import("../kernels/kquant.zig");
        try quant.validateK(self.n_embd);
        try quant.validateK(self.n_ff);
        try quant.validateK(self.ssm_inner);
    }
};

pub const Tp2ShardPlan = struct {
    gpu0_weight_bytes: u64,
    gpu1_weight_bytes: u64,
    replicated_bytes: u64,
};

pub fn planTp2Sharding(h: *const gguf.Header) gguf.ParseError!Tp2ShardPlan {
    var gpu0: u64 = 0;
    var gpu1: u64 = 0;
    var rep: u64 = 0;
    for (h.tensors[0..h.tensor_len]) |*t| {
        const bs = (try t.byteSize()) orelse continue;
        const n = t.name();
        const is_norm_or_router = std.mem.indexOf(u8, n, "_norm") != null or
            std.mem.indexOf(u8, n, "gate_inp") != null or
            std.mem.indexOf(u8, n, "token_embd") != null;
        if (is_norm_or_router) {
            rep += bs;
            gpu0 += bs;
            gpu1 += bs;
        } else {
            const half = bs / 2;
            gpu0 += half;
            gpu1 += bs - half;
        }
    }
    return .{
        .gpu0_weight_bytes = gpu0,
        .gpu1_weight_bytes = gpu1,
        .replicated_bytes = rep,
    };
}

pub fn detectArch(h: *const gguf.Header) Arch {
    const a = h.getString("general.architecture") orelse return .unknown;
    if (std.mem.eql(u8, a, dense_swa_key)) return .dense_swa;
    if (std.mem.eql(u8, a, deltanet_gqa_key)) return .deltanet_gqa;
    if (std.mem.eql(u8, a, deltanet_moe_key)) return .deltanet_moe;
    return .unknown;
}

test "Dense SWA 64K FP16 KV budget equals 910 MiB" {
    const spec = DenseSwaSpec{
        .block_count = 52,
        .context_length = 1_048_576,
        .n_embd = 6656,
        .n_ff = 19968,
        .n_head = 32,
        .n_head_kv = 2,
        .head_dim_k = 128,
        .head_dim_v = 128,
        .rope_freq_base = 500_000.0,
        .rms_eps = 1e-5,
        .logit_scale = 0.1961161345243454,
        .final_logit_softcapping = 20.0,
        .sliding_window = 2048,
        .swa_layers = 39,
        .global_layers = 13,
    };
    const kv = spec.kvBudget(65536, 2);
    try std.testing.expectEqual(@as(u64, 832 * 1024 * 1024), kv.global_bytes);
    try std.testing.expectEqual(@as(u64, 78 * 1024 * 1024), kv.swa_bytes);
    try std.testing.expectEqual(@as(u64, 910 * 1024 * 1024), kv.total_bytes);
}

test "n-gram rows reset at the boundary token" {
    var s = NgramSpec{ .layer = 1, .heads_per_order = 1, .dim = 128, .boundary_token = 9, .multipliers = .{ 3, 5, 7 }, .sizes = @splat(0), .offsets = @splat(0) };
    s.sizes[0..2].* = .{ 100, 101 };
    s.offsets[1] = 1000;
    var a: [2]u64 = undefined;
    s.rows(.{ 4, 6, 8 }, &a);
    try std.testing.expectEqual([2]u64{ (12 ^ 30) % 100, (12 ^ 30 ^ 56) % 101 + 1000 }, a);
    s.rows(.{ 9, 9, 8 }, &a);
    try std.testing.expectEqual([2]u64{ (27 ^ 45) % 100, (27 ^ 45 ^ 63) % 101 + 1000 }, a);
    var b: [2]u64 = undefined;
    s.rows(.{ 9, null, null }, &b);
    try std.testing.expectEqual(a, b);
}

test "detect hybrid DeltaNet and GQA from GGUF architecture metadata" {
    var buf: [128]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 0, .little);
    try w.writeInt(u64, 1, .little);
    const key = "general.architecture";
    try w.writeInt(u64, key.len, .little);
    try w.writeAll(key);
    try w.writeInt(u32, @backingInt(gguf.ValueType.string), .little);
    const value = deltanet_gqa_key;
    try w.writeInt(u64, value.len, .little);
    try w.writeAll(value);

    const header = try std.testing.allocator.create(gguf.Header);
    defer std.testing.allocator.destroy(header);
    try gguf.parseInto(w.buffered(), header);
    try std.testing.expectEqual(Arch.deltanet_gqa, detectArch(header));
}

test "hybrid dispatch rejects incompatible metadata before layer allocation" {
    const valid = DeltaNetGqaSpec{
        .n_layer = 24,
        .n_embd = 2048,
        .n_ff = 6144,
        .n_head = 8,
        .n_kv_head = 2,
        .head_dim = 256,
        .rotary_dim = 64,
        .rope_freq_base = 10000000,
        .rms_eps = 1e-6,
        .full_interval = 4,
        .ssm_heads = 16,
        .ssm_hd = 128,
        .ssm_inner = 2048,
    };
    try valid.validate();
    inline for (.{ "head_dim", "ssm_hd", "rotary_dim", "rotary_dim", "n_head", "n_kv_head", "full_interval", "ssm_inner" }, .{ 128, 64, 66, 63, 7, 0, 0, 1024 }) |field, value| {
        var invalid = valid;
        @field(invalid, field) = value;
        try std.testing.expectError(error.UnsupportedShape, invalid.validate());
    }
    var odd = valid;
    odd.n_ff += 1;
    try std.testing.expectError(error.InvalidK, odd.validate());
}

test "metadata defaults never mask negative or overflowing dimension values" {
    const t = std.testing;
    const header = try t.allocator.create(gguf.Header);
    defer t.allocator.destroy(header);
    header.kv_len = 0;
    try t.expectEqual(4, try count(header, "interval", 4));
    try t.expectError(error.MissingMetadata, count(header, "interval", null));
    header.kv_len = 1;
    const field = &header.kvs[0];
    field.* = .{ .key_len = 8, .tag = .int, .i64_val = -1 };
    @memcpy(field.key_buf[0..8], "interval");
    try t.expectError(error.UnsupportedShape, count(header, "interval", 4));
    field.tag = .uint;
    field.u64_val = 1 << 32;
    try t.expectError(error.UnsupportedShape, count(header, "interval", 4));
}
