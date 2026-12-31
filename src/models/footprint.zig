//! Memory that a model needs, computed from its GGUF headers alone.
//!
//! The engines' allocations are listed in the order in which they make them and replayed against a copy of the pool in
//! `tp.Gpu.alloc`, so the totals equal the `vram_used` of a loaded model. The dense engine is checked against that in
//! `gpu-test`.
const std = @import("std");
const gguf = @import("../format/gguf.zig");
const pack = @import("../format/quant_pack.zig");
const spec = @import("spec.zig");
const expert_placement = @import("expert_placement.zig");
const dense = @import("dense_swa.zig");
const gqa = @import("deltanet_gqa.zig");
const moe = @import("deltanet_moe.zig");
const routing = @import("../kernels/moe.zig");
const hyper = @import("../kernels/hyper_conn.zig");
const sa = @import("../kernels/sparse_attn.zig");
const wa = @import("../kernels/window_attn.zig");
const ng = @import("../kernels/ngram_gate.zig");
const batch_rows = @import("../kernels/batch_rows.zig");
const tp = @import("../vk/tp.zig");
const Allocator = std.mem.Allocator;
const Type = gguf.GgmlType;

pub const Kind = enum { weights, cache, state, scratch };
/// Bytes of each kind that were asked for, before the pool rounds them up.
pub const Parts = std.enums.EnumArray(Kind, u64);

const Request = struct { gpu: u1, kind: Kind, bytes: u64 };

/// What `tp.Gpu.alloc` takes from a device.
const Pool = struct {
    total: u64 = 0,
    /// Unused bytes at the end of blocks, in the order of the blocks.
    open: std.ArrayList(u64) = .empty,

    fn alloc(p: *Pool, arena: Allocator, bytes: u64) !void {
        const need = std.mem.alignForward(u64, @max(bytes, 16), 256);
        for (p.open.items, 0..) |*left, i| if (left.* >= need) {
            left.* -= need;
            if (left.* == 0) _ = p.open.orderedRemove(i);
            return;
        };
        const size = @max(tp.BLOCK_BYTES, need);
        p.total += size;
        if (size > need) try p.open.append(arena, size - need);
    }
};

/// How a model is to be loaded.
pub const Setup = struct {
    n_gpu: u2 = 1,
    context: u32,
    // Only for mixtures of experts.
    sequences: u32 = 4,
    checkpoints: u32 = 12,
    lookup: u32 = 7,
};

pub const Usage = struct {
    /// Device memory of each GPU, without experts that are placed separately (see `Model.layers`).
    device: [2]u64 = .{ 0, 0 },
    /// Sum over the GPUs.
    parts: Parts = .initFill(0),
};

pub const Error = error{ UnsupportedArchitecture, UnsupportedShape, UnsupportedQuant, MixedTypes, MissingTensor, MissingMetadata, OutOfMemory } || gguf.ParseError;

/// Headers of all shards, and the bytes that the first one was parsed from.
pub const Files = struct {
    headers: []const gguf.Header,
    meta: []const u8,

    fn find(f: Files, name: []const u8) ?*const gguf.TensorInfo {
        return for (f.headers) |*h| {
            if (h.findTensor(name)) |t| break t;
        } else null;
    }
};

pub const Model = struct {
    arch: spec.Arch,
    /// Longest text that the engine accepts.
    max_context: u32,
    /// A longer context changes nothing for engines that have a fixed one.
    fixed_context: bool = false,
    blocks: u32,
    /// Tensor data of all files.
    file_bytes: u64,
    /// Tensor data of routed experts.
    file_expert_bytes: u64 = 0,
    /// Files that stay mapped in host memory.
    mapped_bytes: u64 = 0,
    /// Weights in device memory other than routed experts.
    resident_bytes: u64,
    /// Routed experts as they are stored in memory, wherever that is.
    expert_bytes: u64 = 0,
    /// Part of the experts that a token uses.
    expert_share: f64 = 0,
    /// Experts per block. Those of a single GPU are divided by `expert_placement`.
    experts: u32 = 0,
    layers: []expert_placement.Layer = &.{},
    /// The engine can divide the model between two GPUs.
    two_gpus: bool = false,
    /// Results that two GPUs exchange per token.
    exchanges: u32 = 0,
    weights: [2][]const Request = .{ &.{}, &.{} },
    shape: union(enum) { dense: Dense, gqa: struct { cache: u64, scratch: u64 }, moe: Moe },

    const Dense = struct { spec: spec.DenseSwaSpec, windowed: []const bool, n_vocab: u32 };
    const Moe = struct { n_vocab: u64, blocks: u32, attention: u32, version_bytes: u64, draft: bool };

    /// Describes the model in `files`, or tells in `fault` which tensor or property the engine cannot use.
    pub fn read(arena: Allocator, files: Files, fault: *[]const u8) Error!Model {
        const h = &files.headers[0];
        fault.* = "";
        var file_bytes: u64 = 0;
        var experts: u64 = 0;
        for (files.headers) |*x| for (x.tensors[0..x.tensor_len]) |*t| {
            const n = (try t.byteSize()) orelse {
                fault.* = try std.fmt.allocPrint(arena, "{s} has an unknown weight format", .{t.name()});
                return error.UnsupportedQuant;
            };
            file_bytes += n;
            if (std.mem.indexOf(u8, t.name(), "_exps.") != null) experts += n;
        };
        var m = switch (spec.detectArch(h)) {
            .dense_swa => try readDense(arena, files, fault),
            .deltanet_gqa => try readGqa(arena, files, fault),
            .deltanet_moe => try readMoe(arena, files, fault),
            .unknown => return error.UnsupportedArchitecture,
        };
        m.file_bytes = file_bytes;
        m.file_expert_bytes = experts;
        return m;
    }

    /// Smallest valid context that holds `n` tokens, or the longest one.
    pub fn roundContext(m: *const Model, n: u32) u32 {
        if (m.fixed_context) return m.max_context;
        if (m.arch != .deltanet_moe) return std.math.clamp(n, 1, m.max_context);
        const most = m.max_context / sa.BLOCK * sa.BLOCK;
        return @min(most, std.mem.alignForward(u32, std.math.clamp(n, moe.MAX_BATCH, most), sa.BLOCK));
    }

    pub fn usage(m: *const Model, arena: Allocator, s: Setup) !Usage {
        var u = Usage{};
        if (m.shape == .gqa) {
            const x = m.shape.gqa;
            u.device[0] = m.resident_bytes + x.cache + x.scratch;
            u.parts.set(.weights, m.resident_bytes);
            u.parts.set(.cache, x.cache);
            u.parts.set(.scratch, x.scratch);
            return u;
        }
        var b = Builder{ .arena = arena, .files = undefined, .n_gpu = s.n_gpu, .fault = undefined };
        switch (m.shape) {
            .dense => |*x| {
                for (0..s.n_gpu) |g| try denseBuffers(&b, x, @intCast(g), s.context);
                try b.list.appendSlice(arena, m.weights[s.n_gpu - 1]);
            },
            .moe => |*x| {
                try b.list.appendSlice(arena, m.weights[s.n_gpu - 1]);
                try moeBuffers(&b, x, s);
            },
            .gqa => unreachable,
        }
        var pools: [2]Pool = .{ .{}, .{} };
        for (b.list.items) |r| {
            try pools[r.gpu].alloc(arena, r.bytes);
            u.parts.getPtr(r.kind).* += r.bytes;
        }
        for (&u.device, pools) |*d, p| d.* = p.total;
        return u;
    }
};

const Builder = struct {
    arena: Allocator,
    files: Files,
    n_gpu: u2,
    fault: *[]const u8,
    list: std.ArrayList(Request) = .empty,
    block: ?usize = null,

    /// Memory of share `g`.
    fn add(b: *Builder, g: usize, kind: Kind, bytes: u64) !void {
        try b.list.append(b.arena, .{ .gpu = if (b.n_gpu == 1) 0 else @intCast(g), .kind = kind, .bytes = bytes });
    }

    fn tensor(b: *Builder, name: []const u8, dims: []const u64) Error!Type {
        const full = if (b.block) |i| try std.fmt.allocPrint(b.arena, "blk.{d}.{s}", .{ i, name }) else name;
        const t = b.files.find(full) orelse {
            b.fault.* = try std.fmt.allocPrint(b.arena, "{s} is missing", .{full});
            return error.MissingTensor;
        };
        for (t.dims, 0..) |d, i| if (d != (if (i < dims.len) dims[i] else 1)) {
            b.fault.* = try std.fmt.allocPrint(b.arena, "{s} has an unexpected shape", .{full});
            return error.UnsupportedShape;
        };
        return t.ggml_type;
    }

    fn layoutOf(b: *Builder, name: []const u8, ty: Type) Error!pack.Layout {
        return pack.layout(ty) orelse b.badType(name, ty);
    }

    fn badType(b: *Builder, name: []const u8, ty: Type) Error {
        b.fault.* = try std.fmt.allocPrint(b.arena, "{s} has unsupported weight format {s}", .{ name, ty.name() });
        return error.UnsupportedQuant;
    }

    /// A small tensor that is decoded while loading.
    fn floats(b: *Builder, name: []const u8, dims: []const u64) Error!void {
        const ty = try b.tensor(name, dims);
        switch (ty) {
            .f32, .f16, .bf16 => {},
            else => return b.badType(name, ty),
        }
    }

    /// A matrix of each share. With `same`, one GPU needs it only once.
    fn matrix(b: *Builder, name: []const u8, dims: []const u64, rows: usize, cols: usize, same: bool) Error!Type {
        const ty = try b.tensor(name, dims);
        const lay = try b.layoutOf(name, ty);
        for (0..if (same and b.n_gpu == 1) 1 else 2) |g| {
            try b.add(g, .weights, lay.dataWords(rows, cols) * 4);
            try b.add(g, .weights, lay.headWords(rows, cols) * 4);
        }
        return ty;
    }

    /// Another tensor of the same matrix.
    fn joined(b: *Builder, name: []const u8, dims: []const u64, ty: Type) Error!void {
        if (try b.tensor(name, dims) == ty) return;
        b.fault.* = try std.fmt.allocPrint(b.arena, "{s} has another weight format than the tensor it is joined with", .{name});
        return error.MixedTypes;
    }

    fn put(b: *Builder, kind: Kind, floats_: []const u64) !void {
        for (0..2) |g| for (floats_) |n| try b.add(g, kind, n * 4);
    }
};

fn vocabOf(files: Files, width: u64) ?u32 {
    const t = files.find("token_embd.weight") orelse return null;
    if (t.dims[0] != width) return null;
    return std.math.cast(u32, t.dims[1]);
}

fn badShape(fault: *[]const u8) error{UnsupportedShape} {
    fault.* = "its dimensions are not those of the kernels";
    return error.UnsupportedShape;
}

// --- dense ---------------------------------------------------------------------------------------------------------------

fn readDense(arena: Allocator, files: Files, fault: *[]const u8) Error!Model {
    const h = &files.headers[0];
    const sp = spec.DenseSwaSpec.fromHeader(h) orelse return badShape(fault);
    const n_vocab = vocabOf(files, sp.n_embd) orelse {
        fault.* = "token_embd.weight is missing or has an unexpected shape";
        return error.MissingTensor;
    };
    const windowed = if (spec.DenseSwaSpec.windowed(h)) |w| try arena.dupe(bool, w) else blk: {
        const none = try arena.alloc(bool, sp.block_count);
        @memset(none, false);
        break :blk none;
    };
    return describeDense(arena, files, sp, windowed, n_vocab, fault);
}

/// `files` need no metadata.
pub fn describeDense(arena: Allocator, files: Files, sp: spec.DenseSwaSpec, windowed: []const bool, n_vocab: u32, fault: *[]const u8) Error!Model {
    dense.Engine.checkShape(&sp, windowed.len, n_vocab, 1) catch return badShape(fault);
    const shape = Model.Dense{ .spec = sp, .windowed = windowed, .n_vocab = n_vocab };
    var m = Model{
        .arch = .dense_swa,
        .max_context = sp.context_length,
        .blocks = sp.block_count,
        .file_bytes = 0,
        .resident_bytes = 0,
        .exchanges = 2 * sp.block_count,
        .shape = .{ .dense = shape },
    };
    m.two_gpus = if (dense.Engine.checkShape(&sp, windowed.len, n_vocab, 2)) |_| true else |_| false;
    for (0..if (m.two_gpus) 2 else 1) |i| {
        var b = Builder{ .arena = arena, .files = files, .n_gpu = @intCast(i + 1), .fault = fault };
        for (0..i + 1) |g| try denseWeights(&b, &shape, g);
        m.weights[i] = b.list.items;
    }
    for (m.weights[0]) |r| m.resident_bytes += r.bytes;
    return m;
}

fn denseWeights(b: *Builder, x: *const Model.Dense, g: usize) Error!void {
    const sp = &x.spec;
    const n = b.n_gpu;
    const embd = sp.n_embd;
    const dim = wa.HEAD_DIM;
    const q = sp.n_head * dim;
    const k = sp.n_head_kv * dim;
    const width = struct {
        fn f(p: [2]u32) u32 {
            return p[1] - p[0];
        }
    }.f;
    const ff = width(dense.share(sp.n_ff, dense.NARROW, n, g));
    for (0..sp.block_count) |i| {
        b.block = i;
        const vectors = .{ .{ "attn_norm.weight", embd }, .{ "attn_q_norm.weight", dim }, .{ "attn_k_norm.weight", dim }, .{ "post_attention_norm.weight", embd }, .{ "ffn_norm.weight", embd }, .{ "post_ffw_norm.weight", embd } };
        inline for (vectors) |v| {
            try b.floats(v[0], &.{v[1]});
            try b.add(g, .weights, @as(u64, v[1]) * 4);
        }
        // Name, columns, rows, and this GPU's part of both.
        const matrices = .{
            .{ "attn_q.weight", embd, q, embd, q / n },
            .{ "attn_k.weight", embd, k, embd, k / n },
            .{ "attn_v.weight", embd, k, embd, k / n },
            .{ "attn_gate.weight", embd, q, embd, q / n },
            .{ "attn_output.weight", q, embd, q / n, embd },
            .{ "ffn_gate.weight", embd, sp.n_ff, embd, ff },
            .{ "ffn_up.weight", embd, sp.n_ff, embd, ff },
            .{ "ffn_down.weight", sp.n_ff, embd, ff, embd },
        };
        inline for (matrices) |t| try panels(b, g, t[0], .{ t[1], t[2] }, t[3], t[4]);
    }
    b.block = null;
    try b.floats("output_norm.weight", &.{embd});
    try b.add(g, .weights, @as(u64, embd) * 4);
    try panels(b, g, "output.weight", .{ embd, x.n_vocab }, embd, width(dense.share(x.n_vocab, 1, n, g)));
}

fn panels(b: *Builder, g: usize, name: []const u8, dims: [2]u64, cols: u32, rows: u32) Error!void {
    const lay = try b.layoutOf(name, try b.tensor(name, &dims));
    for ([_]usize{ dense.WIDE, dense.NARROW }, [_]usize{ cols / dense.WIDE, cols % dense.WIDE / dense.NARROW }) |width, n| if (n > 0) {
        try b.add(g, .weights, lay.dataWords(rows * n, width) * 4);
        try b.add(g, .weights, lay.headWords(rows * n, width) * 4);
    };
}

fn denseBuffers(b: *Builder, x: *const Model.Dense, g: usize, context: u32) !void {
    const sp = &x.spec;
    const n: u64 = dense.MAX_BATCH * 4;
    const embd: u64 = sp.n_embd;
    const heads: u64 = sp.n_head / b.n_gpu;
    const q = heads * wa.HEAD_DIM;
    const k: u64 = sp.n_head_kv / b.n_gpu * wa.HEAD_DIM;
    const units = dense.share(sp.n_ff, dense.NARROW, b.n_gpu, g);
    const ff: u64 = units[1] - units[0];
    const rows = dense.share(x.n_vocab, 1, b.n_gpu, g);
    const in: u64 = dense.panelsOf(@intCast(embd));
    const ring = @as(u64, sp.sliding_window) + dense.MAX_BATCH - 1;
    for (x.windowed) |w| for (0..2) |_| try b.add(g, .cache, (if (w) @min(ring, context) else context) * k * 2);
    const work = [_]u64{
        n,     n * wa.HEAD_DIM,              n * embd, n * embd, n * embd,                                                                                                                                             n * q, n * k, n * k, n * q,
        n * q, n * heads * wa.PART_VECS * 4, n * ff,   n * ff,   @max(n * @max(in * 2 * (q + k), in * 2 * ff, dense.panelsOf(@intCast(q)) * embd, dense.panelsOf(@intCast(ff)) * embd), 4 * in * (rows[1] - rows[0])),
    };
    for (work) |bytes| try b.add(g, .scratch, bytes);
}

// --- hybrid, one GPU -----------------------------------------------------------------------------------------------------

fn readGqa(arena: Allocator, files: Files, fault: *[]const u8) Error!Model {
    const h = &files.headers[0];
    if (files.headers.len != 1) {
        fault.* = "the engine reads a single file";
        return error.UnsupportedShape;
    }
    const sp = spec.DeltaNetGqaSpec.fromHeader(h) catch |e| {
        fault.* = try std.fmt.allocPrint(arena, "its dimensions are not those of the kernels ({s})", .{@errorName(e)});
        return error.UnsupportedShape;
    };
    const n_vocab = vocabOf(files, sp.n_embd) orelse {
        fault.* = "token_embd.weight is missing or has an unexpected shape";
        return error.MissingTensor;
    };
    var b = Builder{ .arena = arena, .files = files, .n_gpu = 1, .fault = fault };
    var weights: u64 = 0;
    const load = struct {
        fn f(x: *Builder, total: *u64, name: []const u8, quantized: bool) Error!void {
            const full = if (x.block) |i| try std.fmt.allocPrint(x.arena, "blk.{d}.{s}", .{ i, name }) else name;
            const t = x.files.find(full) orelse {
                x.fault.* = try std.fmt.allocPrint(x.arena, "{s} is missing", .{full});
                return error.MissingTensor;
            };
            if (quantized and t.ggml_type != .q4_k and t.ggml_type != .q6_k) return x.badType(full, t.ggml_type);
            if (!quantized and t.ggml_type != .f32) return x.badType(full, t.ggml_type);
            total.* += std.mem.alignForward(u64, (try t.byteSize()).?, 4);
        }
    }.f;
    if (files.find("token_embd.weight").?.ggml_type != .q6_k) return b.badType("token_embd.weight", files.find("token_embd.weight").?.ggml_type);
    try load(&b, &weights, "token_embd.weight", true);
    try load(&b, &weights, "output_norm.weight", false);
    const qkv: u64 = sp.ssm_inner * 3;
    var cache: u64 = 0;
    for (0..sp.n_layer) |i| {
        b.block = i;
        for ([_][]const u8{ "attn_norm.weight", "post_attention_norm.weight" }) |x| try load(&b, &weights, x, false);
        for ([_][]const u8{ "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight" }) |x| try load(&b, &weights, x, true);
        if ((i + 1) % sp.full_interval == 0) {
            for ([_][]const u8{ "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight" }) |x| try load(&b, &weights, x, true);
            for ([_][]const u8{ "attn_q_norm.weight", "attn_k_norm.weight" }) |x| try load(&b, &weights, x, false);
            cache += 2 * gqa.MAX_CTX * @as(u64, sp.n_kv_head) * sp.head_dim * 4;
        } else {
            for ([_][]const u8{ "attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_out.weight" }) |x| try load(&b, &weights, x, true);
            for ([_][]const u8{ "ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight" }) |x| try load(&b, &weights, x, false);
            cache += 3 * qkv * 4 + @as(u64, sp.ssm_heads) * sp.ssm_hd * sp.ssm_hd * 4;
        }
    }
    const q = @as(u64, sp.n_head) * sp.head_dim;
    const kv = @as(u64, sp.n_kv_head) * sp.head_dim;
    const scratch = 4 * (3 * @as(u64, sp.n_embd) + 2 * qkv + 3 * @as(u64, sp.ssm_inner) + 2 * @as(u64, sp.ssm_heads) + 5 * q + 2 * kv + 3 * @as(u64, sp.n_ff) + n_vocab);
    return .{
        .arch = .deltanet_gqa,
        .max_context = gqa.MAX_CTX,
        .fixed_context = true,
        .blocks = @intCast(sp.n_layer),
        .file_bytes = 0,
        .resident_bytes = weights,
        .shape = .{ .gqa = .{ .cache = cache, .scratch = scratch } },
    };
}

// --- mixture of experts --------------------------------------------------------------------------------------------------

const EMBD = moe.EMBD;
const STREAMS = moe.STREAMS;
const HK = moe.HK;
const HID = moe.HID;

fn readMoe(arena: Allocator, files: Files, fault: *[]const u8) Error!Model {
    const h = &files.headers[0];
    const sp = spec.DeltaNetMoeSpec.fromHeader(h) orelse return badShape(fault);
    const ngrams = spec.NgramSpec.fromHeader(h, files.meta) catch |e| {
        fault.* = "its n-gram metadata are missing or unsupported";
        return e;
    };
    moe.Model.checkShape(&sp, &ngrams) catch return badShape(fault);
    const table = files.find("per_layer_token_embd.weight") orelse {
        fault.* = "per_layer_token_embd.weight is missing";
        return error.MissingTensor;
    };
    const n_vocab = vocabOf(files, sp.n_embd) orelse {
        fault.* = "token_embd.weight is missing or has an unexpected shape";
        return error.MissingTensor;
    };
    if (n_vocab % 8 != 0) return badShape(fault);
    const draft = sp.extra_blocks == 1;
    const trunk = sp.trunkBlocks();
    const all = trunk + @intFromBool(draft);
    const aligned = struct {
        fn f(floats: u64) u64 {
            return std.mem.alignForward(u64, floats * 4, 256);
        }
    }.f;
    var x = Model.Moe{ .n_vocab = n_vocab, .blocks = trunk, .attention = @intFromBool(draft), .version_bytes = 0, .draft = draft };
    for (0..trunk) |i| {
        if ((i + 1) % sp.full_attention_interval == 0) x.attention += 1 else x.version_bytes += aligned(HK * 2 * 128 * 128) + aligned(3 * HK * 512);
        if (i == ngrams.layer) x.version_bytes += aligned(ng.HISTORY * STREAMS);
    }
    var m = Model{
        .arch = .deltanet_moe,
        .max_context = sp.context_length,
        .blocks = sp.block_count,
        .file_bytes = 0,
        .resident_bytes = 0,
        .mapped_bytes = (try table.byteSize()).? + (try files.find("token_embd.weight").?.byteSize()).?,
        .expert_share = @as(f64, routing.USED) / routing.EXPERTS,
        .experts = routing.EXPERTS,
        .layers = try arena.alloc(expert_placement.Layer, all),
        .two_gpus = true,
        .exchanges = 2 * trunk,
        .shape = .{ .moe = x },
    };
    for (0..2) |i| {
        var b = Builder{ .arena = arena, .files = files, .n_gpu = @intCast(i + 1), .fault = fault };
        try moeWeights(&b, &sp, ngrams.layer, n_vocab, m.layers);
        m.weights[i] = b.list.items;
    }
    for (m.weights[0]) |r| m.resident_bytes += r.bytes;
    for (m.layers) |l| m.expert_bytes += l.expert_bytes * routing.EXPERTS;
    return m;
}

/// All weights for two GPUs. For one, all but the experts.
fn moeWeights(b: *Builder, sp: *const spec.DeltaNetMoeSpec, ngram_layer: u32, n_vocab: u32, layers: []expert_placement.Layer) Error!void {
    const trunk = sp.trunkBlocks();
    for (0..trunk) |i| {
        b.block = i;
        if (i == ngram_layer) {
            _ = try b.matrix("ple_key.weight", &.{ EMBD, STREAMS }, STREAMS, EMBD, true);
            _ = try b.matrix("ple_value.weight", &.{ EMBD, EMBD }, EMBD, EMBD, true);
            for ([_][]const u8{ "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight" }) |name| try b.floats(name, &.{STREAMS});
            try b.floats("ple_conv1d.weight", &.{ 4, STREAMS });
            try b.put(.weights, &.{ 3 * STREAMS, 4 * STREAMS });
        }
        try moeBlock(b, (i + 1) % sp.full_attention_interval != 0, &layers[i]);
    }
    if (layers.len > trunk) {
        b.block = trunk;
        try moeBlock(b, false, &layers[trunk]);
        try hyperGate(b, "nextn.hc_head", "down", moe.LOW);
        try b.floats("nextn.enorm.weight", &.{EMBD});
        try b.floats("nextn.hnorm.weight", &.{STREAMS});
        for (0..2) |_| _ = try b.matrix("nextn.eh_proj.weight", &.{ 2 * EMBD, EMBD }, EMBD, EMBD, true);
        try b.put(.weights, &.{EMBD + STREAMS});
    }
    b.block = null;
    try hyperGate(b, "output_hc", "down", moe.LOW);
    _ = try b.matrix("output.weight", &.{ EMBD, n_vocab }, n_vocab / 2, EMBD, false);
}

fn hyperGate(b: *Builder, comptime prefix: []const u8, comptime down: []const u8, rows: u32) Error!void {
    try b.floats(prefix ++ "_norm.weight", &.{STREAMS});
    _ = try b.matrix(prefix ++ "_" ++ down ++ ".weight", &.{ STREAMS, rows }, 4 * rows, EMBD, true);
    _ = try b.matrix(prefix ++ "_up.weight", &.{ moe.LOW, STREAMS }, STREAMS, moe.LOW, true);
    try b.put(.weights, &.{STREAMS});
}

fn moeBlock(b: *Builder, recurrent: bool, layer: *expert_placement.Layer) Error!void {
    try hyperGate(b, "hc_attn", "down_inject", hyper.LOW);
    try hyperGate(b, "hc_ffn", "down_inject", hyper.LOW);
    const run = HK * 128;
    if (recurrent) {
        _ = try b.matrix("attn_qkv_gate.weight", &.{ EMBD, 12 * run }, 6 * run, EMBD, false);
        _ = try b.matrix("ssm_beta_alpha.weight", &.{ EMBD, 8 * HK }, 4 * HK, EMBD, false);
        _ = try b.matrix("ssm_out.weight", &.{ 2 * EMBD, EMBD }, EMBD, EMBD, false);
        try b.floats("ssm_conv1d.weight", &.{ 4, 8 * run });
        try b.floats("ssm_a", &.{4 * HK});
        try b.floats("ssm_dt.bias", &.{4 * HK});
        try b.floats("ssm_norm.weight", &.{128});
        try b.put(.weights, &.{ 4 * run * 4, 4 * HK, 128 });
    } else {
        _ = try b.matrix("attn_q.weight", &.{ EMBD, 4 * EMBD }, 2 * EMBD, EMBD, false);
        const kv = try b.matrix("attn_k.weight", &.{ EMBD, 512 }, moe.KV_ROWS, EMBD, false);
        try b.joined("attn_v.weight", &.{ EMBD, 512 }, kv);
        const index = try b.matrix("indexer.q_proj.weight", &.{ EMBD, 512 }, 640, EMBD, true);
        try b.joined("indexer.k_proj.weight", &.{ EMBD, 128 }, index);
        _ = try b.matrix("attn_output.weight", &.{ 2 * EMBD, EMBD }, EMBD, EMBD, false);
        for ([_][]const u8{ "attn_q_norm.weight", "attn_k_norm.weight" }) |name| try b.floats(name, &.{256});
        for ([_][]const u8{ "indexer.q_norm.weight", "indexer.k_norm.weight" }) |name| try b.floats(name, &.{128});
        try b.put(.weights, &.{ 512, 256 });
    }
    const router = try b.matrix("ffn_gate_inp.weight", &.{ EMBD, routing.EXPERTS }, routing.EXPERTS + 1, EMBD, true);
    try b.joined("ffn_gate_inp_shexp.weight", &.{EMBD}, router);

    const gate = try b.tensor("ffn_gate_exps.weight", &.{ EMBD, 2 * HID, routing.EXPERTS });
    try b.joined("ffn_up_exps.weight", &.{ EMBD, 2 * HID, routing.EXPERTS }, gate);
    const out = try b.tensor("ffn_down_exps.weight", &.{ 2 * HID, EMBD, routing.EXPERTS });
    const one = moe.Loader.packedExperts(gate, out, 1) orelse
        return b.badType("ffn_*_exps.weight", if (pack.layout(gate) == null) gate else out);
    layer.* = .{ .expert_bytes = 0 };
    for (one) |s| layer.expert_bytes += 2 * s;
    if (b.n_gpu == 2) {
        const each = moe.Loader.packedExperts(gate, out, routing.EXPERTS).?;
        for ([_][2]u64{ each[0..2].*, each[2..4].* }) |pair| for (0..2) |g| for (pair) |s| try b.add(g, .weights, s);
    }

    const shared = try b.matrix("ffn_gate_shexp.weight", &.{ EMBD, 2 * HID }, 2 * HID, EMBD, false);
    try b.joined("ffn_up_shexp.weight", &.{ EMBD, 2 * HID }, shared);
    _ = try b.matrix("ffn_down_shexp.weight", &.{ 2 * HID, EMBD }, EMBD, HID, false);
}

/// Scratch, attention caches and recurrent states of both shares.
fn moeBuffers(b: *Builder, x: *const Model.Moe, s: Setup) !void {
    const row: u64 = moe.MAX_BATCH * 4;
    const cap: u64 = s.context;
    const front = HK * (768 + 512);
    for (0..b.n_gpu) |g| for ([_]u64{
        row * @max(routing.USED * EMBD, front + EMBD + cap / sa.BLOCK),
        row * EMBD,
        row * EMBD,
        row * routing.USED * HID,
        moe.MAX_BATCH * @sizeOf(batch_rows.Row),
        row * EMBD,
        row * EMBD,
        row * STREAMS,
        row * 4 * hyper.LOW,
        row * hyper.LOW,
        row * routing.LOGITS,
        row * routing.USED,
        row * routing.EXPERTS,
        routing.EXPERTS * 4,
        (routing.PLAN_HEAD + moe.MAX_BATCH * routing.USED + routing.EXPERTS) * 4,
        row * HID,
        row * 4,
        (moe.DRAFT_ROW + moe.MAX_STREAMS) * STREAMS * 4,
        cap * 64 * 4,
    }) |bytes| try b.add(g, .scratch, bytes);
    if (b.n_gpu == 1) for ([_]u64{
        row * @max(routing.USED * EMBD, front + EMBD),
        row * routing.USED * HID,
        row * EMBD,
        row * EMBD,
        row * HID,
        moe.MAX_TRACK * HK * moe.Model.ATTEND_PARTS * 65 * 16,
    }) |bytes| try b.add(1, .scratch, bytes);

    const places = @min(if (s.checkpoints < 2) 1 else @max(1, s.sequences), moe.MAX_STREAMS);
    const sequences: u64 = if (s.checkpoints < 2) 1 else @max(1, s.sequences);
    const rows = cap * sequences;
    const tail: u64 = (x.blocks + 1) * moe.Model.TAIL_BYTES;
    for (0..2) |g| {
        for (0..x.attention) |_| {
            try b.add(g, .cache, rows * moe.Model.CACHE_ROW.keys);
            try b.add(g, .cache, rows * moe.Model.CACHE_ROW.values);
            if (g < b.n_gpu) try b.add(g, .cache, rows * moe.Model.CACHE_ROW.pool);
        }
        if (g < b.n_gpu) try b.add(g, .cache, sequences * tail);
    }
    const track: u64 = @max(8, s.lookup + 1);
    for (0..2) |g| {
        try b.add(g, .state, track * x.n_vocab / 2 * 4);
        try b.add(g, .state, (track + places - 1) * x.version_bytes);
        if (s.checkpoints > 0) try b.add(g, .state, s.checkpoints * (x.version_bytes + tail + STREAMS * 4));
    }
}

test "the pool reuses what is left of its blocks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = Pool{};
    const a = arena.allocator();
    try p.alloc(a, 1);
    try p.alloc(a, tp.BLOCK_BYTES - 256);
    try std.testing.expectEqual(tp.BLOCK_BYTES, p.total);
    try p.alloc(a, 3 * tp.BLOCK_BYTES);
    try p.alloc(a, 1);
    try p.alloc(a, tp.BLOCK_BYTES);
    try std.testing.expectEqual(6 * tp.BLOCK_BYTES, p.total);
}
