//! Hybrid Gated DeltaNet and GQA inference on Vulkan Compute.
const std = @import("std");
const gguf = @import("../format/gguf.zig");
const spec = @import("spec.zig");
const quant = @import("../format/quant.zig");
const rt = @import("../vk/runtime.zig");
const kquant = @import("../kernels/kquant.zig");
const norm = @import("../kernels/norm.zig");
const elementwise = @import("../kernels/elementwise.zig");
const attention = @import("../kernels/attention.zig");
const deltanet = @import("../kernels/deltanet.zig");
const tokenizer = @import("../text/bpe.zig");
const Allocator = std.mem.Allocator;

const HEADER_READ_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_CTX: usize = 2048;

pub const GenerateOptions = struct {
    max_tokens: usize = 256,
    stop_token_ids: []const u32 = &.{},
    cancelled: ?*const std.atomic.Value(bool) = null,
};

pub const GenerateResult = struct {
    text: []u8,
    prompt_tokens: usize,
    generated_tokens: usize,
    prefill_ms: i64,
    decode_ms: i64,
};

const QuantMat = struct {
    buf: rt.Buffer = .{},
    kind: gguf.GgmlType,

    fn deinit(self: *QuantMat, ctx: *rt.Context) void {
        self.buf.deinit(ctx);
    }
};

const Layer = struct {
    is_full_attn: bool = false,

    // Shared norms + SwiGLU MLP.
    attn_norm: rt.Buffer = .{},
    post_attn_norm: rt.Buffer = .{},
    ffn_gate: QuantMat = .{ .buf = .{}, .kind = .f32 },
    ffn_up: QuantMat = .{ .buf = .{}, .kind = .f32 },
    ffn_down: QuantMat = .{ .buf = .{}, .kind = .f32 },

    // DeltaNet weights & recurrent state (18 layers).
    attn_qkv: QuantMat = .{ .buf = .{}, .kind = .f32 },
    attn_gate: QuantMat = .{ .buf = .{}, .kind = .f32 },
    ssm_conv1d: rt.Buffer = .{},
    ssm_alpha: QuantMat = .{ .buf = .{}, .kind = .f32 },
    ssm_beta: QuantMat = .{ .buf = .{}, .kind = .f32 },
    ssm_a: rt.Buffer = .{},
    ssm_dt_bias: rt.Buffer = .{},
    ssm_norm: rt.Buffer = .{},
    ssm_out: QuantMat = .{ .buf = .{}, .kind = .f32 },
    conv_state: rt.Buffer = .{},
    ssm_state: rt.Buffer = .{},

    // Full GQA attention weights & KV cache (6 layers).
    attn_q: QuantMat = .{ .buf = .{}, .kind = .f32 },
    attn_k: QuantMat = .{ .buf = .{}, .kind = .f32 },
    attn_v: QuantMat = .{ .buf = .{}, .kind = .f32 },
    attn_q_norm: rt.Buffer = .{},
    attn_k_norm: rt.Buffer = .{},
    attn_output: QuantMat = .{ .buf = .{}, .kind = .f32 },
    k_cache: rt.Buffer = .{},
    v_cache: rt.Buffer = .{},

    fn deinit(self: *Layer, ctx: *rt.Context) void {
        self.attn_norm.deinit(ctx);
        self.post_attn_norm.deinit(ctx);
        self.ffn_gate.deinit(ctx);
        self.ffn_up.deinit(ctx);
        self.ffn_down.deinit(ctx);
        if (self.is_full_attn) {
            self.attn_q.deinit(ctx);
            self.attn_k.deinit(ctx);
            self.attn_v.deinit(ctx);
            self.attn_q_norm.deinit(ctx);
            self.attn_k_norm.deinit(ctx);
            self.attn_output.deinit(ctx);
            self.k_cache.deinit(ctx);
            self.v_cache.deinit(ctx);
        } else {
            self.attn_qkv.deinit(ctx);
            self.attn_gate.deinit(ctx);
            self.ssm_conv1d.deinit(ctx);
            self.ssm_alpha.deinit(ctx);
            self.ssm_beta.deinit(ctx);
            self.ssm_a.deinit(ctx);
            self.ssm_dt_bias.deinit(ctx);
            self.ssm_norm.deinit(ctx);
            self.ssm_out.deinit(ctx);
            self.conv_state.deinit(ctx);
            self.ssm_state.deinit(ctx);
        }
    }
};

const Pipelines = struct {
    matvec_q4k: rt.Pipeline,
    matvec_q6k: rt.Pipeline,
    rmsnorm: rt.Pipeline,
    rmsnorm_gated_silu: rt.Pipeline,
    swiglu_mul: rt.Pipeline,
    add_inplace: rt.Pipeline,
    ssm_conv1d_silu: rt.Pipeline,
    deltanet_step: rt.Pipeline,
    split_q_gate: rt.Pipeline,
    rope_partial: rt.Pipeline,
    copy_kv: rt.Pipeline,
    gqa_attn_gated: rt.Pipeline,

    pub fn init(gpa: Allocator, ctx: *rt.Context) !Pipelines {
        const s_q4 = try kquant.buildMatvecQ4K(gpa);
        defer gpa.free(s_q4);
        const s_q6 = try kquant.buildMatvecQ6K(gpa);
        defer gpa.free(s_q6);
        const s_rms = try norm.buildRmsNorm(gpa);
        defer gpa.free(s_rms);
        const s_rmsg = try norm.buildRmsNormGatedSilu(gpa);
        defer gpa.free(s_rmsg);
        const s_swi = try elementwise.buildSwiGluMul(gpa);
        defer gpa.free(s_swi);
        const s_add = try elementwise.buildAddInplace(gpa);
        defer gpa.free(s_add);
        const s_conv = try deltanet.buildSsmConv1dSilu(gpa);
        defer gpa.free(s_conv);
        const s_dn = try deltanet.buildDeltaNetStep(gpa);
        defer gpa.free(s_dn);
        const s_sqg = try attention.buildSplitQGate(gpa);
        defer gpa.free(s_sqg);
        const s_rope = try attention.buildRopePartial(gpa);
        defer gpa.free(s_rope);
        const s_cp = try elementwise.buildCopyKv(gpa);
        defer gpa.free(s_cp);
        const s_gqa = try attention.buildGqaAttnGated(gpa);
        defer gpa.free(s_gqa);

        var p: Pipelines = undefined;
        p.matvec_q4k = try ctx.createPipeline(s_q4, 3, 12);
        errdefer p.matvec_q4k.deinit(ctx);
        p.matvec_q6k = try ctx.createPipeline(s_q6, 3, 12);
        errdefer p.matvec_q6k.deinit(ctx);
        p.rmsnorm = try ctx.createPipeline(s_rms, 3, 12);
        errdefer p.rmsnorm.deinit(ctx);
        p.rmsnorm_gated_silu = try ctx.createPipeline(s_rmsg, 4, 12);
        errdefer p.rmsnorm_gated_silu.deinit(ctx);
        p.swiglu_mul = try ctx.createPipeline(s_swi, 3, 4);
        errdefer p.swiglu_mul.deinit(ctx);
        p.add_inplace = try ctx.createPipeline(s_add, 2, 4);
        errdefer p.add_inplace.deinit(ctx);
        p.ssm_conv1d_silu = try ctx.createPipeline(s_conv, 4, 4);
        errdefer p.ssm_conv1d_silu.deinit(ctx);
        p.deltanet_step = try ctx.createPipeline(s_dn, 7, 12);
        errdefer p.deltanet_step.deinit(ctx);
        p.split_q_gate = try ctx.createPipeline(s_sqg, 3, 8);
        errdefer p.split_q_gate.deinit(ctx);
        p.rope_partial = try ctx.createPipeline(s_rope, 1, 20);
        errdefer p.rope_partial.deinit(ctx);
        p.copy_kv = try ctx.createPipeline(s_cp, 2, 8);
        errdefer p.copy_kv.deinit(ctx);
        p.gqa_attn_gated = try ctx.createPipeline(s_gqa, 5, 24);
        return p;
    }

    pub fn deinit(self: *Pipelines, ctx: *rt.Context) void {
        self.matvec_q4k.deinit(ctx);
        self.matvec_q6k.deinit(ctx);
        self.rmsnorm.deinit(ctx);
        self.rmsnorm_gated_silu.deinit(ctx);
        self.swiglu_mul.deinit(ctx);
        self.add_inplace.deinit(ctx);
        self.ssm_conv1d_silu.deinit(ctx);
        self.deltanet_step.deinit(ctx);
        self.split_q_gate.deinit(ctx);
        self.rope_partial.deinit(ctx);
        self.copy_kv.deinit(ctx);
        self.gqa_attn_gated.deinit(ctx);
        self.* = undefined;
    }
};

pub const Model = struct {
    gpa: Allocator,
    io: std.Io,
    file: std.Io.File,
    ctx: rt.Context,
    pipes: Pipelines,
    tok: tokenizer.Tokenizer,

    // Hyperparameters.
    n_layer: usize,
    n_embd: u32,
    n_ff: u32,
    n_vocab: u32,
    n_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    rotary_dim: u32,
    rope_freq_base: f32,
    rms_eps: f32,
    ssm_heads: u32,
    ssm_hd: u32,
    ssm_inner: u32,
    ssm_qkv: u32,

    // Embedding table (on VRAM for LM head + file offset for 1-row CPU Q6_K lookup).
    tok_emb: QuantMat,
    tok_emb_file_offset: u64,
    tok_emb_row_bytes: usize,
    output_norm: rt.Buffer,
    layers: []Layer,

    // Reusable scratch buffers.
    x_buf: rt.Buffer,
    n_buf: rt.Buffer,
    proj_buf: rt.Buffer,
    qkv_buf: rt.Buffer,
    qkv_conv: rt.Buffer,
    gate_buf: rt.Buffer,
    alpha_buf: rt.Buffer,
    beta_buf: rt.Buffer,
    ssm_y: rt.Buffer,
    ssm_yg: rt.Buffer,
    q_full: rt.Buffer,
    q_buf: rt.Buffer,
    qg_buf: rt.Buffer,
    k_buf: rt.Buffer,
    v_buf: rt.Buffer,
    attn_out: rt.Buffer,
    ff_gate: rt.Buffer,
    ff_up: rt.Buffer,
    ff_mid: rt.Buffer,
    logits: rt.Buffer,

    // Reusable host buffers for resetState / embedding lookup / logits.
    zero_state_host: []u8,
    emb_row_raw: []u8,
    emb_row_f32: []f32,
    logits_host: []f32,

    pub fn load(gpa: Allocator, io: std.Io, path: []const u8, device_index: ?usize, token_config: tokenizer.Config) !Model {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer file.close(io);

        const hdr_buf = try gpa.alloc(u8, HEADER_READ_BYTES);
        defer gpa.free(hdr_buf);
        const n_read = try file.readPositionalAll(io, hdr_buf, 0);
        const hdr_bytes = hdr_buf[0..n_read];

        const header = try gpa.create(gguf.Header);
        defer gpa.destroy(header);
        try gguf.parseInto(hdr_bytes, header);

        var tok = try tokenizer.Tokenizer.loadFromGgufBytes(gpa, hdr_bytes, token_config);
        errdefer tok.deinit();

        const params = try spec.DeltaNetGqaSpec.fromHeader(header);
        const ssm_qkv: u32 = params.ssm_inner * 3;
        const n_vocab: u32 = @intCast(tok.vocab.len);

        const tok_ti = findTensor(header, "token_embd.weight") orelse return error.MissingTensor;
        try validateEmbedding(tok_ti, params.n_embd, n_vocab);

        var ctx = try rt.Context.initDevice(gpa, device_index);
        errdefer ctx.deinit();

        var pipes = try Pipelines.init(gpa, &ctx);
        errdefer pipes.deinit(&ctx);

        const uploadRaw = struct {
            fn f32Buf(g: Allocator, io_h: std.Io, f: std.Io.File, h: *const gguf.Header, c: *rt.Context, name: []const u8) !rt.Buffer {
                const ti = findTensor(h, name) orelse return error.MissingTensor;
                const bs: usize = @intCast((try ti.byteSize()) orelse return error.InvalidTensor);
                if (bs == 0 or bs > std.math.maxInt(u32)) return error.InvalidTensor;
                const raw = try g.alloc(u8, bs);
                defer g.free(raw);
                if (try f.readPositionalAll(io_h, raw, h.data_offset + ti.offset) != bs) return error.Truncated;
                const padded = (bs + 3) & ~@as(usize, 3);
                var buf = try c.createBuffer(padded, false);
                errdefer buf.deinit(c);
                try buf.upload(c, raw);
                return buf;
            }
            fn quantMat(g: Allocator, io_h: std.Io, f: std.Io.File, h: *const gguf.Header, c: *rt.Context, name: []const u8) !QuantMat {
                const ti = findTensor(h, name) orelse return error.MissingTensor;
                if (ti.n_dims != 2 or ti.dims[0] % 256 != 0) return error.InvalidTensor;
                if (ti.ggml_type != .q4_k and ti.ggml_type != .q6_k) return error.UnsupportedQuant;
                const bs: usize = @intCast((try ti.byteSize()) orelse return error.InvalidTensor);
                if (bs == 0 or bs > std.math.maxInt(u32)) return error.InvalidTensor;
                const raw = try g.alloc(u8, bs);
                defer g.free(raw);
                if (try f.readPositionalAll(io_h, raw, h.data_offset + ti.offset) != bs) return error.Truncated;
                const padded = (bs + 3) & ~@as(usize, 3);
                var buf = try c.createBuffer(padded, false);
                errdefer buf.deinit(c);
                try buf.upload(c, raw);
                return .{ .buf = buf, .kind = ti.ggml_type };
            }
        };

        var tok_emb = try uploadRaw.quantMat(gpa, io, file, header, &ctx, "token_embd.weight");
        errdefer tok_emb.deinit(&ctx);
        const tok_emb_file_offset = header.data_offset + tok_ti.offset;
        const tok_emb_row_bytes: usize = (@as(usize, params.n_embd) / 256) * @sizeOf(quant.Q6_KBlock);
        var output_norm = try uploadRaw.f32Buf(gpa, io, file, header, &ctx, "output_norm.weight");
        errdefer output_norm.deinit(&ctx);

        const ssm_state_bytes: usize = @as(usize, params.ssm_heads) * params.ssm_hd * params.ssm_hd * 4;
        const conv_state_bytes: usize = 3 * @as(usize, ssm_qkv) * 4;
        const kv_cache_bytes: usize = MAX_CTX * @as(usize, params.n_kv_head) * params.head_dim * 4;

        var name_buf: [128]u8 = undefined;
        const layers = try gpa.alloc(Layer, params.n_layer);
        @memset(layers, .{});
        errdefer {
            for (layers) |*layer| layer.deinit(&ctx);
            gpa.free(layers);
        }
        for (layers, 0..) |*l, i| {
            const is_full = ((i + 1) % params.full_interval) == 0;
            l.is_full_attn = is_full;
            l.attn_norm = try uploadRaw.f32Buf(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{i}));
            l.post_attn_norm = try uploadRaw.f32Buf(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.post_attention_norm.weight", .{i}));
            l.ffn_gate = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate.weight", .{i}));
            l.ffn_up = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up.weight", .{i}));
            l.ffn_down = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down.weight", .{i}));
            if (is_full) {
                l.attn_q = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{i}));
                l.attn_k = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{i}));
                l.attn_v = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{i}));
                l.attn_q_norm = try uploadRaw.f32Buf(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q_norm.weight", .{i}));
                l.attn_k_norm = try uploadRaw.f32Buf(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k_norm.weight", .{i}));
                l.attn_output = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{i}));
                l.k_cache = try ctx.createBuffer(kv_cache_bytes, false);
                l.v_cache = try ctx.createBuffer(kv_cache_bytes, false);
            } else {
                l.attn_qkv = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_qkv.weight", .{i}));
                l.attn_gate = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_gate.weight", .{i}));
                l.ssm_conv1d = try uploadRaw.f32Buf(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_conv1d.weight", .{i}));
                l.ssm_alpha = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_alpha.weight", .{i}));
                l.ssm_beta = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_beta.weight", .{i}));
                l.ssm_a = try uploadRaw.f32Buf(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_a", .{i}));
                l.ssm_dt_bias = try uploadRaw.f32Buf(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_dt.bias", .{i}));
                l.ssm_norm = try uploadRaw.f32Buf(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_norm.weight", .{i}));
                l.ssm_out = try uploadRaw.quantMat(gpa, io, file, header, &ctx, try std.fmt.bufPrint(&name_buf, "blk.{d}.ssm_out.weight", .{i}));
                l.conv_state = try ctx.createBuffer(conv_state_bytes, false);
                l.ssm_state = try ctx.createBuffer(ssm_state_bytes, false);
            }
        }

        // Allocate all scratch buffers BEFORE returning `.ctx = ctx` by value.
        var x_buf = try ctx.createBuffer(@as(u64, params.n_embd) * 4, false);
        errdefer x_buf.deinit(&ctx);
        var n_buf = try ctx.createBuffer(@as(u64, params.n_embd) * 4, false);
        errdefer n_buf.deinit(&ctx);
        var proj_buf = try ctx.createBuffer(@as(u64, params.n_embd) * 4, false);
        errdefer proj_buf.deinit(&ctx);
        var qkv_buf = try ctx.createBuffer(@as(u64, ssm_qkv) * 4, false);
        errdefer qkv_buf.deinit(&ctx);
        var qkv_conv = try ctx.createBuffer(@as(u64, ssm_qkv) * 4, false);
        errdefer qkv_conv.deinit(&ctx);
        var gate_buf = try ctx.createBuffer(@as(u64, params.ssm_inner) * 4, false);
        errdefer gate_buf.deinit(&ctx);
        var alpha_buf = try ctx.createBuffer(@as(u64, params.ssm_heads) * 4, false);
        errdefer alpha_buf.deinit(&ctx);
        var beta_buf = try ctx.createBuffer(@as(u64, params.ssm_heads) * 4, false);
        errdefer beta_buf.deinit(&ctx);
        var ssm_y = try ctx.createBuffer(@as(u64, params.ssm_inner) * 4, false);
        errdefer ssm_y.deinit(&ctx);
        var ssm_yg = try ctx.createBuffer(@as(u64, params.ssm_inner) * 4, false);
        errdefer ssm_yg.deinit(&ctx);
        var q_full = try ctx.createBuffer(@as(u64, params.n_head) * params.head_dim * 2 * 4, false);
        errdefer q_full.deinit(&ctx);
        var q_buf = try ctx.createBuffer(@as(u64, params.n_head) * params.head_dim * 4, false);
        errdefer q_buf.deinit(&ctx);
        var qg_buf = try ctx.createBuffer(@as(u64, params.n_head) * params.head_dim * 4, false);
        errdefer qg_buf.deinit(&ctx);
        var k_buf = try ctx.createBuffer(@as(u64, params.n_kv_head) * params.head_dim * 4, false);
        errdefer k_buf.deinit(&ctx);
        var v_buf = try ctx.createBuffer(@as(u64, params.n_kv_head) * params.head_dim * 4, false);
        errdefer v_buf.deinit(&ctx);
        var attn_out = try ctx.createBuffer(@as(u64, params.n_head) * params.head_dim * 4, false);
        errdefer attn_out.deinit(&ctx);
        var ff_gate = try ctx.createBuffer(@as(u64, params.n_ff) * 4, false);
        errdefer ff_gate.deinit(&ctx);
        var ff_up = try ctx.createBuffer(@as(u64, params.n_ff) * 4, false);
        errdefer ff_up.deinit(&ctx);
        var ff_mid = try ctx.createBuffer(@as(u64, params.n_ff) * 4, false);
        errdefer ff_mid.deinit(&ctx);
        var logits = try ctx.createBuffer(@as(u64, n_vocab) * 4, true);
        errdefer logits.deinit(&ctx);

        const zero_state_host = try gpa.alloc(u8, @max(ssm_state_bytes, conv_state_bytes));
        errdefer gpa.free(zero_state_host);
        @memset(zero_state_host, 0);
        const emb_row_raw = try gpa.alloc(u8, tok_emb_row_bytes);
        errdefer gpa.free(emb_row_raw);
        const emb_row_f32 = try gpa.alloc(f32, params.n_embd);
        errdefer gpa.free(emb_row_f32);
        const logits_host = try gpa.alloc(f32, n_vocab);

        return .{
            .gpa = gpa,
            .io = io,
            .file = file,
            .ctx = ctx,
            .pipes = pipes,
            .tok = tok,
            .n_layer = params.n_layer,
            .n_embd = params.n_embd,
            .n_ff = params.n_ff,
            .n_vocab = n_vocab,
            .n_head = params.n_head,
            .n_kv_head = params.n_kv_head,
            .head_dim = params.head_dim,
            .rotary_dim = params.rotary_dim,
            .rope_freq_base = params.rope_freq_base,
            .rms_eps = params.rms_eps,
            .ssm_heads = params.ssm_heads,
            .ssm_hd = params.ssm_hd,
            .ssm_inner = params.ssm_inner,
            .ssm_qkv = ssm_qkv,
            .tok_emb = tok_emb,
            .tok_emb_file_offset = tok_emb_file_offset,
            .tok_emb_row_bytes = tok_emb_row_bytes,
            .output_norm = output_norm,
            .layers = layers,
            .x_buf = x_buf,
            .n_buf = n_buf,
            .proj_buf = proj_buf,
            .qkv_buf = qkv_buf,
            .qkv_conv = qkv_conv,
            .gate_buf = gate_buf,
            .alpha_buf = alpha_buf,
            .beta_buf = beta_buf,
            .ssm_y = ssm_y,
            .ssm_yg = ssm_yg,
            .q_full = q_full,
            .q_buf = q_buf,
            .qg_buf = qg_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .ff_gate = ff_gate,
            .ff_up = ff_up,
            .ff_mid = ff_mid,
            .logits = logits,
            .zero_state_host = zero_state_host,
            .emb_row_raw = emb_row_raw,
            .emb_row_f32 = emb_row_f32,
            .logits_host = logits_host,
        };
    }

    pub fn deinit(self: *Model) void {
        self.gpa.free(self.logits_host);
        self.gpa.free(self.emb_row_f32);
        self.gpa.free(self.emb_row_raw);
        self.gpa.free(self.zero_state_host);

        self.logits.deinit(&self.ctx);
        self.ff_mid.deinit(&self.ctx);
        self.ff_up.deinit(&self.ctx);
        self.ff_gate.deinit(&self.ctx);
        self.attn_out.deinit(&self.ctx);
        self.v_buf.deinit(&self.ctx);
        self.k_buf.deinit(&self.ctx);
        self.qg_buf.deinit(&self.ctx);
        self.q_buf.deinit(&self.ctx);
        self.q_full.deinit(&self.ctx);
        self.ssm_yg.deinit(&self.ctx);
        self.ssm_y.deinit(&self.ctx);
        self.beta_buf.deinit(&self.ctx);
        self.alpha_buf.deinit(&self.ctx);
        self.gate_buf.deinit(&self.ctx);
        self.qkv_conv.deinit(&self.ctx);
        self.qkv_buf.deinit(&self.ctx);
        self.proj_buf.deinit(&self.ctx);
        self.n_buf.deinit(&self.ctx);
        self.x_buf.deinit(&self.ctx);

        for (self.layers) |*l| l.deinit(&self.ctx);
        self.gpa.free(self.layers);
        self.output_norm.deinit(&self.ctx);
        self.tok_emb.deinit(&self.ctx);
        self.pipes.deinit(&self.ctx);
        self.tok.deinit();
        self.ctx.deinit();
        self.file.close(self.io);
        self.* = undefined;
    }

    pub fn resetState(self: *Model) !void {
        const ssm_bytes: usize = @as(usize, self.ssm_heads) * self.ssm_hd * self.ssm_hd * 4;
        const conv_bytes: usize = 3 * @as(usize, self.ssm_qkv) * 4;
        for (self.layers) |*l| {
            if (!l.is_full_attn) {
                try l.conv_state.upload(&self.ctx, self.zero_state_host[0..conv_bytes]);
                try l.ssm_state.upload(&self.ctx, self.zero_state_host[0..ssm_bytes]);
            }
        }
    }

    fn dispatchMatvec(self: *Model, x: *const rt.Buffer, w: *const QuantMat, y: *const rt.Buffer, n: u32, k: u32) !void {
        try kquant.validateK(k);
        const Pc = extern struct { n: u32, k: u32, grid_x_stride: u32 };
        const stride = kquant.DEFAULT_GRID_X_STRIDE;
        const pc: Pc = .{ .n = n, .k = k, .grid_x_stride = stride };
        const gx = @min(n, stride);
        const gy = (n + stride - 1) / stride;
        const pipe = if (w.kind == .q6_k) &self.pipes.matvec_q6k else &self.pipes.matvec_q4k;
        try self.ctx.dispatch(pipe, &.{ x, &w.buf, y }, std.mem.asBytes(&pc), gx, gy, 1);
    }

    fn forwardToken(self: *Model, tok_id: u32, pos: u32, compute_logits: bool) !void {
        // 1. Dequantize single token embedding row (Q6_K) on CPU and upload to x_buf.
        const off = self.tok_emb_file_offset + @as(u64, tok_id) * self.tok_emb_row_bytes;
        if (try self.file.readPositionalAll(self.io, self.emb_row_raw, off) != self.tok_emb_row_bytes) return error.Truncated;
        const n_blocks = @as(usize, self.n_embd) / 256;
        for (0..n_blocks) |bi| {
            const blk_ptr: *const quant.Q6_KBlock = @ptrCast(@alignCast(self.emb_row_raw[bi * @sizeOf(quant.Q6_KBlock) ..][0..@sizeOf(quant.Q6_KBlock)]));
            quant.dequantQ6_KBlock(blk_ptr, self.emb_row_f32[bi * 256 ..][0..256]);
        }
        try self.x_buf.upload(&self.ctx, std.mem.sliceAsBytes(self.emb_row_f32));

        // 2. Batch all 24 layers into a single GPU command buffer.
        const RmsPc = extern struct { rows: u32, d: u32, eps: f32 };
        const DeltaPc = extern struct { n_head: u32, hd: u32, eps: f32 };
        const SplitPc = extern struct { n_head: u32, hd: u32 };
        const RopePc = extern struct { n_head: u32, hd: u32, rotary_dim: u32, pos: u32, freq_base: f32 };
        const CopyPc = extern struct { d: u32, pos: u32 };
        const GqaPc = extern struct { kv_len: u32, n_head: u32, n_kv_head: u32, hd: u32, scale: f32, pad: u32 };

        const q_dim = self.n_head * self.head_dim;
        const kv_dim = self.n_kv_head * self.head_dim;
        const gqa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));

        try self.ctx.beginBatch();
        for (self.layers) |*l| {
            const rms_embd: RmsPc = .{ .rows = 1, .d = self.n_embd, .eps = self.rms_eps };
            try self.ctx.dispatch(&self.pipes.rmsnorm, &.{ &self.x_buf, &l.attn_norm, &self.n_buf }, std.mem.asBytes(&rms_embd), 1, 1, 1);

            if (!l.is_full_attn) {
                try self.dispatchMatvec(&self.n_buf, &l.attn_qkv, &self.qkv_buf, self.ssm_qkv, self.n_embd);
                try self.dispatchMatvec(&self.n_buf, &l.attn_gate, &self.gate_buf, self.ssm_inner, self.n_embd);
                try self.dispatchMatvec(&self.n_buf, &l.ssm_alpha, &self.alpha_buf, self.ssm_heads, self.n_embd);
                try self.dispatchMatvec(&self.n_buf, &l.ssm_beta, &self.beta_buf, self.ssm_heads, self.n_embd);

                try self.ctx.dispatch(&self.pipes.ssm_conv1d_silu, &.{ &self.qkv_buf, &l.conv_state, &l.ssm_conv1d, &self.qkv_conv }, std.mem.asBytes(&self.ssm_qkv), (self.ssm_qkv + 63) / 64, 1, 1);
                const dpc: DeltaPc = .{ .n_head = self.ssm_heads, .hd = self.ssm_hd, .eps = self.rms_eps };
                try self.ctx.dispatch(&self.pipes.deltanet_step, &.{ &self.qkv_conv, &self.alpha_buf, &self.beta_buf, &l.ssm_a, &l.ssm_dt_bias, &l.ssm_state, &self.ssm_y }, std.mem.asBytes(&dpc), self.ssm_hd, self.ssm_heads, 1);

                const rms_ssm: RmsPc = .{ .rows = self.ssm_heads, .d = self.ssm_hd, .eps = self.rms_eps };
                try self.ctx.dispatch(&self.pipes.rmsnorm_gated_silu, &.{ &self.ssm_y, &l.ssm_norm, &self.gate_buf, &self.ssm_yg }, std.mem.asBytes(&rms_ssm), self.ssm_heads, 1, 1);
                try self.dispatchMatvec(&self.ssm_yg, &l.ssm_out, &self.proj_buf, self.n_embd, self.ssm_inner);
            } else {
                try self.dispatchMatvec(&self.n_buf, &l.attn_q, &self.q_full, q_dim * 2, self.n_embd);
                try self.dispatchMatvec(&self.n_buf, &l.attn_k, &self.k_buf, kv_dim, self.n_embd);
                try self.dispatchMatvec(&self.n_buf, &l.attn_v, &self.v_buf, kv_dim, self.n_embd);

                const spc: SplitPc = .{ .n_head = self.n_head, .hd = self.head_dim };
                try self.ctx.dispatch(&self.pipes.split_q_gate, &.{ &self.q_full, &self.q_buf, &self.qg_buf }, std.mem.asBytes(&spc), (q_dim + 63) / 64, 1, 1);

                const rms_q: RmsPc = .{ .rows = self.n_head, .d = self.head_dim, .eps = self.rms_eps };
                const rms_k: RmsPc = .{ .rows = self.n_kv_head, .d = self.head_dim, .eps = self.rms_eps };
                try self.ctx.dispatch(&self.pipes.rmsnorm, &.{ &self.q_buf, &l.attn_q_norm, &self.q_buf }, std.mem.asBytes(&rms_q), self.n_head, 1, 1);
                try self.ctx.dispatch(&self.pipes.rmsnorm, &.{ &self.k_buf, &l.attn_k_norm, &self.k_buf }, std.mem.asBytes(&rms_k), self.n_kv_head, 1, 1);

                const rq: RopePc = .{ .n_head = self.n_head, .hd = self.head_dim, .rotary_dim = self.rotary_dim, .pos = pos, .freq_base = self.rope_freq_base };
                const rk: RopePc = .{ .n_head = self.n_kv_head, .hd = self.head_dim, .rotary_dim = self.rotary_dim, .pos = pos, .freq_base = self.rope_freq_base };
                try self.ctx.dispatch(&self.pipes.rope_partial, &.{&self.q_buf}, std.mem.asBytes(&rq), self.n_head, 1, 1);
                try self.ctx.dispatch(&self.pipes.rope_partial, &.{&self.k_buf}, std.mem.asBytes(&rk), self.n_kv_head, 1, 1);

                const cpc: CopyPc = .{ .d = kv_dim, .pos = pos };
                try self.ctx.dispatch(&self.pipes.copy_kv, &.{ &self.k_buf, &l.k_cache }, std.mem.asBytes(&cpc), (kv_dim + 63) / 64, 1, 1);
                try self.ctx.dispatch(&self.pipes.copy_kv, &.{ &self.v_buf, &l.v_cache }, std.mem.asBytes(&cpc), (kv_dim + 63) / 64, 1, 1);

                const gpc: GqaPc = .{ .kv_len = pos + 1, .n_head = self.n_head, .n_kv_head = self.n_kv_head, .hd = self.head_dim, .scale = gqa_scale, .pad = 0 };
                try self.ctx.dispatch(&self.pipes.gqa_attn_gated, &.{ &self.q_buf, &l.k_cache, &l.v_cache, &self.qg_buf, &self.attn_out }, std.mem.asBytes(&gpc), self.n_head, 1, 1);
                try self.dispatchMatvec(&self.attn_out, &l.attn_output, &self.proj_buf, self.n_embd, q_dim);
            }

            try self.ctx.dispatch(&self.pipes.add_inplace, &.{ &self.x_buf, &self.proj_buf }, std.mem.asBytes(&self.n_embd), (self.n_embd + 63) / 64, 1, 1);

            // SwiGLU MLP.
            try self.ctx.dispatch(&self.pipes.rmsnorm, &.{ &self.x_buf, &l.post_attn_norm, &self.n_buf }, std.mem.asBytes(&rms_embd), 1, 1, 1);
            try self.dispatchMatvec(&self.n_buf, &l.ffn_gate, &self.ff_gate, self.n_ff, self.n_embd);
            try self.dispatchMatvec(&self.n_buf, &l.ffn_up, &self.ff_up, self.n_ff, self.n_embd);
            try self.ctx.dispatch(&self.pipes.swiglu_mul, &.{ &self.ff_gate, &self.ff_up, &self.ff_mid }, std.mem.asBytes(&self.n_ff), (self.n_ff + 63) / 64, 1, 1);
            try self.dispatchMatvec(&self.ff_mid, &l.ffn_down, &self.proj_buf, self.n_embd, self.n_ff);
            try self.ctx.dispatch(&self.pipes.add_inplace, &.{ &self.x_buf, &self.proj_buf }, std.mem.asBytes(&self.n_embd), (self.n_embd + 63) / 64, 1, 1);
        }

        if (compute_logits) {
            const rms_embd: RmsPc = .{ .rows = 1, .d = self.n_embd, .eps = self.rms_eps };
            try self.ctx.dispatch(&self.pipes.rmsnorm, &.{ &self.x_buf, &self.output_norm, &self.n_buf }, std.mem.asBytes(&rms_embd), 1, 1, 1);
            try self.dispatchMatvec(&self.n_buf, &self.tok_emb, &self.logits, self.n_vocab, self.n_embd);
        }
        try self.ctx.endBatch();
    }

    /// Greedy generation from an already tokenized prompt. The caller owns result.text.
    pub fn generate(self: *Model, prompt: []const u32, opts: GenerateOptions) !GenerateResult {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (prompt.len > MAX_CTX) return error.PromptTooLong;
        for (prompt) |id| if (id >= self.n_vocab) return error.InvalidToken;
        try self.resetState();

        const t0 = std.Io.Timestamp.now(self.io, .awake);
        var pos: u32 = 0;
        for (prompt, 0..) |tid, i| {
            if (opts.cancelled) |cf| if (cf.load(.acquire)) return error.Canceled;
            try self.forwardToken(tid, pos, i + 1 == prompt.len);
            pos += 1;
        }
        const t1 = std.Io.Timestamp.now(self.io, .awake);

        var gen: std.ArrayList(u32) = .empty;
        defer gen.deinit(self.gpa);

        const max_gen = @min(opts.max_tokens, MAX_CTX -| @as(usize, pos));
        for (0..max_gen) |_| {
            if (opts.cancelled) |cf| if (cf.load(.acquire)) return error.Canceled;
            try self.logits.download(&self.ctx, std.mem.sliceAsBytes(self.logits_host));
            const next = try @import("../numeric.zig").bestLogit(self.logits_host, self.logits_host.len);
            if (next == self.tok.eos_token_id or std.mem.findScalar(u32, opts.stop_token_ids, next) != null) break;
            try gen.append(self.gpa, next);

            // Repetition guard: stop if last 8 tokens are identical.
            if (gen.items.len >= 8) {
                const tail = gen.items[gen.items.len - 8 ..];
                var all_eq = true;
                for (tail[1..]) |t| if (t != tail[0]) {
                    all_eq = false;
                    break;
                };
                if (all_eq) break;
            }
            try self.forwardToken(next, pos, true);
            pos += 1;
        }
        const t2 = std.Io.Timestamp.now(self.io, .awake);

        return .{
            .text = try self.tok.decode(self.gpa, gen.items),
            .prompt_tokens = prompt.len,
            .generated_tokens = gen.items.len,
            .prefill_ms = t0.durationTo(t1).toMilliseconds(),
            .decode_ms = t1.durationTo(t2).toMilliseconds(),
        };
    }
};

fn findTensor(header: *const gguf.Header, name: []const u8) ?*const gguf.TensorInfo {
    for (header.tensors[0..header.tensor_len]) |*t| {
        if (std.mem.eql(u8, t.name(), name)) return t;
    }
    return null;
}

fn validateEmbedding(t: *const gguf.TensorInfo, width: u32, vocab: u32) !void {
    if (t.ggml_type != .q6_k) return error.UnsupportedQuant;
    if (t.n_dims != 2 or t.dims[0] != width or t.dims[1] != vocab or vocab == 0) return error.InvalidTensor;
    try kquant.validateK(width);
}

test "embedding lookup only accepts complete Q6_K rows with the expected shape" {
    var t = gguf.TensorInfo{ .n_dims = 2, .dims = .{ 512, 37, 1, 1 }, .ggml_type = .q4_k };
    try std.testing.expectError(error.UnsupportedQuant, validateEmbedding(&t, 512, 37));
    t.ggml_type = .q6_k;
    try std.testing.expectError(error.InvalidTensor, validateEmbedding(&t, 512, 38));
    try validateEmbedding(&t, 512, 37);
}

test "partially loaded layers release initialized buffers on either path" {
    const mock = struct {
        var destroyed: u64 = 0;
        fn destroy(_: rt.VkDevice, handle: rt.VkBuffer, _: ?*const anyopaque) callconv(.c) void {
            destroyed |= handle;
        }
    };
    var ctx: rt.Context = undefined;
    ctx.pending = false;
    ctx.device = null;
    ctx.vkDestroyBuffer = mock.destroy;
    mock.destroyed = 0;
    var layers = [_]Layer{ .{}, .{ .is_full_attn = true }, .{} };
    layers[0].attn_norm.handle = 1;
    layers[0].ssm_alpha.buf.handle = 2;
    layers[1].attn_q.buf.handle = 4;
    for (&layers) |*layer| layer.deinit(&ctx);
    try std.testing.expectEqual(7, mock.destroyed);
}
