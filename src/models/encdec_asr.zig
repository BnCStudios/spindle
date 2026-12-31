//! FP16 encoder-decoder speech recognition on Vulkan Compute.
const std = @import("std");
const rt = @import("../vk/runtime.zig");
const ggml = @import("../format/ggml_asr.zig");
const mel = @import("../audio/log_mel.zig");
const dense_f16 = @import("../kernels/dense_f16.zig");
const norm = @import("../kernels/norm.zig");
const elementwise = @import("../kernels/elementwise.zig");
const attention = @import("../kernels/attention.zig");
const Allocator = std.mem.Allocator;

pub const Profile = struct {
    mel_ms: f64 = 0,
    conv_ms: f64 = 0,
    encoder_ms: f64 = 0,
    cross_kv_ms: f64 = 0,
    decoder_ms: f64 = 0,
    tokens: usize = 0,
};

pub const TranscribeOptions = struct {
    prompt: []const u8 = "",
    max_tokens: usize = 224,
    cancelled: ?*const std.atomic.Value(bool) = null,
    io: ?std.Io = null,
    profile: ?*Profile = null,
};

const EncLayer = struct {
    attn_ln_w: rt.Buffer = .{},
    attn_ln_b: rt.Buffer = .{},
    q_w: rt.Buffer = .{},
    q_b: rt.Buffer = .{},
    k_w: rt.Buffer = .{},
    v_w: rt.Buffer = .{},
    v_b: rt.Buffer = .{},
    o_w: rt.Buffer = .{},
    o_b: rt.Buffer = .{},
    mlp_ln_w: rt.Buffer = .{},
    mlp_ln_b: rt.Buffer = .{},
    mlp0_w: rt.Buffer = .{},
    mlp0_b: rt.Buffer = .{},
    mlp2_w: rt.Buffer = .{},
    mlp2_b: rt.Buffer = .{},

    fn deinit(self: *EncLayer, ctx: *rt.Context) void {
        self.attn_ln_w.deinit(ctx);
        self.attn_ln_b.deinit(ctx);
        self.q_w.deinit(ctx);
        self.q_b.deinit(ctx);
        self.k_w.deinit(ctx);
        self.v_w.deinit(ctx);
        self.v_b.deinit(ctx);
        self.o_w.deinit(ctx);
        self.o_b.deinit(ctx);
        self.mlp_ln_w.deinit(ctx);
        self.mlp_ln_b.deinit(ctx);
        self.mlp0_w.deinit(ctx);
        self.mlp0_b.deinit(ctx);
        self.mlp2_w.deinit(ctx);
        self.mlp2_b.deinit(ctx);
    }
};

const DecLayer = struct {
    attn_ln_w: rt.Buffer = .{},
    attn_ln_b: rt.Buffer = .{},
    q_w: rt.Buffer = .{},
    q_b: rt.Buffer = .{},
    k_w: rt.Buffer = .{},
    v_w: rt.Buffer = .{},
    v_b: rt.Buffer = .{},
    o_w: rt.Buffer = .{},
    o_b: rt.Buffer = .{},
    cross_ln_w: rt.Buffer = .{},
    cross_ln_b: rt.Buffer = .{},
    cross_q_w: rt.Buffer = .{},
    cross_q_b: rt.Buffer = .{},
    cross_k_w: rt.Buffer = .{},
    cross_v_w: rt.Buffer = .{},
    cross_v_b: rt.Buffer = .{},
    cross_o_w: rt.Buffer = .{},
    cross_o_b: rt.Buffer = .{},
    mlp_ln_w: rt.Buffer = .{},
    mlp_ln_b: rt.Buffer = .{},
    mlp0_w: rt.Buffer = .{},
    mlp0_b: rt.Buffer = .{},
    mlp2_w: rt.Buffer = .{},
    mlp2_b: rt.Buffer = .{},

    // Cached KV buffers on VRAM.
    self_k: rt.Buffer = .{},
    self_v: rt.Buffer = .{},
    cross_k: rt.Buffer = .{},
    cross_v: rt.Buffer = .{},

    fn deinit(self: *DecLayer, ctx: *rt.Context) void {
        self.attn_ln_w.deinit(ctx);
        self.attn_ln_b.deinit(ctx);
        self.q_w.deinit(ctx);
        self.q_b.deinit(ctx);
        self.k_w.deinit(ctx);
        self.v_w.deinit(ctx);
        self.v_b.deinit(ctx);
        self.o_w.deinit(ctx);
        self.o_b.deinit(ctx);
        self.cross_ln_w.deinit(ctx);
        self.cross_ln_b.deinit(ctx);
        self.cross_q_w.deinit(ctx);
        self.cross_q_b.deinit(ctx);
        self.cross_k_w.deinit(ctx);
        self.cross_v_w.deinit(ctx);
        self.cross_v_b.deinit(ctx);
        self.cross_o_w.deinit(ctx);
        self.cross_o_b.deinit(ctx);
        self.mlp_ln_w.deinit(ctx);
        self.mlp_ln_b.deinit(ctx);
        self.mlp0_w.deinit(ctx);
        self.mlp0_b.deinit(ctx);
        self.mlp2_w.deinit(ctx);
        self.mlp2_b.deinit(ctx);
        self.self_k.deinit(ctx);
        self.self_v.deinit(ctx);
        self.cross_k.deinit(ctx);
        self.cross_v.deinit(ctx);
    }
};

const Pipelines = struct {
    linear_f16: rt.Pipeline,
    gemm_f16: rt.Pipeline,
    gemm_tile: u32,
    layernorm: rt.Pipeline,
    ln_fast: bool,
    add_inplace: rt.Pipeline,
    gelu_inplace: rt.Pipeline,
    conv1d_f16: rt.Pipeline,
    attention: rt.Pipeline,
    enc_attention: ?rt.Pipeline = null,
    embed_pos_f16: rt.Pipeline,
    copy_kv: rt.Pipeline,

    pub fn init(gpa: Allocator, ctx: *rt.Context) !Pipelines {
        const s_lin = try dense_f16.buildLinearF16(gpa);
        defer gpa.free(s_lin);
        const s_add = try elementwise.buildAddInplace(gpa);
        defer gpa.free(s_add);
        const s_gelu = try elementwise.buildGeluInplace(gpa);
        defer gpa.free(s_gelu);
        const s_conv = try dense_f16.buildConv1dF16(gpa);
        defer gpa.free(s_conv);
        const s_emb = try dense_f16.buildEmbedPosF16(gpa);
        defer gpa.free(s_emb);
        const s_cp = try elementwise.buildCopyKv(gpa);
        defer gpa.free(s_cp);

        var p: Pipelines = undefined;
        p.linear_f16 = try ctx.createPipeline(s_lin, 4, 16);
        errdefer p.linear_f16.deinit(ctx);
        if (ctx.matrices and ctx.subgroup_size == 32) {
            var s_cm = try dense_f16.buildGemmF16CoopMat64(gpa);
            defer s_cm.deinit(gpa);
            p.gemm_f16 = try ctx.createPipeline(s_cm.words, 4, 16);
            p.gemm_tile = 64;
        } else if (ctx.matrices) {
            var s_cm = try dense_f16.buildGemmF16CoopMat(gpa, ctx.subgroup_size);
            defer s_cm.deinit(gpa);
            p.gemm_f16 = try ctx.createPipeline(s_cm.words, 4, 16);
            p.gemm_tile = 32;
        } else {
            const s_gemm = try dense_f16.buildGemmF16(gpa);
            defer gpa.free(s_gemm);
            p.gemm_f16 = try ctx.createPipeline(s_gemm, 4, 16);
            p.gemm_tile = 64;
        }
        errdefer p.gemm_f16.deinit(ctx);
        if (ctx.subgroup_size == 32 or ctx.subgroup_size == 64) {
            var s_lnf = try norm.buildLayerNormFast(gpa, ctx.subgroup_size);
            defer s_lnf.deinit(gpa);
            p.layernorm = try ctx.createPipeline(s_lnf.words, 4, 12);
            p.ln_fast = true;
        } else {
            const s_ln = try norm.buildLayerNorm(gpa);
            defer gpa.free(s_ln);
            p.layernorm = try ctx.createPipeline(s_ln, 4, 12);
            p.ln_fast = false;
        }
        errdefer p.layernorm.deinit(ctx);
        p.add_inplace = try ctx.createPipeline(s_add, 2, 4);
        errdefer p.add_inplace.deinit(ctx);
        p.gelu_inplace = try ctx.createPipeline(s_gelu, 1, 4);
        errdefer p.gelu_inplace.deinit(ctx);
        p.conv1d_f16 = try ctx.createPipeline(s_conv, 4, 24);
        errdefer p.conv1d_f16.deinit(ctx);
        if (ctx.subgroup_size == 32 or ctx.subgroup_size == 64) {
            var s_af = try attention.buildAttentionFast(gpa, ctx.subgroup_size);
            defer s_af.deinit(gpa);
            p.attention = try ctx.createPipeline(s_af.words, 4, 24);
        } else {
            const s_attn = try attention.buildAttention(gpa);
            defer gpa.free(s_attn);
            p.attention = try ctx.createPipeline(s_attn, 4, 24);
        }
        errdefer p.attention.deinit(ctx);
        p.enc_attention = null;
        if (ctx.matrices and ctx.subgroup_size == 32) {
            var s_acm = try attention.buildAttentionCoopMat(gpa);
            defer s_acm.deinit(gpa);
            p.enc_attention = try ctx.createPipeline(s_acm.words, 4, 24);
        }
        errdefer if (p.enc_attention) |*ea| ea.deinit(ctx);
        p.embed_pos_f16 = try ctx.createPipeline(s_emb, 3, 12);
        errdefer p.embed_pos_f16.deinit(ctx);
        p.copy_kv = try ctx.createPipeline(s_cp, 2, 8);
        return p;
    }

    pub fn deinit(self: *Pipelines, ctx: *rt.Context) void {
        self.linear_f16.deinit(ctx);
        self.gemm_f16.deinit(ctx);
        self.layernorm.deinit(ctx);
        self.add_inplace.deinit(ctx);
        self.gelu_inplace.deinit(ctx);
        self.conv1d_f16.deinit(ctx);
        self.attention.deinit(ctx);
        if (self.enc_attention) |*ea| ea.deinit(ctx);
        self.embed_pos_f16.deinit(ctx);
        self.copy_kv.deinit(ctx);
        self.* = undefined;
    }
};

pub const Model = struct {
    gpa: Allocator,
    ctx: rt.Context,
    pipes: Pipelines,
    file_meta: ggml.ModelFile,
    mel_plan: mel.Plan,

    // Encoder weights.
    conv1_w: rt.Buffer,
    conv1_b: rt.Buffer,
    conv2_w: rt.Buffer,
    conv2_b: rt.Buffer,
    enc_pos: rt.Buffer,
    enc_ln_w: rt.Buffer,
    enc_ln_b: rt.Buffer,
    enc_layers: []EncLayer,

    // Decoder weights.
    tok_emb: rt.Buffer,
    dec_pos: rt.Buffer,
    dec_ln_w: rt.Buffer,
    dec_ln_b: rt.Buffer,
    dec_layers: []DecLayer,

    // Scratch buffers (encoder + decoder).
    zero_bias: rt.Buffer,
    mel_buf: rt.Buffer,
    enc_c1: rt.Buffer,
    enc_x: rt.Buffer,
    enc_n: rt.Buffer,
    enc_q: rt.Buffer,
    enc_k: rt.Buffer,
    enc_v: rt.Buffer,
    enc_attn: rt.Buffer,
    enc_proj: rt.Buffer,
    enc_ff: rt.Buffer,

    dec_x: rt.Buffer,
    dec_n: rt.Buffer,
    dec_q: rt.Buffer,
    dec_k: rt.Buffer,
    dec_v: rt.Buffer,
    dec_attn: rt.Buffer,
    dec_proj: rt.Buffer,
    dec_ff: rt.Buffer,
    logits: rt.Buffer,

    pub fn load(gpa: Allocator, io: std.Io, path: []const u8, device_index: ?usize) !Model {
        const opened = try ggml.ModelFile.open(gpa, io, path);
        var meta = opened.model;
        errdefer meta.deinit();
        const file = opened.file;
        defer file.close(io);

        const hp = meta.hparams;
        try validateShape(hp);
        if (meta.mel_n_mel != hp.n_mels or meta.mel_n_fft != mel.N_BINS or
            meta.vocab.len > hp.n_vocab) return error.UnsupportedShape;

        var ctx = try rt.Context.initOpts(gpa, .{ .device_index = device_index, .matrices = true });
        errdefer ctx.deinit();

        var mel_plan = try mel.Plan.init(gpa);
        errdefer mel_plan.deinit(gpa);

        var pipes = try Pipelines.init(gpa, &ctx);
        errdefer pipes.deinit(&ctx);
        const d_audio: usize = @intCast(hp.n_audio_state);
        const t_enc: usize = @intCast(hp.n_audio_ctx); // 1500
        const n_enc: usize = @intCast(hp.n_audio_layer);
        const d_text: usize = @intCast(hp.n_text_state);
        const t_dec: usize = @intCast(hp.n_text_ctx); // 448
        const n_dec: usize = @intCast(hp.n_text_layer);
        const n_mels: usize = @intCast(hp.n_mels);
        const n_vocab: usize = @intCast(hp.n_vocab);
        const n_ff = d_audio * 4;

        const uploadTensor = struct {
            fn load(g: Allocator, io_h: std.Io, f: std.Io.File, m: *const ggml.ModelFile, c: *rt.Context, name: []const u8, ftype: i32, dims: []const usize) !rt.Buffer {
                const info = m.tensors.get(name) orelse return error.MissingTensor;
                // Convolution biases can be stored with a singleton time dimension.
                const shape = info.dims[0..info.n_dims];
                const column_bias = dims.len == 1 and shape.len == 2 and shape[0] == 1 and shape[1] == dims[0];
                if (info.ftype != ftype or (!column_bias and !std.mem.eql(usize, shape, dims))) return error.InvalidTensor;
                const bytes = try m.readTensorBytes(io_h, f, name);
                defer g.free(bytes);
                var buf = try c.createBuffer(bytes.len, false);
                errdefer buf.deinit(c);
                try buf.upload(c, bytes);
                return buf;
            }
        }.load;

        var name_buf: [128]u8 = undefined;
        const enc_layers = try gpa.alloc(EncLayer, n_enc);
        @memset(enc_layers, .{});
        errdefer {
            for (enc_layers) |*layer| layer.deinit(&ctx);
            gpa.free(enc_layers);
        }
        for (enc_layers, 0..) |*l, i| {
            l.attn_ln_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.attn_ln.weight", .{i}), 0, &.{d_audio});
            l.attn_ln_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.attn_ln.bias", .{i}), 0, &.{d_audio});
            l.q_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.attn.query.weight", .{i}), 1, &.{ d_audio, d_audio });
            l.q_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.attn.query.bias", .{i}), 0, &.{d_audio});
            l.k_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.attn.key.weight", .{i}), 1, &.{ d_audio, d_audio });
            l.v_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.attn.value.weight", .{i}), 1, &.{ d_audio, d_audio });
            l.v_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.attn.value.bias", .{i}), 0, &.{d_audio});
            l.o_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.attn.out.weight", .{i}), 1, &.{ d_audio, d_audio });
            l.o_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.attn.out.bias", .{i}), 0, &.{d_audio});
            l.mlp_ln_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.mlp_ln.weight", .{i}), 0, &.{d_audio});
            l.mlp_ln_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.mlp_ln.bias", .{i}), 0, &.{d_audio});
            l.mlp0_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.mlp.0.weight", .{i}), 1, &.{ d_audio, d_audio * 4 });
            l.mlp0_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.mlp.0.bias", .{i}), 0, &.{d_audio * 4});
            l.mlp2_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.mlp.2.weight", .{i}), 1, &.{ d_audio * 4, d_audio });
            l.mlp2_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "encoder.blocks.{d}.mlp.2.bias", .{i}), 0, &.{d_audio});
        }

        const dec_layers = try gpa.alloc(DecLayer, n_dec);
        @memset(dec_layers, .{});
        errdefer {
            for (dec_layers) |*layer| layer.deinit(&ctx);
            gpa.free(dec_layers);
        }
        for (dec_layers, 0..) |*l, i| {
            l.attn_ln_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.attn_ln.weight", .{i}), 0, &.{d_text});
            l.attn_ln_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.attn_ln.bias", .{i}), 0, &.{d_text});
            l.q_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.attn.query.weight", .{i}), 1, &.{ d_text, d_text });
            l.q_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.attn.query.bias", .{i}), 0, &.{d_text});
            l.k_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.attn.key.weight", .{i}), 1, &.{ d_text, d_text });
            l.v_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.attn.value.weight", .{i}), 1, &.{ d_text, d_text });
            l.v_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.attn.value.bias", .{i}), 0, &.{d_text});
            l.o_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.attn.out.weight", .{i}), 1, &.{ d_text, d_text });
            l.o_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.attn.out.bias", .{i}), 0, &.{d_text});
            l.cross_ln_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.cross_attn_ln.weight", .{i}), 0, &.{d_text});
            l.cross_ln_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.cross_attn_ln.bias", .{i}), 0, &.{d_text});
            l.cross_q_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.cross_attn.query.weight", .{i}), 1, &.{ d_text, d_text });
            l.cross_q_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.cross_attn.query.bias", .{i}), 0, &.{d_text});
            l.cross_k_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.cross_attn.key.weight", .{i}), 1, &.{ d_audio, d_text });
            l.cross_v_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.cross_attn.value.weight", .{i}), 1, &.{ d_audio, d_text });
            l.cross_v_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.cross_attn.value.bias", .{i}), 0, &.{d_text});
            l.cross_o_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.cross_attn.out.weight", .{i}), 1, &.{ d_text, d_text });
            l.cross_o_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.cross_attn.out.bias", .{i}), 0, &.{d_text});
            l.mlp_ln_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.mlp_ln.weight", .{i}), 0, &.{d_text});
            l.mlp_ln_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.mlp_ln.bias", .{i}), 0, &.{d_text});
            l.mlp0_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.mlp.0.weight", .{i}), 1, &.{ d_text, d_text * 4 });
            l.mlp0_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.mlp.0.bias", .{i}), 0, &.{d_text * 4});
            l.mlp2_w = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.mlp.2.weight", .{i}), 1, &.{ d_text * 4, d_text });
            l.mlp2_b = try uploadTensor(gpa, io, file, &meta, &ctx, try std.fmt.bufPrint(&name_buf, "decoder.blocks.{d}.mlp.2.bias", .{i}), 0, &.{d_text});
            l.self_k = try ctx.createBuffer(t_dec * d_text * 4, false);
            l.self_v = try ctx.createBuffer(t_dec * d_text * 4, false);
            l.cross_k = try ctx.createBuffer(t_enc * d_text * 4, false);
            l.cross_v = try ctx.createBuffer(t_enc * d_text * 4, false);
        }

        const zeros = try gpa.alloc(f32, @max(d_audio, d_text));
        defer gpa.free(zeros);
        @memset(zeros, 0);
        var zero_bias = try ctx.createBuffer(zeros.len * 4, false);
        errdefer zero_bias.deinit(&ctx);
        try zero_bias.upload(&ctx, std.mem.sliceAsBytes(zeros));

        var conv1_w = try uploadTensor(gpa, io, file, &meta, &ctx, "encoder.conv1.weight", 1, &.{ 3, n_mels, d_audio });
        errdefer conv1_w.deinit(&ctx);
        var conv1_b = try uploadTensor(gpa, io, file, &meta, &ctx, "encoder.conv1.bias", 0, &.{d_audio});
        errdefer conv1_b.deinit(&ctx);
        var conv2_w = try uploadTensor(gpa, io, file, &meta, &ctx, "encoder.conv2.weight", 1, &.{ 3, d_audio, d_audio });
        errdefer conv2_w.deinit(&ctx);
        var conv2_b = try uploadTensor(gpa, io, file, &meta, &ctx, "encoder.conv2.bias", 0, &.{d_audio});
        errdefer conv2_b.deinit(&ctx);
        var enc_pos = try uploadTensor(gpa, io, file, &meta, &ctx, "encoder.positional_embedding", 0, &.{ d_audio, t_enc });
        errdefer enc_pos.deinit(&ctx);
        var enc_ln_w = try uploadTensor(gpa, io, file, &meta, &ctx, "encoder.ln_post.weight", 0, &.{d_audio});
        errdefer enc_ln_w.deinit(&ctx);
        var enc_ln_b = try uploadTensor(gpa, io, file, &meta, &ctx, "encoder.ln_post.bias", 0, &.{d_audio});
        errdefer enc_ln_b.deinit(&ctx);
        var tok_emb = try uploadTensor(gpa, io, file, &meta, &ctx, "decoder.token_embedding.weight", 1, &.{ d_text, n_vocab });
        errdefer tok_emb.deinit(&ctx);
        var dec_pos = try uploadTensor(gpa, io, file, &meta, &ctx, "decoder.positional_embedding", 0, &.{ d_text, t_dec });
        errdefer dec_pos.deinit(&ctx);
        var dec_ln_w = try uploadTensor(gpa, io, file, &meta, &ctx, "decoder.ln.weight", 0, &.{d_text});
        errdefer dec_ln_w.deinit(&ctx);
        var dec_ln_b = try uploadTensor(gpa, io, file, &meta, &ctx, "decoder.ln.bias", 0, &.{d_text});
        errdefer dec_ln_b.deinit(&ctx);

        var mel_buf = try ctx.createBuffer(n_mels * mel.N_FRAMES * 4, false);
        errdefer mel_buf.deinit(&ctx);
        var enc_c1 = try ctx.createBuffer(mel.N_FRAMES * d_audio * 4, false);
        errdefer enc_c1.deinit(&ctx);
        var enc_x = try ctx.createBuffer(t_enc * d_audio * 4, false);
        errdefer enc_x.deinit(&ctx);
        var enc_n = try ctx.createBuffer(t_enc * d_audio * 4, false);
        errdefer enc_n.deinit(&ctx);
        var enc_q = try ctx.createBuffer(t_enc * d_audio * 4, false);
        errdefer enc_q.deinit(&ctx);
        var enc_k = try ctx.createBuffer(t_enc * d_audio * 4, false);
        errdefer enc_k.deinit(&ctx);
        var enc_v = try ctx.createBuffer(t_enc * d_audio * 4, false);
        errdefer enc_v.deinit(&ctx);
        var enc_attn = try ctx.createBuffer(t_enc * d_audio * 4, false);
        errdefer enc_attn.deinit(&ctx);
        var enc_proj = try ctx.createBuffer(t_enc * d_audio * 4, false);
        errdefer enc_proj.deinit(&ctx);
        var enc_ff = try ctx.createBuffer(t_enc * n_ff * 4, false);
        errdefer enc_ff.deinit(&ctx);
        var dec_x = try ctx.createBuffer(d_text * 4, false);
        errdefer dec_x.deinit(&ctx);
        var dec_n = try ctx.createBuffer(d_text * 4, false);
        errdefer dec_n.deinit(&ctx);
        var dec_q = try ctx.createBuffer(d_text * 4, false);
        errdefer dec_q.deinit(&ctx);
        var dec_k = try ctx.createBuffer(d_text * 4, false);
        errdefer dec_k.deinit(&ctx);
        var dec_v = try ctx.createBuffer(d_text * 4, false);
        errdefer dec_v.deinit(&ctx);
        var dec_attn = try ctx.createBuffer(d_text * 4, false);
        errdefer dec_attn.deinit(&ctx);
        var dec_proj = try ctx.createBuffer(d_text * 4, false);
        errdefer dec_proj.deinit(&ctx);
        var dec_ff = try ctx.createBuffer(d_text * 4 * 4, false);
        errdefer dec_ff.deinit(&ctx);
        var logits = try ctx.createBuffer(n_vocab * 4, true);
        errdefer logits.deinit(&ctx);

        return .{
            .gpa = gpa,
            .ctx = ctx,
            .pipes = pipes,
            .file_meta = meta,
            .mel_plan = mel_plan,
            .conv1_w = conv1_w,
            .conv1_b = conv1_b,
            .conv2_w = conv2_w,
            .conv2_b = conv2_b,
            .enc_pos = enc_pos,
            .enc_ln_w = enc_ln_w,
            .enc_ln_b = enc_ln_b,
            .enc_layers = enc_layers,
            .tok_emb = tok_emb,
            .dec_pos = dec_pos,
            .dec_ln_w = dec_ln_w,
            .dec_ln_b = dec_ln_b,
            .dec_layers = dec_layers,
            .zero_bias = zero_bias,
            .mel_buf = mel_buf,
            .enc_c1 = enc_c1,
            .enc_x = enc_x,
            .enc_n = enc_n,
            .enc_q = enc_q,
            .enc_k = enc_k,
            .enc_v = enc_v,
            .enc_attn = enc_attn,
            .enc_proj = enc_proj,
            .enc_ff = enc_ff,
            .dec_x = dec_x,
            .dec_n = dec_n,
            .dec_q = dec_q,
            .dec_k = dec_k,
            .dec_v = dec_v,
            .dec_attn = dec_attn,
            .dec_proj = dec_proj,
            .dec_ff = dec_ff,
            .logits = logits,
        };
    }

    pub fn deinit(self: *Model) void {
        self.conv1_w.deinit(&self.ctx);
        self.conv1_b.deinit(&self.ctx);
        self.conv2_w.deinit(&self.ctx);
        self.conv2_b.deinit(&self.ctx);
        self.enc_pos.deinit(&self.ctx);
        self.enc_ln_w.deinit(&self.ctx);
        self.enc_ln_b.deinit(&self.ctx);
        for (self.enc_layers) |*l| l.deinit(&self.ctx);
        self.gpa.free(self.enc_layers);

        self.tok_emb.deinit(&self.ctx);
        self.dec_pos.deinit(&self.ctx);
        self.dec_ln_w.deinit(&self.ctx);
        self.dec_ln_b.deinit(&self.ctx);
        for (self.dec_layers) |*l| l.deinit(&self.ctx);
        self.gpa.free(self.dec_layers);

        self.zero_bias.deinit(&self.ctx);
        self.mel_buf.deinit(&self.ctx);
        self.enc_c1.deinit(&self.ctx);
        self.enc_x.deinit(&self.ctx);
        self.enc_n.deinit(&self.ctx);
        self.enc_q.deinit(&self.ctx);
        self.enc_k.deinit(&self.ctx);
        self.enc_v.deinit(&self.ctx);
        self.enc_attn.deinit(&self.ctx);
        self.enc_proj.deinit(&self.ctx);
        self.enc_ff.deinit(&self.ctx);
        self.dec_x.deinit(&self.ctx);
        self.dec_n.deinit(&self.ctx);
        self.dec_q.deinit(&self.ctx);
        self.dec_k.deinit(&self.ctx);
        self.dec_v.deinit(&self.ctx);
        self.dec_attn.deinit(&self.ctx);
        self.dec_proj.deinit(&self.ctx);
        self.dec_ff.deinit(&self.ctx);
        self.logits.deinit(&self.ctx);

        self.pipes.deinit(&self.ctx);
        self.mel_plan.deinit(self.gpa);
        self.file_meta.deinit();
        self.ctx.deinit();
        self.* = undefined;
    }

    pub fn transcribe(self: *Model, pcm_16k: []const f32, opts: TranscribeOptions) ![]u8 {
        if (opts.max_tokens == 0) return self.gpa.alloc(u8, 0);
        const hp = self.file_meta.hparams;
        const d_audio: u32 = @intCast(hp.n_audio_state);
        const t_enc: u32 = @intCast(hp.n_audio_ctx);
        const n_head_enc: u32 = @intCast(hp.n_audio_head);
        const hd_enc: u32 = d_audio / n_head_enc;
        const d_text: u32 = @intCast(hp.n_text_state);
        const n_head_dec: u32 = @intCast(hp.n_text_head);
        const hd_dec: u32 = d_text / n_head_dec;
        const n_mels: u32 = @intCast(hp.n_mels);
        const n_vocab: u32 = @intCast(hp.n_vocab);
        const n_ff: u32 = d_audio * 4;
        const eps: f32 = 1.0e-5;
        const scale_enc: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd_enc)));
        const scale_dec: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd_dec)));

        // 1. Compute 128-bin log-Mel spectrogram and upload to GPU.
        const t_mel0 = if (opts.profile != null and opts.io != null) std.Io.Timestamp.now(opts.io.?, .awake) else null;
        const mel_data = try mel.computeWithPlan(self.gpa, &self.mel_plan, pcm_16k, self.file_meta.mel_filters, n_mels);
        defer self.gpa.free(mel_data);
        try self.mel_buf.upload(&self.ctx, std.mem.sliceAsBytes(mel_data));
        const t_mel1 = if (opts.profile != null and opts.io != null) std.Io.Timestamp.now(opts.io.?, .awake) else null;
        if (opts.profile) |pf| if (t_mel0) |a| {
            pf.mel_ms = @as(f64, @floatFromInt(a.durationTo(t_mel1.?).nanoseconds)) / 1e6;
        };

        // 2. Encoder forward pass (batched per stage to stay responsive).
        const ConvPc = extern struct { c_in: u32, c_out: u32, t_in: u32, t_out: u32, stride: u32, in_layout: u32 };
        const LinPc = extern struct { m: u32, n: u32, k: u32, has_bias: u32 };
        const LnPc = extern struct { rows: u32, d: u32, eps: f32 };
        const AttnPc = extern struct { q_len: u32, kv_len: u32, n_head: u32, hd: u32, causal: u32, scale: f32 };
        const EmbPc = extern struct { d: u32, tok: u32, pos: u32 };
        const CopyPc = extern struct { d: u32, pos: u32 };

        // Chunk encoder submissions so no single command buffer trips OS GPU
        // watchdogs (e.g. Windows WDDM TDR at ~2s) while still amortizing submits.
        const chunk: usize = 2;
        var batch_open = true;
        try self.ctx.beginBatch();
        const c1_pc: ConvPc = .{ .c_in = n_mels, .c_out = d_audio, .t_in = mel.N_FRAMES, .t_out = mel.N_FRAMES, .stride = 1, .in_layout = 0 };
        try self.ctx.dispatch(&self.pipes.conv1d_f16, &.{ &self.mel_buf, &self.conv1_w, &self.conv1_b, &self.enc_c1 }, std.mem.asBytes(&c1_pc), (d_audio + 63) / 64, mel.N_FRAMES, 1);
        const c2_pc: ConvPc = .{ .c_in = d_audio, .c_out = d_audio, .t_in = mel.N_FRAMES, .t_out = t_enc, .stride = 2, .in_layout = 1 };
        try self.ctx.dispatch(&self.pipes.conv1d_f16, &.{ &self.enc_c1, &self.conv2_w, &self.conv2_b, &self.enc_x }, std.mem.asBytes(&c2_pc), (d_audio + 63) / 64, t_enc, 1);
        const enc_elems: u32 = t_enc * d_audio;
        try self.ctx.dispatch(&self.pipes.add_inplace, &.{ &self.enc_x, &self.enc_pos }, std.mem.asBytes(&enc_elems), (enc_elems + 63) / 64, 1, 1);
        if (opts.profile != null and opts.io != null) {
            try self.ctx.endBatch();
            batch_open = false;
            const t_conv1 = std.Io.Timestamp.now(opts.io.?, .awake);
            opts.profile.?.conv_ms = @as(f64, @floatFromInt(t_mel1.?.durationTo(t_conv1).nanoseconds)) / 1e6;
            try self.ctx.beginBatch();
            batch_open = true;
        }
        const t_enc0 = if (opts.profile != null and opts.io != null) std.Io.Timestamp.now(opts.io.?, .awake) else null;

        for (self.enc_layers, 0..) |*l, li| {
            if (li > 0 and li % chunk == 0) {
                try self.ctx.endBatch();
                batch_open = false;
                if (opts.cancelled) |cf| if (cf.load(.acquire)) return error.Canceled;
                try self.ctx.beginBatch();
                batch_open = true;
            }
            const ln_pc: LnPc = .{ .rows = t_enc, .d = d_audio, .eps = eps };
            const ln_gx: u32 = if (self.pipes.ln_fast) t_enc else (t_enc + 63) / 64;
            try self.ctx.dispatch(&self.pipes.layernorm, &.{ &self.enc_x, &l.attn_ln_w, &l.attn_ln_b, &self.enc_n }, std.mem.asBytes(&ln_pc), ln_gx, 1, 1);
            const qkv_pc: LinPc = .{ .m = t_enc, .n = d_audio, .k = d_audio, .has_bias = 1 };
            const k_pc: LinPc = .{ .m = t_enc, .n = d_audio, .k = d_audio, .has_bias = 0 };
            const gt = self.pipes.gemm_tile;
            const gm = (t_enc + gt - 1) / gt;
            const gd = (d_audio + gt - 1) / gt;
            try self.ctx.dispatch(&self.pipes.gemm_f16, &.{ &self.enc_n, &l.q_w, &l.q_b, &self.enc_q }, std.mem.asBytes(&qkv_pc), gd, gm, 1);
            try self.ctx.dispatch(&self.pipes.gemm_f16, &.{ &self.enc_n, &l.k_w, &self.zero_bias, &self.enc_k }, std.mem.asBytes(&k_pc), gd, gm, 1);
            try self.ctx.dispatch(&self.pipes.gemm_f16, &.{ &self.enc_n, &l.v_w, &l.v_b, &self.enc_v }, std.mem.asBytes(&qkv_pc), gd, gm, 1);
            const attn_pc: AttnPc = .{ .q_len = t_enc, .kv_len = t_enc, .n_head = n_head_enc, .hd = hd_enc, .causal = 0, .scale = scale_enc };
            if (hd_enc == 64) {
                if (self.pipes.enc_attention) |*ea| {
                    try self.ctx.dispatch(ea, &.{ &self.enc_q, &self.enc_k, &self.enc_v, &self.enc_attn }, std.mem.asBytes(&attn_pc), (t_enc + 15) / 16, n_head_enc, 1);
                } else {
                    try self.ctx.dispatch(&self.pipes.attention, &.{ &self.enc_q, &self.enc_k, &self.enc_v, &self.enc_attn }, std.mem.asBytes(&attn_pc), t_enc, n_head_enc, 1);
                }
            } else {
                try self.ctx.dispatch(&self.pipes.attention, &.{ &self.enc_q, &self.enc_k, &self.enc_v, &self.enc_attn }, std.mem.asBytes(&attn_pc), t_enc, n_head_enc, 1);
            }
            try self.ctx.dispatch(&self.pipes.gemm_f16, &.{ &self.enc_attn, &l.o_w, &l.o_b, &self.enc_proj }, std.mem.asBytes(&qkv_pc), gd, gm, 1);
            try self.ctx.dispatch(&self.pipes.add_inplace, &.{ &self.enc_x, &self.enc_proj }, std.mem.asBytes(&enc_elems), (enc_elems + 63) / 64, 1, 1);

            try self.ctx.dispatch(&self.pipes.layernorm, &.{ &self.enc_x, &l.mlp_ln_w, &l.mlp_ln_b, &self.enc_n }, std.mem.asBytes(&ln_pc), ln_gx, 1, 1);
            const f0_pc: LinPc = .{ .m = t_enc, .n = n_ff, .k = d_audio, .has_bias = 1 };
            try self.ctx.dispatch(&self.pipes.gemm_f16, &.{ &self.enc_n, &l.mlp0_w, &l.mlp0_b, &self.enc_ff }, std.mem.asBytes(&f0_pc), (n_ff + gt - 1) / gt, gm, 1);
            const ff_elems: u32 = t_enc * n_ff;
            try self.ctx.dispatch(&self.pipes.gelu_inplace, &.{&self.enc_ff}, std.mem.asBytes(&ff_elems), (ff_elems + 63) / 64, 1, 1);
            const f2_pc: LinPc = .{ .m = t_enc, .n = d_audio, .k = n_ff, .has_bias = 1 };
            try self.ctx.dispatch(&self.pipes.gemm_f16, &.{ &self.enc_ff, &l.mlp2_w, &l.mlp2_b, &self.enc_proj }, std.mem.asBytes(&f2_pc), gd, gm, 1);
            try self.ctx.dispatch(&self.pipes.add_inplace, &.{ &self.enc_x, &self.enc_proj }, std.mem.asBytes(&enc_elems), (enc_elems + 63) / 64, 1, 1);
        }

        if (!batch_open) try self.ctx.beginBatch();
        const ln_post_pc: LnPc = .{ .rows = t_enc, .d = d_audio, .eps = eps };
        try self.ctx.dispatch(&self.pipes.layernorm, &.{ &self.enc_x, &self.enc_ln_w, &self.enc_ln_b, &self.enc_n }, std.mem.asBytes(&ln_post_pc), if (self.pipes.ln_fast) t_enc else (t_enc + 63) / 64, 1, 1);
        if (opts.profile != null and opts.io != null) {
            try self.ctx.endBatch();
            const t_enc1 = std.Io.Timestamp.now(opts.io.?, .awake);
            opts.profile.?.encoder_ms = @as(f64, @floatFromInt(t_enc0.?.durationTo(t_enc1).nanoseconds)) / 1e6;
            try self.ctx.beginBatch();
        }
        const t_ckv0 = if (opts.profile != null and opts.io != null) std.Io.Timestamp.now(opts.io.?, .awake) else null;
        // 3. Precompute cross-attention K and V for all decoder layers once.
        const ck_pc: LinPc = .{ .m = t_enc, .n = d_text, .k = d_audio, .has_bias = 0 };
        const cv_pc: LinPc = .{ .m = t_enc, .n = d_text, .k = d_audio, .has_bias = 1 };
        const gt_ckv = self.pipes.gemm_tile;
        for (self.dec_layers) |*l| {
            try self.ctx.dispatch(&self.pipes.gemm_f16, &.{ &self.enc_n, &l.cross_k_w, &self.zero_bias, &l.cross_k }, std.mem.asBytes(&ck_pc), (d_text + gt_ckv - 1) / gt_ckv, (t_enc + gt_ckv - 1) / gt_ckv, 1);
            try self.ctx.dispatch(&self.pipes.gemm_f16, &.{ &self.enc_n, &l.cross_v_w, &l.cross_v_b, &l.cross_v }, std.mem.asBytes(&cv_pc), (d_text + gt_ckv - 1) / gt_ckv, (t_enc + gt_ckv - 1) / gt_ckv, 1);
        }
        try self.ctx.endBatch();
        const t_ckv1 = if (opts.profile != null and opts.io != null) std.Io.Timestamp.now(opts.io.?, .awake) else null;
        if (opts.profile) |pf| if (t_ckv0) |a| {
            pf.cross_kv_ms = @as(f64, @floatFromInt(a.durationTo(t_ckv1.?).nanoseconds)) / 1e6;
        };

        // 4. Build initial decoder prompt tokens.
        const sp = self.file_meta.special;
        var prompt_toks: std.ArrayList(u32) = .empty;
        defer prompt_toks.deinit(self.gpa);
        if (opts.prompt.len > 0) {
            const ptoks = try self.file_meta.encodePrompt(self.gpa, opts.prompt);
            defer self.gpa.free(ptoks);
            if (ptoks.len > 0) {
                try prompt_toks.append(self.gpa, sp.sot_prev);
                try prompt_toks.appendSlice(self.gpa, ptoks);
            }
        }
        try prompt_toks.appendSlice(self.gpa, &.{ sp.sot, sp.en, sp.transcribe, sp.notimestamps });

        // 5. Decode token-by-token (prefill prompt, then greedy generation).
        var emitted: std.ArrayList(u32) = .empty;
        defer emitted.deinit(self.gpa);
        const logits_host = try self.gpa.alloc(f32, n_vocab);
        defer self.gpa.free(logits_host);

        var pos: u32 = 0;
        const max_pos: u32 = @intCast(hp.n_text_ctx);
        if (prompt_toks.items.len > max_pos) return error.PromptTooLong;
        const max_gen = @min(opts.max_tokens, max_pos - prompt_toks.items.len + 1);

        const t_dec0 = if (opts.profile != null and opts.io != null) std.Io.Timestamp.now(opts.io.?, .awake) else null;
        var next_tok: u32 = 0;
        const total_steps = prompt_toks.items.len + max_gen - 1;
        for (0..total_steps) |step| {
            if (opts.cancelled) |cf| if (cf.load(.acquire)) return error.Canceled;
            if (pos >= max_pos) break;
            const tok: u32 = if (step < prompt_toks.items.len) prompt_toks.items[step] else next_tok;

            try self.ctx.beginBatch();
            const epc: EmbPc = .{ .d = d_text, .tok = tok, .pos = pos };
            try self.ctx.dispatch(&self.pipes.embed_pos_f16, &.{ &self.tok_emb, &self.dec_pos, &self.dec_x }, std.mem.asBytes(&epc), (d_text + 63) / 64, 1, 1);

            const kv_len = pos + 1;
            const ln1: LnPc = .{ .rows = 1, .d = d_text, .eps = eps };
            const l1: LinPc = .{ .m = 1, .n = d_text, .k = d_text, .has_bias = 1 };
            const l1_nb: LinPc = .{ .m = 1, .n = d_text, .k = d_text, .has_bias = 0 };
            const cpc: CopyPc = .{ .d = d_text, .pos = pos };
            const ff_d: u32 = d_text * 4;
            const lf0: LinPc = .{ .m = 1, .n = ff_d, .k = d_text, .has_bias = 1 };
            const lf2: LinPc = .{ .m = 1, .n = d_text, .k = ff_d, .has_bias = 1 };

            for (self.dec_layers) |*l| {
                // Self-attention.
                try self.ctx.dispatch(&self.pipes.layernorm, &.{ &self.dec_x, &l.attn_ln_w, &l.attn_ln_b, &self.dec_n }, std.mem.asBytes(&ln1), 1, 1, 1);
                try self.ctx.dispatch(&self.pipes.linear_f16, &.{ &self.dec_n, &l.q_w, &l.q_b, &self.dec_q }, std.mem.asBytes(&l1), (d_text + 63) / 64, 1, 1);
                try self.ctx.dispatch(&self.pipes.linear_f16, &.{ &self.dec_n, &l.k_w, &self.zero_bias, &self.dec_k }, std.mem.asBytes(&l1_nb), (d_text + 63) / 64, 1, 1);
                try self.ctx.dispatch(&self.pipes.linear_f16, &.{ &self.dec_n, &l.v_w, &l.v_b, &self.dec_v }, std.mem.asBytes(&l1), (d_text + 63) / 64, 1, 1);
                try self.ctx.dispatch(&self.pipes.copy_kv, &.{ &self.dec_k, &l.self_k }, std.mem.asBytes(&cpc), (d_text + 63) / 64, 1, 1);
                try self.ctx.dispatch(&self.pipes.copy_kv, &.{ &self.dec_v, &l.self_v }, std.mem.asBytes(&cpc), (d_text + 63) / 64, 1, 1);
                const sa: AttnPc = .{ .q_len = 1, .kv_len = kv_len, .n_head = n_head_dec, .hd = hd_dec, .causal = 0, .scale = scale_dec };
                try self.ctx.dispatch(&self.pipes.attention, &.{ &self.dec_q, &l.self_k, &l.self_v, &self.dec_attn }, std.mem.asBytes(&sa), 1, n_head_dec, 1);
                try self.ctx.dispatch(&self.pipes.linear_f16, &.{ &self.dec_attn, &l.o_w, &l.o_b, &self.dec_proj }, std.mem.asBytes(&l1), (d_text + 63) / 64, 1, 1);
                try self.ctx.dispatch(&self.pipes.add_inplace, &.{ &self.dec_x, &self.dec_proj }, std.mem.asBytes(&d_text), (d_text + 63) / 64, 1, 1);

                // Cross-attention.
                try self.ctx.dispatch(&self.pipes.layernorm, &.{ &self.dec_x, &l.cross_ln_w, &l.cross_ln_b, &self.dec_n }, std.mem.asBytes(&ln1), 1, 1, 1);
                try self.ctx.dispatch(&self.pipes.linear_f16, &.{ &self.dec_n, &l.cross_q_w, &l.cross_q_b, &self.dec_q }, std.mem.asBytes(&l1), (d_text + 63) / 64, 1, 1);
                const ca: AttnPc = .{ .q_len = 1, .kv_len = t_enc, .n_head = n_head_dec, .hd = hd_dec, .causal = 0, .scale = scale_dec };
                try self.ctx.dispatch(&self.pipes.attention, &.{ &self.dec_q, &l.cross_k, &l.cross_v, &self.dec_attn }, std.mem.asBytes(&ca), 1, n_head_dec, 1);
                try self.ctx.dispatch(&self.pipes.linear_f16, &.{ &self.dec_attn, &l.cross_o_w, &l.cross_o_b, &self.dec_proj }, std.mem.asBytes(&l1), (d_text + 63) / 64, 1, 1);
                try self.ctx.dispatch(&self.pipes.add_inplace, &.{ &self.dec_x, &self.dec_proj }, std.mem.asBytes(&d_text), (d_text + 63) / 64, 1, 1);

                // MLP.
                try self.ctx.dispatch(&self.pipes.layernorm, &.{ &self.dec_x, &l.mlp_ln_w, &l.mlp_ln_b, &self.dec_n }, std.mem.asBytes(&ln1), 1, 1, 1);
                try self.ctx.dispatch(&self.pipes.linear_f16, &.{ &self.dec_n, &l.mlp0_w, &l.mlp0_b, &self.dec_ff }, std.mem.asBytes(&lf0), (ff_d + 63) / 64, 1, 1);
                try self.ctx.dispatch(&self.pipes.gelu_inplace, &.{&self.dec_ff}, std.mem.asBytes(&ff_d), (ff_d + 63) / 64, 1, 1);
                try self.ctx.dispatch(&self.pipes.linear_f16, &.{ &self.dec_ff, &l.mlp2_w, &l.mlp2_b, &self.dec_proj }, std.mem.asBytes(&lf2), (d_text + 63) / 64, 1, 1);
                try self.ctx.dispatch(&self.pipes.add_inplace, &.{ &self.dec_x, &self.dec_proj }, std.mem.asBytes(&d_text), (d_text + 63) / 64, 1, 1);
            }

            if (step + 1 >= prompt_toks.items.len) {
                try self.ctx.dispatch(&self.pipes.layernorm, &.{ &self.dec_x, &self.dec_ln_w, &self.dec_ln_b, &self.dec_n }, std.mem.asBytes(&ln1), 1, 1, 1);
                const lm_pc: LinPc = .{ .m = 1, .n = n_vocab, .k = d_text, .has_bias = 0 };
                try self.ctx.dispatch(&self.pipes.linear_f16, &.{ &self.dec_n, &self.tok_emb, &self.zero_bias, &self.logits }, std.mem.asBytes(&lm_pc), (n_vocab + 63) / 64, 1, 1);
            }
            try self.ctx.endBatch();
            pos += 1;

            if (step + 1 < prompt_toks.items.len) continue;

            try self.logits.download(&self.ctx, std.mem.sliceAsBytes(logits_host));
            // Suppress non-text control tokens except EOT.
            const best_id = try @import("../numeric.zig").bestLogit(logits_host, sp.eot + 1);
            if (best_id == sp.eot) break;
            try emitted.append(self.gpa, best_id);
            next_tok = best_id;

            // Repetition guard: stop if last 6 tokens are identical.
            if (emitted.items.len >= 6) {
                const tail = emitted.items[emitted.items.len - 6 ..];
                var all_eq = true;
                for (tail[1..]) |t| if (t != tail[0]) {
                    all_eq = false;
                    break;
                };
                if (all_eq) break;
            }
        }

        if (opts.profile) |pf| if (t_dec0) |a| {
            const t_dec1 = std.Io.Timestamp.now(opts.io.?, .awake);
            pf.decoder_ms = @as(f64, @floatFromInt(a.durationTo(t_dec1).nanoseconds)) / 1e6;
            pf.tokens = emitted.items.len;
        };
        return self.file_meta.decodeTokens(self.gpa, emitted.items);
    }
};

fn validateShape(hp: ggml.HParams) !void {
    if (hp.n_audio_ctx != mel.N_FRAMES / 2 or hp.n_text_ctx < 4 or hp.n_mels <= 0 or
        hp.n_mels > 65535 or hp.n_audio_layer <= 0 or hp.n_text_layer <= 0 or
        hp.n_audio_layer > 65535 or hp.n_text_layer > 65535 or
        hp.n_vocab <= ggml.SpecialTokens.fromVocab(hp.n_vocab).notimestamps or
        hp.n_vocab > 65535 * 64) return error.UnsupportedShape;
    for ([_]i32{ hp.n_audio_state, hp.n_text_state }, [_]i32{ hp.n_audio_head, hp.n_text_head }) |d, heads| {
        if (d <= 0 or d > 16384 or heads <= 0 or @mod(d, heads) != 0 or @divExact(d, heads) > 64)
            return error.UnsupportedHeadDim;
        try dense_f16.validateK(@intCast(d));
    }
    if (@as(i64, hp.n_text_state) * @max(hp.n_vocab, hp.n_text_ctx) > std.math.maxInt(u32)) return error.UnsupportedShape;
}

test "zero token limit returns empty text without touching the device" {
    var model: Model = undefined;
    model.gpa = std.testing.allocator;
    const text = try model.transcribe(&.{}, .{ .max_tokens = 0 });
    defer model.gpa.free(text);
    try std.testing.expectEqual(0, text.len);
}

test "encoder and decoder enforce attention, frame and packing dimensions" {
    const good = ggml.HParams{ .n_vocab = 51866, .n_audio_ctx = 1500, .n_audio_state = 384, .n_audio_head = 6, .n_audio_layer = 4, .n_text_ctx = 448, .n_text_state = 384, .n_text_head = 6, .n_text_layer = 4, .n_mels = 80, .ftype = 1 };
    try validateShape(good);
    var hp = good;
    hp.n_audio_head = 0;
    try std.testing.expectError(error.UnsupportedHeadDim, validateShape(hp));
    hp = good;
    hp.n_text_head = 5;
    try std.testing.expectError(error.UnsupportedHeadDim, validateShape(hp));
    hp = good;
    hp.n_audio_ctx = 1499;
    try std.testing.expectError(error.UnsupportedShape, validateShape(hp));
    hp = good;
    hp.n_audio_head = 7;
    hp.n_audio_state = 385;
    try std.testing.expectError(error.InvalidK, validateShape(hp));
}
