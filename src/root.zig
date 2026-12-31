pub const shaders = @import("shaders.zig");
pub const compare = @import("numeric.zig").compare;
pub const expert_placement = models.expert_placement;
pub const format = struct {
    pub const gguf = @import("format/gguf.zig");
    pub const ggml_asr = @import("format/ggml_asr.zig");
    pub const quant = @import("format/quant.zig");
    pub const quant_pack = @import("format/quant_pack.zig");
    pub const quant_tables = @import("format/quant_tables.zig");
    pub const shards = @import("format/shards.zig");
};
pub const text = struct {
    pub const bpe = @import("text/bpe.zig");
    pub const sampler = @import("text/sampler.zig");
    pub const unicode_class = @import("text/unicode_class.zig");
};
pub const server = struct {
    pub const chat = @import("server/chat.zig");
    pub const http = @import("server/server.zig");
    pub const wire = @import("server/wire.zig");
    pub const responses = @import("server/responses.zig");
    pub const anthropic = @import("server/anthropic.zig");
    pub const ollama = @import("server/ollama.zig");
};
pub const audio = struct {
    pub const log_mel = @import("audio/log_mel.zig");
};
pub const vk = struct {
    pub const loader = @import("vk/loader.zig");
    pub const runtime = @import("vk/runtime.zig");
    pub const sl = @import("vk/sl.zig");
    pub const spv = @import("vk/spv.zig");
    pub const tp = @import("vk/tp.zig");
};
pub const hip = struct {
    pub const loader = @import("hip/loader.zig");
    pub const runtime = @import("hip/runtime.zig");
};
pub const kernels = struct {
    pub const dense_f16 = @import("kernels/dense_f16.zig");
    pub const kquant = @import("kernels/kquant.zig");
    pub const norm = @import("kernels/norm.zig");
    pub const elementwise = @import("kernels/elementwise.zig");
    pub const attention = @import("kernels/attention.zig");
    pub const deltanet = @import("kernels/deltanet.zig");
    pub const deltanet_batch = @import("kernels/deltanet_batch.zig");
    pub const batch_rows = @import("kernels/batch_rows.zig");
    pub const hyper_conn = @import("kernels/hyper_conn.zig");
    pub const moe = @import("kernels/moe.zig");
    pub const draft_head = @import("kernels/draft_head.zig");
    pub const ngram_gate = @import("kernels/ngram_gate.zig");
    pub const sparse_attn = @import("kernels/sparse_attn.zig");
    pub const window_attn = @import("kernels/window_attn.zig");
    pub const packed_matmul = @import("kernels/packed_matmul.zig");
    pub const tile_matmul = @import("kernels/tile_matmul.zig");
};
pub const models = struct {
    pub const spec = @import("models/spec.zig");
    pub const expert_placement = @import("models/expert_placement.zig");
    pub const encdec_asr = @import("models/encdec_asr.zig");
    pub const dense_swa = @import("models/dense_swa.zig");
    pub const deltanet_gqa = @import("models/deltanet_gqa.zig");
    pub const deltanet_moe = @import("models/deltanet_moe.zig");
    pub const guess_policy = @import("models/guess_policy.zig");
    pub const prefix_cache = @import("models/prefix_cache.zig");
};

test {
    _ = shaders;
    _ = @import("numeric.zig");
    _ = format.gguf;
    _ = format.ggml_asr;
    _ = format.quant;
    _ = format.quant_pack;
    _ = format.shards;
    _ = text.bpe;
    _ = text.sampler;
    _ = text.unicode_class;
    _ = server.chat;
    _ = server.http;
    _ = server.wire;
    _ = server.responses;
    _ = server.anthropic;
    _ = server.ollama;
    _ = audio.log_mel;
    _ = vk.loader;
    _ = vk.runtime;
    _ = vk.sl;
    _ = vk.spv;
    _ = vk.tp;
    _ = hip.loader;
    _ = hip.runtime;
    _ = kernels.dense_f16;
    _ = kernels.kquant;
    _ = kernels.norm;
    _ = kernels.elementwise;
    _ = kernels.attention;
    _ = kernels.deltanet;
    _ = kernels.deltanet_batch;
    _ = kernels.batch_rows;
    _ = kernels.draft_head;
    _ = kernels.hyper_conn;
    _ = kernels.moe;
    _ = kernels.ngram_gate;
    _ = kernels.sparse_attn;
    _ = kernels.window_attn;
    _ = kernels.packed_matmul;
    _ = kernels.tile_matmul;
    _ = models.spec;
    _ = models.expert_placement;
    _ = models.encdec_asr;
    _ = models.dense_swa;
    _ = models.deltanet_gqa;
    _ = models.deltanet_moe;
    _ = models.guess_policy;
    _ = models.prefix_cache;
}
