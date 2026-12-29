pub const shaders = @import("shaders.zig");
pub const compare = @import("numeric.zig").compare;
pub const format = struct {
    pub const gguf = @import("format/gguf.zig");
    pub const ggml_asr = @import("format/ggml_asr.zig");
    pub const quant = @import("format/quant.zig");
    pub const quant_tables = @import("format/quant_tables.zig");
};
pub const text = struct {
    pub const bpe = @import("text/bpe.zig");
    pub const unicode_class = @import("text/unicode_class.zig");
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
pub const kernels = struct {
    pub const dense_f16 = @import("kernels/dense_f16.zig");
    pub const kquant = @import("kernels/kquant.zig");
    pub const norm = @import("kernels/norm.zig");
    pub const elementwise = @import("kernels/elementwise.zig");
    pub const attention = @import("kernels/attention.zig");
    pub const deltanet = @import("kernels/deltanet.zig");
};
pub const models = struct {
    pub const spec = @import("models/spec.zig");
    pub const encdec_asr = @import("models/encdec_asr.zig");
    pub const deltanet_gqa = @import("models/deltanet_gqa.zig");
};

test {
    _ = shaders;
    _ = @import("numeric.zig");
    _ = format.gguf;
    _ = format.ggml_asr;
    _ = format.quant;
    _ = text.bpe;
    _ = text.unicode_class;
    _ = audio.log_mel;
    _ = vk.loader;
    _ = vk.runtime;
    _ = vk.sl;
    _ = vk.spv;
    _ = vk.tp;
    _ = kernels.dense_f16;
    _ = kernels.kquant;
    _ = kernels.norm;
    _ = kernels.elementwise;
    _ = kernels.attention;
    _ = kernels.deltanet;
    _ = models.spec;
    _ = models.encdec_asr;
    _ = models.deltanet_gqa;
}
