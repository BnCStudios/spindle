pub const gguf = @import("gguf.zig");
pub const model_spec = @import("model_spec.zig");
pub const quant = @import("quant.zig");
pub const vk = struct {
    pub const loader = @import("vk/loader.zig");
    pub const spv = @import("vk/spv.zig");
    pub const runtime = @import("vk/runtime.zig");
};
pub const whisper = struct {
    pub const ggml = @import("whisper/ggml.zig");
    pub const mel = @import("whisper/mel.zig");
    pub const kernels = @import("whisper/kernels.zig");
    pub const model = @import("whisper/model.zig");
};
pub const qwen35 = struct {
    pub const kernels = @import("qwen35/kernels.zig");
    pub const tokenizer = @import("qwen35/tokenizer.zig");
    pub const model = @import("qwen35/model.zig");
};

test {
    _ = gguf;
    _ = model_spec;
    _ = quant;
    _ = vk.loader;
    _ = vk.spv;
    _ = vk.runtime;
    _ = whisper.ggml;
    _ = whisper.mel;
    _ = whisper.kernels;
    _ = whisper.model;
    _ = qwen35.kernels;
    _ = qwen35.tokenizer;
    _ = qwen35.model;
}
