# spindle

Pure-Zig `0.17.1`, **Windows-first Vulkan Compute `TP=2`** local LLM inference engine built specifically for our two benchmarked local models on `geryon` (`2x AMD Radeon RX 7600 XT`, `32 GiB` VRAM):

1. **`Muse-Glimmer-1.5-30B-Uncensored-RCO`** (`muse-glimmer`, `IQ3_S_RCO`, `9.91 GiB`, dense 27.85B) — AppSec triage & `BaaRai/ARTEX` driver.
2. **`SC117/Qwen4-35B-A3B-abliterated`** (`qwen4exp`, `UD-Q3_K_XL`, `28.75 GiB`, 256-expert MoE / 8 active) — PR-diff review & Suite A precision.

Zero C/C++ dependencies, zero Vulkan SDK required at build or runtime (dynamic `vulkan-1.dll` / `libvulkan.so.1` loader).

## Current Status (Slice 0 Foundation)
- Bounded, zero-heap GGUF v3 header parser (`src/gguf.zig`) covering all GGML quant types used by both target models.
- Exact `MuseGlimmerSpec` / `Qwen4ExpSpec` extractors, KV-cache VRAM math, and `TP=2` shard planner (`src/model_spec.zig`).
- Exact `extern struct` GGML quant block layouts (`Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) + `@Vector(8, f32)` SIMD CPU reference dot kernels (`src/quant.zig`).
- Zero-SDK dynamic Vulkan 1.2 loader (`src/vk/loader.zig`) probing discrete GPUs, VRAM MiB, subgroup size, `VK_KHR_cooperative_matrix`, `VK_KHR_shader_float16_int8`, and `VK_KHR_shader_integer_dot_product`.
- CLI (`src/main.zig`):
  - `spindle devices` — enumerate live Vulkan compute GPUs and capabilities.
  - `spindle inspect <path.gguf>` — inspect GGUF v3 header, quant histogram, `TP=2` VRAM split, and 64K FP16 KV budget without loading weights.

## Build & Verify (Zig 0.17.1)
```powershell
zig build test --summary all
zig build -Doptimize=ReleaseFast
.\zig-out\bin\spindle.exe devices
.\zig-out\bin\spindle.exe inspect E:\secscan\models\Muse-Glimmer-1.5-30B-Uncensored-RCO-10650M-IQ3_S_RCO.gguf
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for verified model specs, baselines to beat, and `inkling-zig` design carryover.
