# Spindle Architecture & Reference Baselines

## Runtime and source layout

The compute target is **Vulkan 1.2 with SPIR-V 1.5**. The loader, runtime and in-memory shader emitter live in `src/vk/`. The library entry point `src/root.zig` exports each source directory as a namespace. The CLI lives in `src/main.zig`.

- `src/format/ggml_asr.zig` reads the speech model and its filterbank. `src/audio/log_mel.zig` computes features for `src/models/encdec_asr.zig`.
- `src/format/gguf.zig` parses the header. `src/models/spec.zig` interprets architecture metadata and plans TP=2 sharding. `src/text/bpe.zig` loads vocabulary and merges for `src/models/deltanet_gqa.zig`.
- Each model assembles its Vulkan pipelines from `src/kernels/`. Dense FP16 and quantized matrix operations live in `dense_f16.zig` and `kquant.zig`. The other builders live in `norm.zig`, `elementwise.zig`, `attention.zig` and `deltanet.zig`. CPU quantization references live in `src/format/quant.zig`.

## Target Hardware (`geryon` — Windows)
- `2x AMD Radeon RX 7600 XT` (`gfx1102`, 32 CUs, `16,368 MiB` each, `288 GB/s`/GPU = `576 GB/s` aggregate)
- Vulkan driver exposes: `KHR_coopmat`, `fp16`, `bf16`, `int dot`, `warp size: 64`, `shared memory: 32,768 B`
- Cross-GPU measurements from prior Linux ROCm VM 114 (`inkling-zig`, identical hardware):
  - GPU 0 streaming read: `279.7 GB/s` (`97.1%` spec), H2D pinned PCIe: `13.2 GB/s`
  - GPU 1 streaming read: `280.3 GB/s` (`97.3%` spec), H2D pinned PCIe: `6.8 GB/s`
  - `canAccessPeer = 0`, host-staged GPU0 <-> GPU1 bandwidth: `4.57 GB/s`

## Verified Reference Baselines (`llama.cpp b13696` Vulkan on `geryon`)
| Model & Quant | Size / Params | `fa` | `pp512` (t/s) | `pp4096` (t/s) | `pp16384` (t/s) | `tg128` (t/s) |
| --- | --- | --- | --- | --- | --- | --- |
| `Muse-Glimmer-1.5-30B-Uncensored-RCO` (`IQ3_S_RCO`) | `9.91 GiB` / `27.85 B` | `0` | `256.96` | **`378.85`** | **`352.07`** | **`16.45`** |
| `Muse-Glimmer-1.5-30B-Uncensored-RCO` (`IQ3_S_RCO`) | `9.91 GiB` / `27.85 B` | `1` | `254.27` | `366.38` | `328.12` | `16.38` |
| `SC117/Qwen4-35B-A3B-abliterated` (`UD-Q3_K_XL`) | `28.75 GiB` / `56.38 B` | `0` | `28.77` | `27.37` | — | `6.56` |
| `SC117/Qwen4-35B-A3B-abliterated` (`UD-Q3_K_XL`) | `28.75 GiB` / `56.38 B` | `1` | **`32.51`** | **`44.33`** | — | **`12.12`** |

### ARTEX End-to-End Baseline (Task 4, `1500s` cap, `Muse-Glimmer` `64k` / `q8_0`)
- Wall clock: `1,614 s`, `580,472` input (`434,699` cached) / `7,812` output tokens
- Cold prefill: `245–301 tok/s` (`78–95s` per 24k planner prompt); decode: `13.9–15.0 tok/s`
- **#1 bottleneck:** 2x planner heartbeats consumed `~13 min` due to cold 24k prefills and multi-slot KV thrashing.

## Exact Model Architectures (GGUF v3 Headers)

### Phase 1: `muse-glimmer` (`Muse-Glimmer-1.5-30B-Uncensored-RCO`, 731 tensors)
- `block_count = 52`, `n_embd = 6656`, `n_ff = 19968`, `n_head = 32`, `n_head_kv = 2`, `head_dim = 128`
- `rope.freq_base = 500000.0`, `rms_eps = 1e-5`, `logit_scale = 0.19611613`, `final_logit_softcapping = 20.0`
- SWA pattern: `[True, True, True, False] × 13` → `39` SWA layers (`W = 2048`) + `13` global layers
- **64K FP16 KV cache:**
  - Global: `13 × 2 × 2 × 128 × 2 B × 65,536 = 832 MiB`
  - SWA ring: `39 × 2 × 2 × 128 × 2 B × 2,048 = 78 MiB`
  - **Total: `910 MiB`** — fits multiple pinned 64K prefix slots in VRAM with zero eviction!
- Quant types: `F32`, `Q2_K`, `Q4_K`, `Q5_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`

### Phase 2: `qwen4exp` (`SC117/Qwen4-35B-A3B-abliterated`, 2 shards, 912 tensors)
- `block_count = 41` (`31` Gated DeltaNet SSM + `10` full-attention w/ sparse top-2048 indexer & 4× KV compress)
- `n_embd = 2048`, `n_head = 16`, `n_head_kv = 2`, `head_dim = 256`, `rope_dim = 64`, `rope.freq_base = 10,000,000`
- `expert_count = 256`, `expert_used_count = 8`, `expert_ff = 512`, `shared_ff = 512`
- `hyper_connection`: `count = 4`, `low_rank = 256`; `PLE`: `ngram = 3`, `heads = 8`, `dim = 128`
- Quant types: `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q6_K`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`

## Lessons Carried Forward from `William-BnCRocks/inkling-zig`
- **Keep:**
  1. True `TP=2` sharding (`560 GB/s` aggregate) with persistent host-mapped pinned spin-barrier all-reduce.
  2. Lossless FP16 pinned prefix KV slots (`3K` system/tool prefix + `2K` tail) — eliminates ARTEX planner thrashing.
  3. Batched prefill with cooperative matrix (`KHR_coopmat`) tiled FlashPrefill.
  4. AoS GGML block layouts directly on GPU (`98.9%` of VRAM BW).
  5. Pure-Zig `sluice-server` patterns (offset-based HTTP spans, SSE `: keepalive` comments during long prefills, pure-Zig GGUF BPE tokenizer).
- **Avoid (proven regressions in `inkling-zig`):**
  1. 4-bit KV quantization (corrupted attention `>8K` → repetition loops).
  2. LDS caching in bandwidth-bound GEMV (hurt occupancy).
  3. SoA weight repacking (no gain over AoS).

## Milestone Roadmap
- **Slice 0:** Repo, GGUF v3 parser, `models.spec`, quant block layouts + SIMD CPU reference, dynamic Vulkan 1.2 device probe, CLI (`devices`, `inspect`).
- **Slice 1:** Vulkan compute runtime (buffers, pinned host staging, command pools, SPIR-V pipeline dispatch, `TP=2` host-mapped all-reduce microbench on `geryon`).
- **Slice 2:** `Muse-Glimmer` (`IQ3_S`/`IQ2_*`/`IQ4_XS`/`Q*_K`) GPU kernels + pinned multi-slot FP16 KV cache + single-token & batched prefill parity vs `llama.cpp`.
- **Slice 3:** Pure-Zig OpenAI HTTP/SSE server (`sluice` + GGUF BPE tokenizer + tool-call template) + re-run ARTEX Task 4 baseline to measure end-to-end speedup.
- **Slice 4:** `Qwen4-35B-A3B` (`qwen4exp`) Gated DeltaNet + MoE `TP=2` sharded kernels + hyper-connections + sparse indexer.
