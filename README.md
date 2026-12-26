# spindle

Windows-first local inference in pure Zig `0.17.1`. The compute runtime targets **Vulkan 1.2 with SPIR-V 1.5**. It loads `vulkan-1.dll` or `libvulkan.so.1` dynamically and builds shaders in memory. No C/C++ dependencies or Vulkan SDK are required.

## Source layout

- `src/format/` parses GGUF v3 headers and GGML speech model files and provides quantized block layouts and CPU reference kernels.
- `src/text/bpe.zig` loads byte-level BPE from GGUF. `src/audio/log_mel.zig` extracts log-Mel features from 16 kHz mono audio.
- `src/vk/` probes devices, manages compute resources and emits SPIR-V.
- `src/kernels/` groups FP16, K-quant, normalization, elementwise, attention and DeltaNet shaders by operation.
- `src/models/` contains architecture metadata and TP=2 planning in `spec.zig`, encoder-decoder ASR in `encdec_asr.zig` and hybrid text generation in `deltanet_gqa.zig`.
- `src/root.zig` exports these six namespaces. `src/main.zig` implements the CLI.

## Build and verify

```powershell
zig build test --summary all
zig build -Doptimize=ReleaseFast
.\zig-out\bin\spindle.exe devices
.\zig-out\bin\spindle.exe gpu-test
.\zig-out\bin\spindle.exe inspect model.gguf
.\zig-out\bin\spindle.exe transcribe speech.bin audio.wav
.\zig-out\bin\spindle.exe edit text.gguf "um please send the notes"
```

`inspect` reports quantization, the TP=2 weight split and the 64K FP16 KV budget for dense sliding-window models without loading weights. `transcribe` expects mono 16-bit PCM WAV at 16 kHz. Inference and `gpu-test` need a Vulkan compute device.

See [Architecture and reference baselines](docs/ARCHITECTURE.md) for model specifications, hardware measurements and the roadmap.
