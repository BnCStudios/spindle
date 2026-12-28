# spindle

Windows-first local inference in pure Zig `0.17.1`. The compute runtime targets **Vulkan 1.2 with SPIR-V 1.5**. It loads `vulkan-1.dll` or `libvulkan.so.1` dynamically and builds shaders in memory. Linux uses the system libc for dynamic loading. No Vulkan SDK is required.

## Source layout

- `src/format/` parses GGUF v3 headers and GGML speech model files and provides quantized block layouts and CPU reference kernels.
- `src/text/bpe.zig` loads byte-level BPE from GGUF. `src/audio/log_mel.zig` extracts log-Mel features from 16 kHz mono audio.
- `src/vk/` probes devices, manages compute resources and emits SPIR-V.
- `src/kernels/` groups FP16, K-quant, normalization, elementwise, attention and DeltaNet shaders by operation.
- `src/models/` contains architecture metadata and TP=2 planning in `spec.zig`, encoder-decoder ASR in `encdec_asr.zig` and hybrid text generation in `deltanet_gqa.zig`.
- `src/root.zig` exports these six namespaces. `src/main.zig` implements the CLI.

## Build and verify

```powershell
zig build check
zig build test --summary all
zig build -Doptimize=ReleaseFast
.\zig-out\bin\spindle.exe devices
.\zig-out\bin\spindle.exe gpu-test --device 0
.\zig-out\bin\spindle.exe gpu-test --device 1
.\zig-out\bin\spindle.exe dump-spv shaders
.\zig-out\bin\spindle.exe inspect model.gguf
.\zig-out\bin\spindle.exe transcribe speech.bin audio.wav
.\zig-out\bin\spindle.exe edit text.gguf "um please send the notes"
```

`inspect` reports quantization, the TP=2 weight split and the 64K FP16 KV budget for dense sliding-window models without loading weights. `transcribe` expects mono 16-bit PCM WAV at 16 kHz. Split recordings longer than 30 seconds before transcription. Inference and `gpu-test` need a Vulkan compute device.

For dual-GPU verification, match each run's UUID to the corresponding entry in `devices` and confirm that the two UUIDs differ. Without `--device`, the runtime prefers a discrete adapter with the most device-local memory. Each run uses a fixed seed and checks 21 shaders against CPU references, including 32 recurrent steps.

`dump-spv` writes those same 21 modules without opening a Vulkan device. To validate a fresh dump with SPIRV-Tools in PowerShell, run

```powershell
Get-ChildItem shaders -Filter *.spv | ForEach-Object {
    spirv-val --target-env vulkan1.2 $_.FullName
    if ($LASTEXITCODE) { throw $_.Name }
}
```

## Contributing

`zig build audit` runs the format check, repository boundary checks, unit tests and compile check. CI runs it on Linux, macOS and Windows. `zig build audit-map` prints the public modules, build steps and entrypoints.

Enable the same checks as local Git hooks with

```
git config core.hooksPath .githooks
```

Report vulnerabilities as described in [SECURITY.md](SECURITY.md). Spindle is available under the [MIT License](LICENSE).
