# spindle

Running a speech or language model on your own GPU often means installing a vendor toolkit, matching driver and SDK versions, and shipping a stack of native libraries with your app. That is a lot of setup for turning a recording into text.

Most local inference stacks ask you to bring the toolchain. Spindle asks for a Vulkan driver. It is a local inference engine in pure Zig that builds its own GPU shaders in memory and compiles to one executable, with a library you can import. It is developed Windows-first and also supports Linux.

## What you get

- **Speech to text.** Transcribe a WAV file of up to 30 seconds with an FP16 encoder-decoder speech model in GGML format.
- **Dictation cleanup.** Remove filler words and fix grammar with a hybrid DeltaNet and GQA text model in GGUF format (Q4_K and Q6_K weights).
- **Local processing.** Models, audio and text are read from disk and processed on your machine. Spindle contains no networking code.
- **No SDK or package dependencies.** You need Zig to build and a Vulkan 1.2 driver to run. You do not need CUDA, Python or the Vulkan SDK.
- **A GPU check you can run yourself.** `gpu-test` compares all 21 shaders with CPU references on the adapter you choose.
- **Model planning before loading.** `inspect` reads a GGUF header and shows quantization, a two-GPU weight split and, for supported dense models, the memory needed for a 64K context.

Spindle is at version 0.1.0 and supports specific model architectures, not every GGUF or GGML file. Inference runs on one GPU. The two-GPU split is a planning report only.

## Quick Start

You need [Zig 0.17.1](https://ziglang.org/download/), Git and a GPU driver with Vulkan 1.2 support. Model files are not included.

```powershell
git clone https://github.com/William-BnCRocks/spindle.git
cd spindle
zig build -Doptimize=ReleaseFast
.\zig-out\bin\spindle.exe devices
.\zig-out\bin\spindle.exe gpu-test
```

`devices` lists your Vulkan adapters. `gpu-test` ends with `PASS 21 shaders` when the selected adapter matches the CPU references. On Linux, run `./zig-out/bin/spindle` instead.

Then try your own files:

```powershell
.\zig-out\bin\spindle.exe inspect model.gguf
.\zig-out\bin\spindle.exe transcribe speech.bin audio.wav
.\zig-out\bin\spindle.exe edit text.gguf "um please send the notes"
```

`transcribe` expects mono 16-bit PCM WAV at 16 kHz. Split recordings longer than 30 seconds first.

## How it works

The compute runtime targets **Vulkan 1.2 with SPIR-V 1.5**. It loads `vulkan-1.dll` or `libvulkan.so.1` dynamically. Linux uses the system libc for dynamic loading.

### Source layout

- [`src/format/`](src/format/) parses GGUF v3 headers and GGML speech model files and provides quantized block layouts and CPU reference kernels.
- [`src/text/bpe.zig`](src/text/bpe.zig) loads byte-level BPE from GGUF. [`src/audio/log_mel.zig`](src/audio/log_mel.zig) extracts log-Mel features from 16 kHz mono audio.
- [`src/vk/`](src/vk/) probes devices, manages compute resources and emits SPIR-V.
- [`src/kernels/`](src/kernels/) groups FP16, K-quant, normalization, elementwise, attention and DeltaNet shaders by operation.
- [`src/models/`](src/models/) contains architecture metadata and TP=2 planning in `spec.zig`, encoder-decoder ASR in `encdec_asr.zig` and hybrid text generation in `deltanet_gqa.zig`.
- [`src/root.zig`](src/root.zig) exports these six namespaces. [`src/main.zig`](src/main.zig) implements the CLI.

## Verify

```powershell
zig build check
zig build test --summary all
.\zig-out\bin\spindle.exe gpu-test --device 0
.\zig-out\bin\spindle.exe gpu-test --device 1
.\zig-out\bin\spindle.exe dump-spv shaders
```

For dual-GPU verification, match each run's UUID to the corresponding entry in `devices` and confirm that the two UUIDs differ. Without `--device`, the runtime prefers a discrete adapter with the most device-local memory. Each run uses a fixed seed and checks 21 shaders against CPU references, including 32 recurrent steps.

`dump-spv` writes those same 21 modules without opening a Vulkan device. To validate a fresh dump with SPIRV-Tools in PowerShell, run

```powershell
Get-ChildItem shaders -Filter *.spv | ForEach-Object {
    spirv-val --target-env vulkan1.2 $_.FullName
    if ($LASTEXITCODE) { throw $_.Name }
}
```

## Contributing

`zig build audit` runs the format check, repository boundary checks, unit tests and compile check. CI runs it on Linux, macOS and Windows. `zig build audit-map` prints the public modules, build steps and entrypoints. Coding agents can start with [AGENTS.md](AGENTS.md).

Enable the same checks as local Git hooks with

```
git config core.hooksPath .githooks
```

Report vulnerabilities as described in [SECURITY.md](SECURITY.md). Spindle is available under the [MIT License](LICENSE).
