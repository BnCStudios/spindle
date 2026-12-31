# spindle

Running a speech or language model on your own GPU often means installing a vendor toolkit, matching driver and SDK versions, and shipping a stack of native libraries with your app. That is a lot of setup for turning a recording into text.

Most local inference stacks ask you to bring the toolchain. Spindle asks for a Vulkan driver. It is a local inference engine in pure Zig that builds its own GPU shaders in memory and compiles to one executable, with a library you can import. It is developed Windows-first and also supports Linux.

## What you get

- **Speech to text.** Transcribe a WAV file of up to 30 seconds with an FP16 encoder-decoder speech model in GGML format.
- **Dictation cleanup.** Remove filler words and fix grammar with a hybrid DeltaNet and GQA text model in GGUF format (Q4_K and Q6_K weights).
- **Text generation.** Run dense models with sliding-window attention on one GPU or divided between two, and mixture-of-experts models on two, or on one that reads the experts it has no room for from RAM. Supported weights are Q2_K, Q3_K, Q4_K, Q6_K, Q8_0, IQ3_S, IQ4_XS, IQ4_NL, FP16 and BF16, mixed within a file as needed.
- **Local processing.** Models, audio and text are read from disk and processed on your machine. Includes an optional local OpenAI-compatible HTTP server (`serve`).
- **No SDK or package dependencies.** You need Zig to build and a Vulkan 1.2 driver to run. You do not need CUDA, Python or the Vulkan SDK.
- **A GPU check you can run yourself.** `gpu-test` compares all 21 shaders with CPU references on the adapter you choose.
- **Model planning before loading.** `inspect` reads a GGUF header and shows quantization, a two-GPU weight split and, for supported dense models, the memory needed for a 64K context.

Spindle is at version 0.1.0 and supports specific model architectures, not every GGUF or GGML file. It supports single-GPU Vulkan compute and two-GPU tensor-parallel inference (`serve`, `bench`, `run`).

## Quick Start

You need [Zig 0.17.1](https://ziglang.org/download/), Git and a GPU driver with Vulkan 1.2 support. Model files are not included.

```powershell
git clone https://github.com/BnCStudios/spindle.git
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

- [`src/format/`](src/format/) parses GGUF v3 headers, looks up tensors across shards (`shards.zig`), reads GGML speech model files and provides quantized block layouts and CPU reference kernels.
- [`src/text/bpe.zig`](src/text/bpe.zig) loads byte-level BPE from GGUF. [`src/text/sampler.zig`](src/text/sampler.zig) picks tokens. [`src/audio/log_mel.zig`](src/audio/log_mel.zig) extracts log-Mel features from 16 kHz mono audio.
- [`src/vk/`](src/vk/) probes devices, manages compute resources, emits SPIR-V, compiles the shader language in `sl.zig` and exchanges data between two GPUs (`tp.zig`).
- [`src/kernels/`](src/kernels/) groups FP16, K-quant, normalization, elementwise, attention and DeltaNet shaders by operation. The packed batch kernels cover matrix products, expert routing, hyper-connections, n-gram gates, indexed and sliding-window attention and the draft block.
- [`src/models/`](src/models/) contains architecture metadata and TP=2 planning in `spec.zig`, the division of experts between GPU memory and RAM, by how often they are used, in `expert_placement.zig`, learned edits of the recurrent state in `state_adapter.zig`, encoder-decoder ASR in `encdec_asr.zig`, hybrid text generation in `deltanet_gqa.zig`, dense sliding-window text generation in `dense_swa.zig` and the mixture-of-experts runtime for one or two GPUs in `deltanet_moe.zig`.
- [`src/server/`](src/server/) implements the HTTP server with the OpenAI, Anthropic and Ollama request formats. [`src/bench.zig`](src/bench.zig) implements `bench` and `run`.
- [`src/root.zig`](src/root.zig) exports these namespaces. [`src/main.zig`](src/main.zig) implements the CLI.

## Verify

```powershell
zig build check
zig build test --summary all
.\zig-out\bin\spindle.exe gpu-test --device 0
.\zig-out\bin\spindle.exe gpu-test --device 1
.\zig-out\bin\spindle.exe dump-spv shaders
```

For dual-GPU verification, match each run's UUID to the corresponding entry in `devices` and confirm that the two UUIDs differ. Without `--device`, the runtime prefers a discrete adapter with the most device-local memory. `engine-test <scratch file> --device 0` writes a random 200 MB mixture-of-experts model to a new file, checks state edits and shared prompt prefixes on it bit for bit, and deletes it. It needs 3 GiB of GPU memory. Each `gpu-test` run uses a fixed seed and checks 21 shaders, the packed batch kernels and two small dense models against CPU references, including 32 recurrent steps.

`dump-spv` writes the 21 single-token modules without opening a Vulkan device. To validate a fresh dump with SPIRV-Tools in PowerShell, run

```powershell
Get-ChildItem shaders -Filter *.spv | ForEach-Object {
    spirv-val --target-env vulkan1.2 $_.FullName
    if ($LASTEXITCODE) { throw $_.Name }
}
```

## Serve a model on one or two GPUs

```powershell
.\zig-out\bin\spindle.exe serve model-00001-of-00002.gguf --port 18089 --alias my-model --reasoning-budget 768
.\zig-out\bin\spindle.exe bench model-00001-of-00002.gguf --pp 512,8192 -n 64 --profile
.\zig-out\bin\spindle.exe run model-00001-of-00002.gguf --prompt "The capital of France is" -n 32
.\zig-out\bin\spindle.exe serve model-00001-of-00002.gguf --device 0
```

`serve`, `bench` and `run` use two different Vulkan adapters with 16 GiB each, 0 and 1 by default (`--gpus A,B`), or a single one (`--device N` or `--gpus N`). Pass the first shard; the others are found next to it. The default address is `127.0.0.1:18089`, the default context is 16,384 tokens, and `/health` answers once the model is loaded.

- A single GPU keeps as many experts as fit in its memory. The others stay in pinned RAM, where shaders read them over PCIe; the CPU computes none of them. `--vram-mb N` limits the GPU memory in use, by default what the driver reports as available less 512 MiB. The load message shows how many experts are in each place. By default every block pins its first experts, in equally many bytes. Where the experts are does not change the output.
- `--save-expert-profile F` counts how often each expert is used and writes that to a file: `run` and `bench` at the end, `serve` once a minute while it is in use. `--expert-profile F` reads such a file and pins the most used experts instead, so that less is read from RAM. The load message shows which share of the recorded uses that covers. A profile fits any quantization of the same model, and one recorded on two GPUs serves a single one. Two GPUs hold all experts, so they need none.
- Batches of more than eight tokens exchange FP16 values between two GPUs, while a single GPU adds in FP32. After longer prompts, near ties can therefore turn out differently on one GPU than on two.
- OpenAI endpoints: `/v1/models`, `/v1/chat/completions`, `/v1/completions` and `/v1/responses`. Anthropic: `/v1/messages`. Ollama: `/api/chat`, `/api/generate`, `/api/tags` and `/api/version`. All have streaming, stop strings, sampling options and usage counts, and those for chats have tool calls. `/health` reports whether the server is up.
- `/v1/messages` answers without reasoning unless the request has `thinking`; the other chat endpoints reason by default. `/v1/responses` stores nothing, so `previous_response_id` returns status 400. The Ollama endpoints stream unless `stream` is `false`.
- Up to four requests run at the same time, others wait in arrival order. The next tokens of all running requests share one batch, which loads the weights once for all of them. Prompts take turns with these batches. An answer does not depend on what else is running; `bench --parallel` with several `--file` arguments checks that. With `--sequences 1`, requests run one at a time. A request can lower the server's `--reasoning-budget` with `reasoning_budget`. Shared prompt prefixes are reused from the last four conversations (`--sequences`), or fewer if RAM plus pagefile run short. The load message reports the number.
- Requests that begin with the same text evaluate that part once, even if they arrive together on a cold cache: later ones wait until the first has reached the end of the shared part, then continue from a copy of its state and attention caches. The first one's answer stays the same, bit for bit. Up to 191 shared tokens can be evaluated again if the texts part in the middle of a message. `bench --fanout 4 --file prefix.txt` continues a prefix in several ways at the same time, compares that with separate cold runs, and fails if the prefix was evaluated twice.
- `--state-adapter F` loads a learned edit of the recurrent state. It is applied once per answer, between the choice of the first token and its evaluation, and changes no weights. `--state-strength X` sets its strength from 0 to 1, by default 1. A request to `/v1/chat/completions`, `/v1/completions` or `/v1/responses` can choose another with `state_strength`; values outside of that range return status 400, and without an adapter the field has no effect. Strength 0 gives the same output as no adapter. States after an edit are not reused, so the next turn of a conversation evaluates the last answer again.
- Adapters are files in the checksummed `STADAPT1` format, which [`state_adapter.zig`](src/models/state_adapter.zig) describes. `pack-adapter config.json adapter.safetensors out.stadapt` converts one that was published as the FP32 tensors `B` and `G`.
- Decoding is speculative: a next-token draft block in the model file and repeated text supply guesses, which are checked several at a time. The output is the same as without. If the answer will resemble a known text, such as the last answer about the same file, send that text as `"prediction": {"type": "content", "content": "..."}` for more guesses. Repeated text can supply up to 31 guesses at once. Each needs memory for a copy of the recurrent state, so by default there are more than seven only if memory is left over. `--lookup 31` reserves it in any case, on a single GPU at the expense of pinned experts. `--draft 0` and `--lookup 0` turn either off. `bench --file prompt.txt` compares speed and output with token-by-token decoding.
- Prompts are evaluated in batches of up to 1024 tokens. Batches of 96 or more use `VK_KHR_cooperative_matrix` where all GPUs in use have it. Its FP16 rounding can turn near ties in the text that follows; `--matrices 0` uses FP32 products instead, and `bench --file prompt.txt --parity` measures the difference from token-by-token evaluation.
- The GPUs wait for each other between command buffers, which the CPU submits one by one (`--sync submit`). `--sync event` uses events that the CPU sets while command buffers already wait for them. That decodes about 1.5 times as fast on RDNA3 under Windows, where each submission takes 55 µs, but Vulkan forbids it (`VUID-vkSetEvent-event-09543`), so a driver update may break it. Check it first with `tp-test`.
- `response_format` other than text, forced `tool_choice` and `n > 1` return status 400.
- Windows counts GPU memory against the commit limit. Loading fails with `OutOfDeviceMemory` if RAM plus pagefile cannot cover the GPU memory of all cards in use and the experts in RAM.

## Run a dense model

```powershell
.\zig-out\bin\spindle.exe run dense.gguf --prompt "The capital of France is" -n 32 --gpus 0
.\zig-out\bin\spindle.exe bench dense.gguf --pp 512,4096 -n 64 --gpus 0,1
.\zig-out\bin\spindle.exe bench dense.gguf --file prompt.txt -n 64 --gpus 0,1
```

`run` and `bench` choose the engine from the file (`inspect` shows `arch: dense_swa`). `--gpus` takes one adapter, 0 by default, or two that share the model. Blocks with a sliding window keep only that many positions plus one batch, so `--ctx` mostly costs memory in the global blocks. `bench --file` compares batches with token-by-token evaluation. `serve` does not support these models yet, because it relies on the batching of several texts and the saved states of the mixture-of-experts engine.

## Contributing

`zig build audit` runs the format check, repository boundary checks, unit tests and compile check. CI runs it on Linux, macOS and Windows. `zig build audit-map` prints the public modules, build steps and entrypoints. Coding agents can start with [AGENTS.md](AGENTS.md).

Enable the same checks as local Git hooks with

```
git config core.hooksPath .githooks
```

Report vulnerabilities as described in [SECURITY.md](SECURITY.md). Spindle is available under the [MIT License](LICENSE).
