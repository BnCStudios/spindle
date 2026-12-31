const std = @import("std");
const spindle = @import("spindle");
const gguf = spindle.format.gguf;
const model_spec = spindle.models.spec;
const text_model = spindle.models.deltanet_gqa;
const vk_loader = spindle.vk.loader;
const gpu_test = @import("gpu_test.zig");
const bench = @import("bench.zig");
const engine_test = @import("gpu_moe_test.zig");

const HEADER_READ_BYTES: usize = 32 * 1024 * 1024;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var stdout_buf: [8192]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf); // also appends to a redirected log
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        try out.print("usage: spindle <devices | gpu-test [--device N] | engine-test <scratch file> [--device N] | tp-test [gpu0 gpu1] | dump-spv <dir> | inspect <path.gguf> [--tensors] | tokenize <path.gguf> <text file> |\n  serve <path.gguf> [--host H] [--port P] [--alias NAME] [--ctx N] [--gpus A[,B] | --device N] [--vram-mb N] [--expert-profile F] [--save-expert-profile F] [--reasoning-budget N] [--max-seconds N] [--sequences N] [--checkpoints N] [--draft N] [--lookup N] [--matrices 0|1] [--sync submit|event] [--state-adapter F] [--state-strength X] |\n  bench <path.gguf> [--pp 512,4096] [--file F]... [-n 128] [--reps 3] [--ctx N] [--gpus A[,B] | --device N] [--vram-mb N] [--expert-profile F] [--save-expert-profile F] [--draft N] [--lookup N] [--matrices 0|1] [--sync submit|event] [--parity] [--profile] [--fanout N] [--state-adapter F] [--state-strength X] | run <path.gguf> (--prompt TEXT | --file F) [-n N] [--ctx N] [--gpus A[,B] | --device N] [--vram-mb N] [--expert-profile F] [--save-expert-profile F] [--state-adapter F] [--state-strength X] |\n  pack-adapter <config.json> <adapter.safetensors> <output file> |\n  transcribe <model.bin> <audio.wav> [--device N] | edit <model.gguf> <text> [--device N]>\n", .{});
        return;
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "dump-spv")) {
        if (args.len != 3) return error.InvalidArguments;
        try spindle.shaders.dump(gpa, io, args[2]);
        try out.print("wrote {d} SPIR-V modules to {s}\n", .{ spindle.shaders.all.len, args[2] });
        return;
    }
    if (std.mem.eql(u8, cmd, "devices")) {
        var devs: [vk_loader.MAX_DEVICES]vk_loader.DeviceInfo = undefined;
        const n = vk_loader.probeDevices(&devs) catch |err| {
            try out.print("vulkan probe error: {s}\n", .{@errorName(err)});
            return err;
        };
        try out.print("found {d} Vulkan device(s):\n", .{n});
        for (devs[0..n], 0..) |*d, i| {
            const maj = d.api_version >> 22;
            const min = (d.api_version >> 12) & 0x3FF;
            try out.print(
                "  [{d}] {s} uuid={s} ({s}, {d} MiB VRAM, vk {d}.{d}) coopmat={} fp16_int8={} int_dot={} subgroup_ctrl={}\n",
                .{
                    i,
                    d.name(),
                    std.fmt.bytesToHex(d.uuid, .lower),
                    if (d.isDiscrete()) "discrete" else "other",
                    d.vram_mib,
                    maj,
                    min,
                    d.has_coopmat,
                    d.has_fp16_int8,
                    d.has_int_dot,
                    d.has_subgroup_size_ctrl,
                },
            );
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "gpu-test")) {
        const index: ?usize = if (args.len == 2) null else if (args.len == 4 and std.mem.eql(u8, args[2], "--device"))
            try std.fmt.parseInt(usize, args[3], 10)
        else
            return error.InvalidArguments;
        return gpu_test.run(gpa, io, out, index);
    }

    if (std.mem.eql(u8, cmd, "engine-test")) {
        if (args.len != 3 and !(args.len == 5 and std.mem.eql(u8, args[3], "--device"))) return error.InvalidArguments;
        return engine_test.run(gpa, io, out, args[2], if (args.len == 5) try std.fmt.parseInt(usize, args[4], 10) else 0);
    }

    if (std.mem.eql(u8, cmd, "pack-adapter")) {
        if (args.len != 5) return error.InvalidArguments;
        const dir = std.Io.Dir.cwd();
        const config = try dir.readFileAlloc(io, args[2], gpa, .limited(1 << 20));
        defer gpa.free(config);
        const tensors = try dir.readFileAlloc(io, args[3], gpa, .limited(1 << 30));
        defer gpa.free(tensors);
        const bytes = try spindle.models.state_adapter.convert(gpa, config, tensors);
        defer gpa.free(bytes);
        try dir.writeFile(io, .{ .sub_path = args[4], .data = bytes });
        const a = try spindle.models.state_adapter.Adapter.parse(bytes);
        try out.print("wrote {s}: {d} blocks, {d} heads of {d}, scale {d}, {d} bytes\n", .{ args[4], a.layers, a.heads, a.dim, a.scale, bytes.len });
        return;
    }

    if (std.mem.eql(u8, cmd, "tp-test")) {
        const ids = [2]usize{ if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 0, if (args.len > 3) try std.fmt.parseInt(usize, args[3], 10) else 1 };
        return gpu_test.allReduce(gpa, io, out, ids);
    }

    if (std.mem.eql(u8, cmd, "tokenize")) {
        if (args.len != 4) return error.InvalidArguments;
        const buf = try gpa.alloc(u8, HEADER_READ_BYTES);
        defer gpa.free(buf);
        const file = try std.Io.Dir.cwd().openFile(io, args[2], .{});
        defer file.close(io);
        const bytes = buf[0..try file.readPositionalAll(io, buf, 0)];
        const header = try gpa.create(gguf.Header);
        defer gpa.destroy(header);
        try gguf.parseInto(bytes, header);
        var tok = try spindle.text.bpe.Tokenizer.loadFromGgufBytes(gpa, bytes, model_spec.tokenizerConfig(header));
        defer tok.deinit();
        const text = try std.Io.Dir.cwd().readFileAlloc(io, args[3], gpa, .limited(16 << 20));
        defer gpa.free(text);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        try tok.encodeWithControls(gpa, text, &ids);
        for (ids.items) |id| try out.print("{d} ", .{id});
        return;
    }

    if (std.mem.eql(u8, cmd, "inspect")) {
        const list = args.len == 4 and std.mem.eql(u8, args[3], "--tensors");
        if (args.len != 3 and !list) {
            try out.print("usage: spindle inspect <path.gguf> [--tensors]\n", .{});
            return;
        }
        const path = args[2];
        var files = try spindle.format.shards.Shards.open(gpa, io, path);
        defer files.close();
        const header = &files.headers[0];
        const arch = model_spec.detectArch(header);
        try out.print("file: {s}\n", .{path});
        for (files.headers, 0..) |*h, i| {
            try out.print("shard {d}/{d}: gguf v{d}, {d} tensors ({d} MiB), {d} kv, data_offset={d}\n", .{
                i + 1, files.headers.len, h.version, h.tensor_count, try h.totalTensorBytes() >> 20, h.kv_count, h.data_offset,
            });
            var stats: [32]gguf.TypeStat = undefined;
            for (stats[0..try h.collectTypeStats(&stats)]) |s| {
                try out.print("  {s}: {d} tensors ({d} MiB)\n", .{ s.ggml_type.name(), s.count, s.bytes >> 20 });
            }
            if (list) for (h.tensors[0..h.tensor_len]) |*t| {
                try out.print("  {s} {s} {any}\n", .{ t.name(), t.ggml_type.name(), t.dims[0..t.n_dims] });
            };
        }
        try out.print("arch: {s}\n", .{arch.name()});

        const tp2 = try model_spec.planTp2Sharding(header);
        try out.print("tp2 shard plan: gpu0={d} MiB, gpu1={d} MiB (replicated={d} MiB)\n", .{
            tp2.gpu0_weight_bytes / (1024 * 1024),
            tp2.gpu1_weight_bytes / (1024 * 1024),
            tp2.replicated_bytes / (1024 * 1024),
        });

        if (model_spec.DenseSwaSpec.fromHeader(header)) |dense| {
            const kv64 = dense.kvBudget(65536, 2);
            try out.print("{s}: {d} blocks ({d} SWA W={d}, {d} global), embd={d}, ff={d}, heads={d}/{d}\n", .{
                arch.name(),
                dense.block_count,
                dense.swa_layers,
                dense.sliding_window,
                dense.global_layers,
                dense.n_embd,
                dense.n_ff,
                dense.n_head,
                dense.n_head_kv,
            });
            try out.print("64k FP16 KV budget: {d} MiB (global={d} MiB, swa={d} MiB)\n", .{
                kv64.total_bytes / (1024 * 1024),
                kv64.global_bytes / (1024 * 1024),
                kv64.swa_bytes / (1024 * 1024),
            });
        } else if (model_spec.DeltaNetMoeSpec.fromHeader(header)) |moe| {
            try out.print("{s}: {d} blocks (+{d} unused), embd={d}, heads={d}/{d}, experts={d} (used={d}), shards={d}\n", .{
                arch.name(),
                moe.trunkBlocks(),
                moe.extra_blocks,
                moe.n_embd,
                moe.n_head,
                moe.n_head_kv,
                moe.expert_count,
                moe.expert_used_count,
                moe.split_count,
            });
            const table = try files.find("per_layer_token_embd.weight");
            const ngrams = try model_spec.NgramSpec.fromHeader(header, files.meta);
            try out.print("n-gram table: shard {d}, {d} rows of {d} {s} ({d} MiB), {d} lookups per token at block {d}; kept in host memory\n", .{
                table.shard + 1, table.info.dims[1], table.info.dims[0], table.info.ggml_type.name(), table.bytes >> 20, ngrams.heads(), ngrams.layer,
            });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "bench") or std.mem.eql(u8, cmd, "run")) return bench.main(gpa, io, out, cmd[0] == 'b', args[2..]);

    if (std.mem.eql(u8, cmd, "serve")) return serve(gpa, io, out, args[2..]);

    if (std.mem.eql(u8, cmd, "transcribe")) {
        if (args.len < 4) {
            try out.print("usage: spindle transcribe <model.bin> <audio.wav> [--device N]\n", .{});
            return;
        }
        const model_path = args[2];
        const wav_path = args[3];
        const dev_idx: ?usize = if (args.len == 4) null else if (args.len == 6 and std.mem.eql(u8, args[4], "--device"))
            try std.fmt.parseInt(usize, args[5], 10)
        else
            return error.InvalidArguments;

        const wav_file = try std.Io.Dir.cwd().openFile(io, wav_path, .{});
        defer wav_file.close(io);
        const wav_stat = try wav_file.stat(io);
        const wav_bytes = try gpa.alloc(u8, @intCast(wav_stat.size));
        defer gpa.free(wav_bytes);
        const got = try wav_file.readPositionalAll(io, wav_bytes, 0);
        const pcm = try loadWavPcm16Mono16k(gpa, wav_bytes[0..got]);
        defer gpa.free(pcm);

        try out.print("loading {s} ...\n", .{model_path});
        try out.flush();
        const t0 = std.Io.Timestamp.now(io, .awake);
        var asr = try spindle.models.encdec_asr.Model.load(gpa, io, model_path, dev_idx);
        defer asr.deinit();
        const t1 = std.Io.Timestamp.now(io, .awake);
        const load_ms = t0.durationTo(t1).toMilliseconds();
        try out.print("loaded on {s} in {d} ms (audio={d:.2}s)\n", .{
            asr.ctx.deviceName(),
            load_ms,
            @as(f32, @floatFromInt(pcm.len)) / 16000.0,
        });
        try out.flush();

        const t2 = std.Io.Timestamp.now(io, .awake);
        const text = try asr.transcribe(pcm, .{});
        defer gpa.free(text);
        const t3 = std.Io.Timestamp.now(io, .awake);
        const infer_ms = t2.durationTo(t3).toMilliseconds();
        try out.print("transcript ({d} ms): {s}\n", .{ infer_ms, text });
        return;
    }

    if (std.mem.eql(u8, cmd, "edit")) {
        if (args.len < 4) {
            try out.print("usage: spindle edit <model.gguf> <text> [--device N]\n", .{});
            return;
        }
        const model_path = args[2];
        const raw_text = args[3];
        const dev_idx: ?usize = if (args.len == 4) null else if (args.len == 6 and std.mem.eql(u8, args[4], "--device"))
            try std.fmt.parseInt(usize, args[5], 10)
        else
            return error.InvalidArguments;

        try out.print("loading {s} ...\n", .{model_path});
        try out.flush();
        const t0 = std.Io.Timestamp.now(io, .awake);
        var lm = try text_model.Model.load(gpa, io, model_path, dev_idx, chat_config);
        defer lm.deinit();
        const t1 = std.Io.Timestamp.now(io, .awake);
        try out.print("loaded on {s} in {d} ms\n", .{ lm.ctx.deviceName(), t0.durationTo(t1).toMilliseconds() });
        try out.flush();

        const res = try editTranscript(&lm, DEFAULT_SYSTEM_PROMPT, raw_text);
        defer gpa.free(res.text);
        const tps: f64 = if (res.decode_ms > 0) @as(f64, @floatFromInt(res.generated_tokens)) * 1000.0 / @as(f64, @floatFromInt(res.decode_ms)) else 0.0;
        try out.print("prompt={d} tok ({d} ms) | gen={d} tok ({d} ms, {d:.1} tok/s)\n", .{
            res.prompt_tokens,
            res.prefill_ms,
            res.generated_tokens,
            res.decode_ms,
            tps,
        });
        try out.print("output: {s}\n", .{std.mem.trim(u8, res.text, " \t\r\n")});
        return;
    }

    try out.print("unknown command: {s}\n", .{cmd});
}

fn serve(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, args: []const []const u8) !void {
    var model = spindle.models.deltanet_moe.Options{};
    var o = spindle.server.http.Options{};
    var path: ?[]const u8 = null;
    var ids: [2]usize = undefined;
    var strength = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (!std.mem.startsWith(u8, a, "-")) {
            if (path != null) return error.InvalidArguments;
            path = a;
            continue;
        }
        i += 1;
        if (i >= args.len) return error.InvalidArguments;
        const v = args[i];
        if (std.mem.eql(u8, a, "--host")) {
            o.host = v;
        } else if (std.mem.eql(u8, a, "--port")) {
            o.port = try std.fmt.parseInt(u16, v, 10);
        } else if (std.mem.eql(u8, a, "--alias")) {
            o.alias = v;
        } else if (std.mem.eql(u8, a, "--reasoning-budget")) {
            o.reasoning_budget = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--max-seconds")) {
            o.max_seconds = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--ctx")) {
            model.context = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--sequences")) {
            model.sequences = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--checkpoints")) {
            model.checkpoints = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--draft")) {
            model.draft = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--lookup")) {
            model.lookup = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--sync")) {
            model.sync = std.meta.stringToEnum(@TypeOf(model.sync), v) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--matrices")) {
            model.matrices = try std.fmt.parseInt(u1, v, 10) != 0;
        } else if (std.mem.eql(u8, a, "--gpus") or std.mem.eql(u8, a, "--device")) {
            model.gpus = try bench.parseGpus(v, &ids);
            if (model.gpus.len != 1 and a[2] == 'd') return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--vram-mb")) {
            model.vram_mb = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--expert-profile")) {
            model.expert_profile = v;
        } else if (std.mem.eql(u8, a, "--save-expert-profile")) {
            model.save_expert_profile = v;
        } else if (std.mem.eql(u8, a, "--state-adapter")) {
            model.state_adapter = v;
        } else if (std.mem.eql(u8, a, "--state-strength")) {
            model.state_strength = try bench.parseStrength(v);
            strength = true;
        } else return error.InvalidArguments;
    }
    const file = path orelse return error.InvalidArguments;
    if (strength and model.state_adapter == null) return bench.strengthAlone(out);
    const arch = try bench.archOf(gpa, io, file);
    if (arch != .deltanet_moe) {
        // The server batches several texts and saves their states, which only that engine can do.
        try out.print("serve supports deltanet_moe models, not {s}{s}\n", .{ arch.name(), if (arch == .dense_swa) "; use run or bench" else "" });
        return error.UnsupportedArchitecture;
    }
    const m = try spindle.models.deltanet_moe.Model.load(gpa, io, file, model, out);
    defer m.deinit();
    try spindle.server.http.run(gpa, io, m, o, out);
}

const DEFAULT_SYSTEM_PROMPT =
    "You are a dictation text editor. Remove filler words (um, uh, like, you know), fix grammar, " ++
    "punctuation, and capitalization. Preserve exact names, technical terms, and meaning. " ++
    "Output ONLY the cleaned text with no preamble or explanation.";

// This chat vocabulary reserves the entire suffix beginning with end_of_text.
const end_of_text = 248044;
const im_start = 248045;
const im_end = 248046;
const think_start = 248068;
const think_end = 248069;
const chat_config: spindle.text.bpe.Config = .{
    .first_special_id = end_of_text,
    .special_ids = &.{ im_start, im_end, think_start, think_end },
};

fn editTranscript(model: *text_model.Model, system_prompt: []const u8, raw_text: []const u8) !text_model.GenerateResult {
    const gpa = model.gpa;
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);

    // Only the template appends control IDs. Role names and message bodies are plain text.
    const tok = &model.tok;
    try prompt.append(gpa, im_start);
    try tok.encodeInto(gpa, "system\n", &prompt);
    try tok.encodeInto(gpa, system_prompt, &prompt);
    try prompt.append(gpa, im_end);
    try tok.encodeInto(gpa, "\n", &prompt);
    try prompt.append(gpa, im_start);
    try tok.encodeInto(gpa, "user\n", &prompt);
    try tok.encodeInto(gpa, raw_text, &prompt);
    try prompt.append(gpa, im_end);
    try tok.encodeInto(gpa, "\n", &prompt);
    try prompt.append(gpa, im_start);
    try tok.encodeInto(gpa, "assistant\n", &prompt);
    try prompt.append(gpa, think_start);
    try tok.encodeInto(gpa, "\n\n", &prompt);
    try prompt.append(gpa, think_end);
    try tok.encodeInto(gpa, "\n\n", &prompt);

    return model.generate(prompt.items, .{ .stop_token_ids = &.{ im_end, end_of_text } });
}

fn loadWavPcm16Mono16k(gpa: std.mem.Allocator, data: []const u8) ![]f32 {
    if (data.len < 44) return error.InvalidWav;
    if (!std.mem.eql(u8, data[0..4], "RIFF") or !std.mem.eql(u8, data[8..12], "WAVE")) {
        return error.InvalidWav;
    }
    var pos: usize = 12;
    var sample_rate: u32 = 0;
    var channels: u16 = 0;
    var bits_per_sample: u16 = 0;
    var audio_fmt: u16 = 0;
    var pcm_bytes: ?[]const u8 = null;

    while (pos + 8 <= data.len) {
        const id = data[pos .. pos + 4];
        const sz: usize = std.mem.readInt(u32, data[pos + 4 ..][0..4], .little);
        pos += 8;
        if (pos + sz > data.len) return error.InvalidWav;
        if (std.mem.eql(u8, id, "fmt ") and sz >= 16) {
            audio_fmt = std.mem.readInt(u16, data[pos..][0..2], .little);
            channels = std.mem.readInt(u16, data[pos + 2 ..][0..2], .little);
            sample_rate = std.mem.readInt(u32, data[pos + 4 ..][0..4], .little);
            bits_per_sample = std.mem.readInt(u16, data[pos + 14 ..][0..2], .little);
        } else if (std.mem.eql(u8, id, "data")) {
            pcm_bytes = data[pos .. pos + sz];
        }
        pos += sz + (sz & 1);
    }

    if (audio_fmt != 1 or channels != 1 or bits_per_sample != 16 or sample_rate != 16000) {
        return error.UnsupportedWavFormat;
    }
    const raw = pcm_bytes orelse return error.InvalidWav;
    const n_samples = raw.len / 2;
    const out = try gpa.alloc(f32, n_samples);
    for (0..n_samples) |i| {
        const s = std.mem.readInt(i16, raw[i * 2 ..][0..2], .little);
        out[i] = @as(f32, @floatFromInt(s)) / 32768.0;
    }
    return out;
}
