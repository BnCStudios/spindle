const std = @import("std");
const spindle = @import("spindle");
const gguf = spindle.gguf;
const model_spec = spindle.model_spec;
const vk_loader = spindle.vk.loader;

const HEADER_READ_BYTES: usize = 8 * 1024 * 1024;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var stdout_buf: [8192]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        try out.print("usage: spindle <devices | inspect <path.gguf>>\n", .{});
        return;
    }

    const cmd = args[1];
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
                "  [{d}] {s} ({s}, {d} MiB VRAM, vk {d}.{d}) coopmat={} fp16_int8={} int_dot={} subgroup_ctrl={}\n",
                .{
                    i,
                    d.name(),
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

    if (std.mem.eql(u8, cmd, "inspect")) {
        if (args.len < 3) {
            try out.print("usage: spindle inspect <path.gguf>\n", .{});
            return;
        }
        const path = args[2];
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);

        const buf = try gpa.alloc(u8, HEADER_READ_BYTES);
        defer gpa.free(buf);
        const n_read = try file.readPositionalAll(io, buf, 0);

        const header = try gpa.create(gguf.Header);
        defer gpa.destroy(header);
        try gguf.parseInto(buf[0..n_read], header);

        const arch = model_spec.detectArch(header);
        try out.print("file: {s}\n", .{path});
        try out.print("gguf v{d}: {d} tensors, {d} kv, data_offset={d}\n", .{
            header.version,
            header.tensor_count,
            header.kv_count,
            header.data_offset,
        });
        try out.print("arch: {s}\n", .{arch.name()});

        var stats: [32]gguf.TypeStat = undefined;
        const ns = try header.collectTypeStats(&stats);
        try out.print("quant types ({d}):\n", .{ns});
        for (stats[0..ns]) |s| {
            try out.print("  {s}: {d} tensors ({d} MiB)\n", .{ s.ggml_type.name(), s.count, s.bytes / (1024 * 1024) });
        }

        const tp2 = try model_spec.planTp2Sharding(header);
        try out.print("tp2 shard plan: gpu0={d} MiB, gpu1={d} MiB (replicated={d} MiB)\n", .{
            tp2.gpu0_weight_bytes / (1024 * 1024),
            tp2.gpu1_weight_bytes / (1024 * 1024),
            tp2.replicated_bytes / (1024 * 1024),
        });

        if (model_spec.MuseGlimmerSpec.fromHeader(header)) |mg| {
            const kv64 = mg.kvBudget(65536, 2);
            try out.print("muse-glimmer: {d} blocks ({d} SWA W={d}, {d} global), embd={d}, ff={d}, heads={d}/{d}\n", .{
                mg.block_count,
                mg.swa_layers,
                mg.sliding_window,
                mg.global_layers,
                mg.n_embd,
                mg.n_ff,
                mg.n_head,
                mg.n_head_kv,
            });
            try out.print("64k FP16 KV budget: {d} MiB (global={d} MiB, swa={d} MiB)\n", .{
                kv64.total_bytes / (1024 * 1024),
                kv64.global_bytes / (1024 * 1024),
                kv64.swa_bytes / (1024 * 1024),
            });
        } else if (model_spec.Qwen4ExpSpec.fromHeader(header)) |q4| {
            try out.print("qwen4exp: {d} blocks, embd={d}, heads={d}/{d}, experts={d} (used={d}), split={d}/{d}\n", .{
                q4.block_count,
                q4.n_embd,
                q4.n_head,
                q4.n_head_kv,
                q4.expert_count,
                q4.expert_used_count,
                q4.split_no + 1,
                q4.split_count,
            });
        }
        return;
    }

    try out.print("unknown command: {s}\n", .{cmd});
}
