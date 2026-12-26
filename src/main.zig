const std = @import("std");
const spindle = @import("spindle");
const gguf = spindle.format.gguf;
const model_spec = spindle.models.spec;
const text_model = spindle.models.deltanet_gqa;
const vk_loader = spindle.vk.loader;
const vk_spv = spindle.vk.spv;
const vk_rt = spindle.vk.runtime;

const HEADER_READ_BYTES: usize = 32 * 1024 * 1024;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var stdout_buf: [8192]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        try out.print("usage: spindle <devices | gpu-test | inspect <path.gguf> | transcribe <model.bin> <audio.wav> | edit <model.gguf> <text>>\n", .{});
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

    if (std.mem.eql(u8, cmd, "gpu-test")) {
        var ctx = try vk_rt.Context.init(gpa, null);
        defer ctx.deinit();
        try out.print("gpu-test device: {s}\n", .{ctx.deviceName()});

        // Emit pure-Zig SPIR-V 1.5 compute kernel: out[i] = in[i] * scale.
        var b = try vk_spv.Builder.init(gpa);
        defer b.deinit();
        const a_buf = try b.addStorageF32(0, 0);
        const o_buf = try b.addStorageF32(0, 1);
        _ = try b.addPushConstants(2);
        const n_id = try b.loadPushU32(0);
        const scale_id = try b.loadPushF32(1);
        const idx_id = try b.gid(0);
        const in_bounds = try b.binOp(vk_spv.Op.u_less_than, b.t_bool, idx_id, n_id);
        const ScaleCtx = struct { a: vk_spv.Id, o: vk_spv.Id, i: vk_spv.Id, s: vk_spv.Id };
        try b.emitIf(in_bounds, ScaleCtx{ .a = a_buf, .o = o_buf, .i = idx_id, .s = scale_id }, struct {
            fn run(sb: *vk_spv.Builder, c: ScaleCtx) std.mem.Allocator.Error!void {
                const v = try sb.loadBufF32(c.a, c.i);
                const r = try sb.binOp(vk_spv.Op.f_mul, sb.t_f32, v, c.s);
                try sb.storeBufF32(c.o, c.i, r);
            }
        }.run);
        try b.ret();
        const scale_spv = try b.finish(gpa, 64, 1, 1);
        defer gpa.free(scale_spv);

        var pipe = try ctx.createPipeline(scale_spv, 2, 8);
        defer pipe.deinit(&ctx);

        const n: usize = 1024;
        var in_data: [n]f32 = undefined;
        var out_data: [n]f32 = @splat(0);
        for (&in_data, 0..) |*v, i| v.* = @floatFromInt(i);
        var d_in = try ctx.createBuffer(n * 4, false);
        defer d_in.deinit(&ctx);
        var d_out = try ctx.createBuffer(n * 4, false);
        defer d_out.deinit(&ctx);
        try d_in.upload(&ctx, std.mem.sliceAsBytes(&in_data));

        const ScalePc = extern struct { n: u32, scale: f32 };
        const pc: ScalePc = .{ .n = n, .scale = 3.25 };
        try ctx.beginBatch();
        try ctx.dispatch(&pipe, &.{ &d_in, &d_out }, std.mem.asBytes(&pc), (n + 63) / 64, 1, 1);
        try ctx.endBatch();
        try d_out.download(&ctx, std.mem.sliceAsBytes(&out_data));

        var max_err: f32 = 0;
        for (in_data, out_data) |x, y| max_err = @max(max_err, @abs(y - x * 3.25));
        try out.print("vec_scale max_err={d:.6} (n={d})\n", .{ max_err, n });
        if (max_err > 1e-4) return error.GpuTestFailed;

        // Emit pure-Zig SPIR-V FP16 matvec kernel using GLSL.std.450 UnpackHalf2x16.
        var bm = try vk_spv.Builder.init(gpa);
        defer bm.deinit();
        const x_buf = try bm.addStorageF32(0, 0);
        const w_buf = try bm.addStorageU32(0, 1);
        const y_buf = try bm.addStorageF32(0, 2);
        _ = try bm.addPushConstants(2); // rows, k_pairs (K / 2)
        const rows_id = try bm.loadPushU32(0);
        const kpairs_id = try bm.loadPushU32(1);
        const row_id = try bm.gid(0);
        const r_ok = try bm.binOp(vk_spv.Op.u_less_than, bm.t_bool, row_id, rows_id);
        const MvCtx = struct { x: vk_spv.Id, w: vk_spv.Id, y: vk_spv.Id, row: vk_spv.Id, kp: vk_spv.Id };
        try bm.emitIf(r_ok, MvCtx{ .x = x_buf, .w = w_buf, .y = y_buf, .row = row_id, .kp = kpairs_id }, struct {
            fn run(sb: *vk_spv.Builder, c: MvCtx) std.mem.Allocator.Error!void {
                const acc = try sb.localVar(sb.t_f32);
                const zero = try sb.constF32(0.0);
                try sb.store(acc.id, zero);
                const two = try sb.constU32(2);
                const Inner = struct { x: vk_spv.Id, w: vk_spv.Id, acc: vk_spv.Id, row_base: vk_spv.Id, two: vk_spv.Id };
                const row_base = try sb.binOp(vk_spv.Op.i_mul, sb.t_u32, c.row, c.kp);
                try sb.emitFor(sb.c_u32_0, c.kp, sb.c_u32_1, Inner{ .x = c.x, .w = c.w, .acc = acc.id, .row_base = row_base, .two = two }, struct {
                    fn step(sb2: *vk_spv.Builder, k: vk_spv.Id, ic: Inner) std.mem.Allocator.Error!void {
                        const widx = try sb2.binOp(vk_spv.Op.i_add, sb2.t_u32, ic.row_base, k);
                        const pair = try sb2.loadHalfPair(ic.w, widx);
                        const x0_idx = try sb2.binOp(vk_spv.Op.i_mul, sb2.t_u32, k, ic.two);
                        const x1_idx = try sb2.binOp(vk_spv.Op.i_add, sb2.t_u32, x0_idx, sb2.c_u32_1);
                        const x0 = try sb2.loadBufF32(ic.x, x0_idx);
                        const x1 = try sb2.loadBufF32(ic.x, x1_idx);
                        const p0 = try sb2.binOp(vk_spv.Op.f_mul, sb2.t_f32, x0, pair.lo);
                        const p1 = try sb2.binOp(vk_spv.Op.f_mul, sb2.t_f32, x1, pair.hi);
                        const sum = try sb2.binOp(vk_spv.Op.f_add, sb2.t_f32, p0, p1);
                        const cur = try sb2.load(sb2.t_f32, ic.acc);
                        const nxt = try sb2.binOp(vk_spv.Op.f_add, sb2.t_f32, cur, sum);
                        try sb2.store(ic.acc, nxt);
                    }
                }.step);
                const final_val = try sb.load(sb.t_f32, acc.id);
                try sb.storeBufF32(c.y, c.row, final_val);
            }
        }.run);
        try bm.ret();
        const mv_spv = try bm.finish(gpa, 64, 1, 1);
        defer gpa.free(mv_spv);
        try out.flush();
        var mv_pipe = try ctx.createPipeline(mv_spv, 3, 8);
        defer mv_pipe.deinit(&ctx);

        const rows: usize = 64;
        const cols: usize = 128;
        var xv: [cols]f32 = undefined;
        var wf16: [rows * cols]f16 = undefined;
        var yv: [rows]f32 = @splat(0);
        for (&xv, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13);
        for (&wf16, 0..) |*v, i| v.* = @floatCast(@cos(@as(f32, @floatFromInt(i)) * 0.07));
        var dx = try ctx.createBuffer(xv.len * 4, false);
        defer dx.deinit(&ctx);
        var dw = try ctx.createBuffer(wf16.len * 2, false);
        defer dw.deinit(&ctx);
        var dy = try ctx.createBuffer(yv.len * 4, false);
        defer dy.deinit(&ctx);
        try dx.upload(&ctx, std.mem.sliceAsBytes(&xv));
        try dw.upload(&ctx, std.mem.sliceAsBytes(&wf16));

        const MvPc = extern struct { rows: u32, k_pairs: u32 };
        const mvpc: MvPc = .{ .rows = rows, .k_pairs = cols / 2 };
        try ctx.beginBatch();
        try ctx.dispatch(&mv_pipe, &.{ &dx, &dw, &dy }, std.mem.asBytes(&mvpc), (rows + 63) / 64, 1, 1);
        try ctx.endBatch();
        try dy.download(&ctx, std.mem.sliceAsBytes(&yv));

        var mv_err: f32 = 0;
        for (0..rows) |r| {
            var ref: f32 = 0;
            for (0..cols) |c| ref += xv[c] * @as(f32, @floatCast(wf16[r * cols + c]));
            mv_err = @max(mv_err, @abs(yv[r] - ref));
        }
        try out.print("matvec_f16 max_err={d:.6} ({d}x{d})\n", .{ mv_err, rows, cols });
        if (mv_err > 1e-3) return error.GpuTestFailed;

        // Verify workgroup-tiled gemm_f16 with non-multiple-of-64 dimensions and bias.
        const gemm_spv = try spindle.kernels.dense_f16.buildGemmF16(gpa);
        defer gpa.free(gemm_spv);
        var gemm_pipe = try ctx.createPipeline(gemm_spv, 4, 16);
        defer gemm_pipe.deinit(&ctx);

        const gm: usize = 70;
        const gn: usize = 75;
        const gk: usize = 48;
        var gx_host: [gm * gk]f32 = undefined;
        var gw_host: [gn * gk]f16 = undefined;
        var gb_host: [gn]f32 = undefined;
        var gy_host: [gm * gn]f32 = @splat(0);
        for (&gx_host, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.11);
        for (&gw_host, 0..) |*v, i| v.* = @floatCast(@cos(@as(f32, @floatFromInt(i)) * 0.05));
        for (&gb_host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.02 - 0.5;

        var d_gx = try ctx.createBuffer(gx_host.len * 4, false);
        defer d_gx.deinit(&ctx);
        var d_gw = try ctx.createBuffer(gw_host.len * 2, false);
        defer d_gw.deinit(&ctx);
        var d_gb = try ctx.createBuffer(gb_host.len * 4, false);
        defer d_gb.deinit(&ctx);
        var d_gy = try ctx.createBuffer(gy_host.len * 4, false);
        defer d_gy.deinit(&ctx);
        try d_gx.upload(&ctx, std.mem.sliceAsBytes(&gx_host));
        try d_gw.upload(&ctx, std.mem.sliceAsBytes(&gw_host));
        try d_gb.upload(&ctx, std.mem.sliceAsBytes(&gb_host));

        const GemmPc = extern struct { m: u32, n: u32, k: u32, has_bias: u32 };
        const gpc: GemmPc = .{ .m = gm, .n = gn, .k = gk, .has_bias = 1 };
        try ctx.beginBatch();
        try ctx.dispatch(&gemm_pipe, &.{ &d_gx, &d_gw, &d_gb, &d_gy }, std.mem.asBytes(&gpc), (gn + 63) / 64, (gm + 63) / 64, 1);
        try ctx.endBatch();
        try d_gy.download(&ctx, std.mem.sliceAsBytes(&gy_host));

        var gemm_err: f32 = 0;
        for (0..gm) |mi| {
            for (0..gn) |ni| {
                var ref: f32 = gb_host[ni];
                for (0..gk) |ki| ref += gx_host[mi * gk + ki] * @as(f32, @floatCast(gw_host[ni * gk + ki]));
                gemm_err = @max(gemm_err, @abs(gy_host[mi * gn + ni] - ref));
            }
        }
        try out.print("gemm_f16 max_err={d:.6} ({d}x{d}x{d})\n", .{ gemm_err, gm, gn, gk });
        if (gemm_err > 1e-3) return error.GpuTestFailed;

        // Verify Q4_K and Q6_K matvec kernels against CPU scalar references (testing 2D grid wrap too).
        const qn: usize = 37;
        const qk: usize = 512;
        const q_blocks: usize = qk / 256;
        const q_stride: u32 = 16;
        var qx_host: [qk]f32 = undefined;
        for (&qx_host, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.073);
        var d_qx = try ctx.createBuffer(qx_host.len * 4, false);
        defer d_qx.deinit(&ctx);
        try d_qx.upload(&ctx, std.mem.sliceAsBytes(&qx_host));
        var qy_host: [qn]f32 = @splat(0);
        var d_qy = try ctx.createBuffer(qy_host.len * 4, false);
        defer d_qy.deinit(&ctx);

        const QPc = extern struct { n: u32, k: u32, grid_x_stride: u32 };
        const qpc: QPc = .{ .n = qn, .k = qk, .grid_x_stride = q_stride };

        // Q4_K
        const q4_spv = try spindle.kernels.kquant.buildMatvecQ4K(gpa);
        defer gpa.free(q4_spv);
        var q4_pipe = try ctx.createPipeline(q4_spv, 3, 12);
        defer q4_pipe.deinit(&ctx);

        var q4_host: [qn * q_blocks]spindle.format.quant.Q4_KBlock = undefined;
        for (&q4_host, 0..) |*blk, i| {
            blk.d = @floatCast(@as(f32, 0.05) + @as(f32, @floatFromInt(i % 7)) * 0.01);
            blk.dmin = @floatCast(@as(f32, 0.02) + @as(f32, @floatFromInt(i % 5)) * 0.005);
            for (&blk.scales, 0..) |*s, si| s.* = @intCast((i * 19 + si * 37 + 11) & 0xFF);
            for (&blk.qs, 0..) |*q, qi| q.* = @intCast((i * 53 + qi * 17 + 5) & 0xFF);
        }
        var d_q4 = try ctx.createBuffer(std.mem.sliceAsBytes(&q4_host).len, false);
        defer d_q4.deinit(&ctx);
        try d_q4.upload(&ctx, std.mem.sliceAsBytes(&q4_host));

        try ctx.beginBatch();
        try ctx.dispatch(&q4_pipe, &.{ &d_qx, &d_q4, &d_qy }, std.mem.asBytes(&qpc), q_stride, (qn + q_stride - 1) / q_stride, 1);
        try ctx.endBatch();
        try d_qy.download(&ctx, std.mem.sliceAsBytes(&qy_host));

        var q4_err: f32 = 0;
        var q4_rel: f32 = 0;
        for (0..qn) |r| {
            var ref: f32 = 0;
            for (0..q_blocks) |bi| {
                ref += spindle.format.quant.dotQ4_KScalar(&q4_host[r * q_blocks + bi], qx_host[bi * 256 ..][0..256]);
            }
            const err = @abs(qy_host[r] - ref);
            q4_err = @max(q4_err, err);
            q4_rel = @max(q4_rel, err / @max(@abs(ref), 1.0));
        }
        try out.print("matvec_q4k max_err={d:.6} max_rel={d:.6} ({d}x{d})\n", .{ q4_err, q4_rel, qn, qk });
        if (q4_rel > 1e-4) return error.GpuTestFailed;

        // Q6_K (pad GPU buffer size to 4-byte multiple since 210 % 4 == 2).
        const q6_spv = try spindle.kernels.kquant.buildMatvecQ6K(gpa);
        defer gpa.free(q6_spv);
        var q6_pipe = try ctx.createPipeline(q6_spv, 3, 12);
        defer q6_pipe.deinit(&ctx);

        var q6_host: [qn * q_blocks]spindle.format.quant.Q6_KBlock = undefined;
        for (&q6_host, 0..) |*blk, i| {
            blk.d = @floatCast(@as(f32, 0.01) + @as(f32, @floatFromInt(i % 9)) * 0.004);
            for (&blk.ql, 0..) |*q, qi| q.* = @intCast((i * 41 + qi * 13 + 7) & 0xFF);
            for (&blk.qh, 0..) |*q, qi| q.* = @intCast((i * 29 + qi * 23 + 3) & 0xFF);
            for (&blk.scales, 0..) |*s, si| s.* = @intCast(@as(i32, @intCast((i * 7 + si * 11) % 31)) - 15);
        }
        const q6_raw = std.mem.sliceAsBytes(&q6_host);
        const q6_padded_len = (q6_raw.len + 3) & ~@as(usize, 3);
        var d_q6 = try ctx.createBuffer(q6_padded_len, false);
        defer d_q6.deinit(&ctx);
        try d_q6.upload(&ctx, q6_raw);

        try ctx.beginBatch();
        try ctx.dispatch(&q6_pipe, &.{ &d_qx, &d_q6, &d_qy }, std.mem.asBytes(&qpc), q_stride, (qn + q_stride - 1) / q_stride, 1);
        try ctx.endBatch();
        try d_qy.download(&ctx, std.mem.sliceAsBytes(&qy_host));

        var q6_err: f32 = 0;
        var q6_rel: f32 = 0;
        for (0..qn) |r| {
            var ref: f32 = 0;
            for (0..q_blocks) |bi| {
                ref += spindle.format.quant.dotQ6_KScalar(&q6_host[r * q_blocks + bi], qx_host[bi * 256 ..][0..256]);
            }
            const err = @abs(qy_host[r] - ref);
            q6_err = @max(q6_err, err);
            q6_rel = @max(q6_rel, err / @max(@abs(ref), 1.0));
        }
        try out.print("matvec_q6k max_err={d:.6} max_rel={d:.6} ({d}x{d})\n", .{ q6_err, q6_rel, qn, qk });
        if (q6_rel > 1e-4) return error.GpuTestFailed;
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
            try out.print("{s}: {d} blocks, embd={d}, heads={d}/{d}, experts={d} (used={d}), split={d}/{d}\n", .{
                arch.name(),
                moe.block_count,
                moe.n_embd,
                moe.n_head,
                moe.n_head_kv,
                moe.expert_count,
                moe.expert_used_count,
                moe.split_no + 1,
                moe.split_count,
            });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "transcribe")) {
        if (args.len < 4) {
            try out.print("usage: spindle transcribe <model.bin> <audio.wav>\n", .{});
            return;
        }
        const model_path = args[2];
        const wav_path = args[3];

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
        var asr = try spindle.models.encdec_asr.Model.load(gpa, io, model_path, null);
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
            try out.print("usage: spindle edit <model.gguf> <text>\n", .{});
            return;
        }
        const model_path = args[2];
        const raw_text = args[3];

        try out.print("loading {s} ...\n", .{model_path});
        try out.flush();
        const t0 = std.Io.Timestamp.now(io, .awake);
        var lm = try text_model.Model.load(gpa, io, model_path, null, chat_config);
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
