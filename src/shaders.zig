//! Single inventory for shader dumps, structural tests and live parity.
const std = @import("std");
const vk_spv = @import("vk/spv.zig");
const dense = @import("kernels/dense_f16.zig");
const quant = @import("kernels/kquant.zig");
const elem = @import("kernels/elementwise.zig");
const norm = @import("kernels/norm.zig");
const attn = @import("kernels/attention.zig");
const delta = @import("kernels/deltanet.zig");
const Allocator = std.mem.Allocator;

pub const Shader = struct {
    name: []const u8,
    build: *const fn (Allocator) Allocator.Error![]u32,
    bindings: u32,
    push_bytes: u32,
};

pub const all = [_]Shader{
    .{ .name = "vec_scale", .build = buildScale, .bindings = 2, .push_bytes = 8 },
    .{ .name = "matvec_f16", .build = buildMatvec, .bindings = 3, .push_bytes = 8 },
    .{ .name = "linear", .build = dense.buildLinearF16, .bindings = 4, .push_bytes = 16 },
    .{ .name = "gemm", .build = dense.buildGemmF16, .bindings = 4, .push_bytes = 16 },
    .{ .name = "conv1d", .build = dense.buildConv1dF16, .bindings = 4, .push_bytes = 24 },
    .{ .name = "embed_pos", .build = dense.buildEmbedPosF16, .bindings = 3, .push_bytes = 12 },
    .{ .name = "q4_k", .build = quant.buildMatvecQ4K, .bindings = 3, .push_bytes = 12 },
    .{ .name = "q6_k", .build = quant.buildMatvecQ6K, .bindings = 3, .push_bytes = 12 },
    .{ .name = "add_inplace", .build = elem.buildAddInplace, .bindings = 2, .push_bytes = 4 },
    .{ .name = "copy_kv", .build = elem.buildCopyKv, .bindings = 2, .push_bytes = 8 },
    .{ .name = "gelu", .build = elem.buildGeluInplace, .bindings = 1, .push_bytes = 4 },
    .{ .name = "swiglu", .build = elem.buildSwiGluMul, .bindings = 3, .push_bytes = 4 },
    .{ .name = "layer_norm", .build = norm.buildLayerNorm, .bindings = 4, .push_bytes = 12 },
    .{ .name = "rms_norm", .build = norm.buildRmsNorm, .bindings = 3, .push_bytes = 12 },
    .{ .name = "rms_norm_gated_silu", .build = norm.buildRmsNormGatedSilu, .bindings = 4, .push_bytes = 12 },
    .{ .name = "split_q_gate", .build = attn.buildSplitQGate, .bindings = 3, .push_bytes = 8 },
    .{ .name = "rope", .build = attn.buildRopePartial, .bindings = 1, .push_bytes = 20 },
    .{ .name = "mha", .build = attn.buildAttention, .bindings = 4, .push_bytes = 24 },
    .{ .name = "gqa", .build = attn.buildGqaAttnGated, .bindings = 5, .push_bytes = 24 },
    .{ .name = "ssm_conv1d_silu", .build = delta.buildSsmConv1dSilu, .bindings = 4, .push_bytes = 4 },
    .{ .name = "deltanet_step", .build = delta.buildDeltaNetStep, .bindings = 7, .push_bytes = 12 },
};

pub fn get(comptime name: []const u8) Shader {
    inline for (all) |shader| {
        if (comptime std.mem.eql(u8, name, shader.name)) return shader;
    }
    @compileError("unknown shader " ++ name);
}

pub fn dump(gpa: Allocator, io: std.Io, path: []const u8) !void {
    const dir = try std.Io.Dir.cwd().createDirPathOpen(io, path, .{});
    defer dir.close(io);
    for (all) |shader| {
        const words = try shader.build(gpa);
        defer gpa.free(words);
        var buf: [80]u8 = undefined;
        const file = try std.fmt.bufPrint(&buf, "{s}.spv", .{shader.name});
        try dir.writeFile(io, .{ .sub_path = file, .data = std.mem.sliceAsBytes(words) });
    }
}

fn buildScale(gpa: Allocator) Allocator.Error![]u32 {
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
    return b.finish(gpa, 64, 1, 1);
}

fn buildMatvec(gpa: Allocator) Allocator.Error![]u32 {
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
    return bm.finish(gpa, 64, 1, 1);
}

test "all shader headers and instruction result IDs match the SPIR-V 1.5 bound" {
    const t = std.testing;
    try t.expectEqual(21, all.len);
    for (all, 0..) |shader, i| {
        for (all[0..i]) |prev| try t.expect(!std.mem.eql(u8, shader.name, prev.name));
        const words = try shader.build(t.allocator);
        defer t.allocator.free(words);
        try t.expect(words.len > 5);
        try t.expectEqual(0x07230203, words[0]);
        try t.expectEqual(0x00010500, words[1]);
        try t.expectEqual(0, words[4]);
        var largest: u32 = 0;
        var pos: usize = 5;
        while (pos < words.len) {
            const len = words[pos] >> 16;
            const op: u16 = @truncate(words[pos]);
            try t.expect(len != 0 and len <= words.len - pos);
            // OpType*, OpExtInstImport and OpLabel have no result type.
            const result: usize = switch (op) {
                11, 19...33, 248 => 1,
                12, 41...43, 54, 59, 61, 65, 81, 109...199, 245 => 2,
                14...17, 56, 62, 71, 72, 224, 246, 247, 249, 250, 253 => 0,
                else => return error.UnrecognizedOpcode,
            };
            if (result != 0) {
                try t.expect(result < len);
                const id = words[pos + result];
                try t.expect(id > 0 and id < words[3]);
                largest = @max(id, largest);
            }
            pos += len;
        }
        try t.expectEqual(largest + 1, words[3]);
    }
}

test "dense bias pointers are formed in the true branch and both GELUs clamp before tanh" {
    const t = std.testing;
    inline for (.{ "linear", "gemm", "conv1d", "gelu" }) |name| {
        const words = try get(name).build(t.allocator);
        defer t.allocator.free(words);
        const dense_op = comptime std.mem.eql(u8, name, "linear") or std.mem.eql(u8, name, "gemm");
        var bias: u32 = 0;
        var true_label: u32 = 0;
        var label: u32 = 0;
        var lower: u32 = 0;
        var upper: u32 = 0;
        var checked: usize = 0;
        var i: usize = 5;
        while (i < words.len) : (i += words[i] >> 16) {
            const inst = words[i..][0 .. words[i] >> 16];
            switch (@as(u16, @truncate(inst[0]))) {
                vk_spv.Op.decorate => if (inst[2] == 33 and inst[3] == 2) {
                    bias = inst[1];
                },
                vk_spv.Op.branch_conditional => true_label = inst[2],
                vk_spv.Op.label => label = inst[1],
                vk_spv.Op.access_chain => if (dense_op and inst[3] == bias) {
                    try t.expect(label != 0 and label == true_label);
                    checked += 1;
                },
                vk_spv.Op.ext_inst => switch (inst[4]) {
                    40 => lower = inst[2],
                    37 => if (inst[5] == lower) {
                        upper = inst[2];
                    },
                    21 => if (!dense_op) {
                        try t.expect(upper != 0 and inst[5] == upper);
                        checked += 1;
                    },
                    else => {},
                },
                else => {},
            }
        }
        try t.expect(checked > 0);
    }
}
