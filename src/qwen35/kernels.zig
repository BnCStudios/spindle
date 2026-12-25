//! Pure-Zig SPIR-V 1.5 Vulkan compute kernels for quantized GGUF (`Q4_K`, `Q6_K`) inference.
//!
//! Designed for `qwen35` (and any standard GGML K-quant model) with zero external shader compilers
//! and zero C/C++ dependencies. Both matvec kernels use 2D grid wrapping via `grid_x_stride` so large
//! output projections (e.g. `N = 248320` LM head) stay under Vulkan's 65535 per-axis workgroup limit.
const std = @import("std");
const spv = @import("../vk/spv.zig");
const rt = @import("../vk/runtime.zig");
const Allocator = std.mem.Allocator;
const Builder = spv.Builder;
const Op = spv.Op;
const Id = spv.Id;

pub const DEFAULT_GRID_X_STRIDE: u32 = 32768;

pub const Pipelines = struct {
    matvec_q4k: rt.Pipeline,
    matvec_q6k: rt.Pipeline,
    rmsnorm: rt.Pipeline,
    rmsnorm_gated_silu: rt.Pipeline,
    swiglu_mul: rt.Pipeline,
    add_inplace: rt.Pipeline,
    ssm_conv1d_silu: rt.Pipeline,
    deltanet_step: rt.Pipeline,
    split_q_gate: rt.Pipeline,
    rope_neox_partial: rt.Pipeline,
    copy_kv: rt.Pipeline,
    gqa_attn_gated: rt.Pipeline,

    pub fn init(gpa: Allocator, ctx: *rt.Context) !Pipelines {
        const s_q4 = try buildMatvecQ4K(gpa);
        defer gpa.free(s_q4);
        const s_q6 = try buildMatvecQ6K(gpa);
        defer gpa.free(s_q6);
        const s_rms = try buildRmsNorm(gpa);
        defer gpa.free(s_rms);
        const s_rmsg = try buildRmsNormGatedSilu(gpa);
        defer gpa.free(s_rmsg);
        const s_swi = try buildSwiGluMul(gpa);
        defer gpa.free(s_swi);
        const s_add = try buildAddInplace(gpa);
        defer gpa.free(s_add);
        const s_conv = try buildSsmConv1dSilu(gpa);
        defer gpa.free(s_conv);
        const s_dn = try buildDeltaNetStep(gpa);
        defer gpa.free(s_dn);
        const s_sqg = try buildSplitQGate(gpa);
        defer gpa.free(s_sqg);
        const s_rope = try buildRopeNeoxPartial(gpa);
        defer gpa.free(s_rope);
        const s_cp = try buildCopyKv(gpa);
        defer gpa.free(s_cp);
        const s_gqa = try buildGqaAttnGated(gpa);
        defer gpa.free(s_gqa);

        var p: Pipelines = undefined;
        p.matvec_q4k = try ctx.createPipeline(s_q4, 3, 12);
        errdefer p.matvec_q4k.deinit(ctx);
        p.matvec_q6k = try ctx.createPipeline(s_q6, 3, 12);
        errdefer p.matvec_q6k.deinit(ctx);
        p.rmsnorm = try ctx.createPipeline(s_rms, 3, 12);
        errdefer p.rmsnorm.deinit(ctx);
        p.rmsnorm_gated_silu = try ctx.createPipeline(s_rmsg, 4, 12);
        errdefer p.rmsnorm_gated_silu.deinit(ctx);
        p.swiglu_mul = try ctx.createPipeline(s_swi, 3, 4);
        errdefer p.swiglu_mul.deinit(ctx);
        p.add_inplace = try ctx.createPipeline(s_add, 2, 4);
        errdefer p.add_inplace.deinit(ctx);
        p.ssm_conv1d_silu = try ctx.createPipeline(s_conv, 4, 4);
        errdefer p.ssm_conv1d_silu.deinit(ctx);
        p.deltanet_step = try ctx.createPipeline(s_dn, 7, 12);
        errdefer p.deltanet_step.deinit(ctx);
        p.split_q_gate = try ctx.createPipeline(s_sqg, 3, 8);
        errdefer p.split_q_gate.deinit(ctx);
        p.rope_neox_partial = try ctx.createPipeline(s_rope, 1, 20);
        errdefer p.rope_neox_partial.deinit(ctx);
        p.copy_kv = try ctx.createPipeline(s_cp, 2, 8);
        errdefer p.copy_kv.deinit(ctx);
        p.gqa_attn_gated = try ctx.createPipeline(s_gqa, 5, 24);
        return p;
    }

    pub fn deinit(self: *Pipelines, ctx: *rt.Context) void {
        self.matvec_q4k.deinit(ctx);
        self.matvec_q6k.deinit(ctx);
        self.rmsnorm.deinit(ctx);
        self.rmsnorm_gated_silu.deinit(ctx);
        self.swiglu_mul.deinit(ctx);
        self.add_inplace.deinit(ctx);
        self.ssm_conv1d_silu.deinit(ctx);
        self.deltanet_step.deinit(ctx);
        self.split_q_gate.deinit(ctx);
        self.rope_neox_partial.deinit(ctx);
        self.copy_kv.deinit(ctx);
        self.gqa_attn_gated.deinit(ctx);
        self.* = undefined;
    }
};

fn emitReduce64(sb: *Builder, wg: Id, tid: Id) Allocator.Error!void {
    inline for ([_]u32{ 32, 16, 8, 4, 2, 1 }) |stride| {
        const s_c = try sb.constU32(stride);
        const active = try sb.binOp(Op.u_less_than, sb.t_bool, tid, s_c);
        const RCtx = struct { wg: Id, tid: Id, s: Id };
        try sb.emitIf(active, RCtx{ .wg = wg, .tid = tid, .s = s_c }, struct {
            fn addPair(sb2: *Builder, rc: RCtx) Allocator.Error!void {
                const a = try sb2.loadWgF32(rc.wg, rc.tid);
                const b_val = try sb2.loadWgF32(rc.wg, try sb2.binOp(Op.i_add, sb2.t_u32, rc.tid, rc.s));
                try sb2.storeWgF32(rc.wg, rc.tid, try sb2.binOp(Op.f_add, sb2.t_f32, a, b_val));
            }
        }.addPair);
        try sb.workgroupBarrier();
    }
}

/// Quantized `Q4_K` matrix-vector multiply: `Y[row] = dot(W_q4k[row, 0..K], X[0..K])`.
/// Bindings: 0=X(f32), 1=W(u32 packed bytes), 2=Y(f32).
/// Push (12B): `{ N: u32, K: u32, grid_x_stride: u32 }`.
/// `local_size = (64, 1, 1)`, Grid: `(min(N, grid_x_stride), ceil(N / grid_x_stride), 1)`.
pub fn buildMatvecQ4K(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const x_buf = try b.addStorageF32(0, 0);
    const w_buf = try b.addStorageU32(0, 1);
    const y_buf = try b.addStorageF32(0, 2);
    const wg = try b.addWorkgroupArray(b.t_f32, 64);
    _ = try b.addPushConstants(3);
    const n_dim = try b.loadPushU32(0);
    const k_dim = try b.loadPushU32(1);
    const grid_x_stride = try b.loadPushU32(2);

    const wx = try b.wid(0);
    const wy = try b.wid(1);
    const tid = try b.lid(0);
    const row = try b.binOp(Op.i_add, b.t_u32, try b.binOp(Op.i_mul, b.t_u32, wy, grid_x_stride), wx);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, row, n_dim);

    const Ctx = struct { x: Id, w: Id, y: Id, wg: Id, row: Id, tid: Id, k_dim: Id };
    try b.emitIf(ok, Ctx{ .x = x_buf, .w = w_buf, .y = y_buf, .wg = wg, .row = row, .tid = tid, .k_dim = k_dim }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const c2 = try sb.constU32(2);
            const c4 = try sb.constU32(4);
            const c5 = try sb.constU32(5);
            const c6 = try sb.constU32(6);
            const c16 = try sb.constU32(16);
            const c31 = try sb.constU32(31);
            const c32 = try sb.constU32(32);
            const c64 = try sb.constU32(64);
            const c144 = try sb.constU32(144);
            const c256 = try sb.constU32(256);
            const c0x0f = try sb.constU32(0x0F);
            const c0x3f = try sb.constU32(0x3F);
            const c0xffff = try sb.constU32(0xFFFF);

            const n_blocks = try sb.binOp(Op.shift_right_logical, sb.t_u32, c.k_dim, try sb.constU32(8));
            const row_blk_base = try sb.binOp(Op.i_mul, sb.t_u32, c.row, n_blocks);
            const chunk_half = try sb.binOp(Op.shift_right_logical, sb.t_u32, c.tid, c5);
            const l = try sb.binOp(Op.bitwise_and, sb.t_u32, c.tid, c31);

            const acc = try sb.localVar(sb.t_f32);
            try sb.store(acc.id, try sb.constF32(0.0));

            const BCtx = struct {
                c: Ctx,
                acc: Id,
                row_blk_base: Id,
                chunk_half: Id,
                l: Id,
                c2: Id,
                c4: Id,
                c6: Id,
                c16: Id,
                c32: Id,
                c64: Id,
                c144: Id,
                c256: Id,
                c0x0f: Id,
                c0x3f: Id,
                c0xffff: Id,
            };
            try sb.emitFor(sb.c_u32_0, n_blocks, sb.c_u32_1, BCtx{
                .c = c,
                .acc = acc.id,
                .row_blk_base = row_blk_base,
                .chunk_half = chunk_half,
                .l = l,
                .c2 = c2,
                .c4 = c4,
                .c6 = c6,
                .c16 = c16,
                .c32 = c32,
                .c64 = c64,
                .c144 = c144,
                .c256 = c256,
                .c0x0f = c0x0f,
                .c0x3f = c0x3f,
                .c0xffff = c0xffff,
            }, struct {
                fn stepBlk(sb2: *Builder, blk: Id, bc: BCtx) Allocator.Error!void {
                    const blk_byte = try sb2.binOp(Op.i_mul, sb2.t_u32, try sb2.binOp(Op.i_add, sb2.t_u32, bc.row_blk_base, blk), bc.c144);
                    const d_word = try sb2.loadBufU32(bc.c.w, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, blk_byte, bc.c2));
                    const d = try sb2.f16BitsToF32(try sb2.binOp(Op.bitwise_and, sb2.t_u32, d_word, bc.c0xffff));
                    const dmin = try sb2.f16BitsToF32(try sb2.binOp(Op.shift_right_logical, sb2.t_u32, d_word, bc.c16));
                    const sc_base = try sb2.binOp(Op.i_add, sb2.t_u32, blk_byte, bc.c4);
                    const x_blk = try sb2.binOp(Op.i_mul, sb2.t_u32, blk, bc.c256);

                    inline for (0..2) |pair| {
                        const j = if (pair == 0)
                            bc.chunk_half
                        else
                            try sb2.binOp(Op.i_add, sb2.t_u32, bc.c2, bc.chunk_half);
                        const is0 = try sb2.binOp(Op.i_mul, sb2.t_u32, j, bc.c2);
                        const is1 = try sb2.binOp(Op.i_add, sb2.t_u32, is0, sb2.c_u32_1);

                        const sc0_u: Id = if (pair == 0) sc0_b: {
                            break :sc0_b try sb2.binOp(Op.bitwise_and, sb2.t_u32, try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, is0)), bc.c0x3f);
                        } else sc0_b: {
                            const s_hi = try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, try sb2.binOp(Op.i_add, sb2.t_u32, is0, bc.c4)));
                            const s_lo = try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, try sb2.binOp(Op.i_sub, sb2.t_u32, is0, bc.c4)));
                            break :sc0_b try sb2.binOp(Op.bitwise_or, sb2.t_u32, try sb2.binOp(Op.bitwise_and, sb2.t_u32, s_hi, bc.c0x0f), try sb2.binOp(Op.shift_left_logical, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, s_lo, bc.c6), bc.c4));
                        };
                        const m0_u: Id = if (pair == 0) m0_b: {
                            break :m0_b try sb2.binOp(Op.bitwise_and, sb2.t_u32, try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, try sb2.binOp(Op.i_add, sb2.t_u32, is0, bc.c4))), bc.c0x3f);
                        } else m0_b: {
                            const s_hi = try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, try sb2.binOp(Op.i_add, sb2.t_u32, is0, bc.c4)));
                            const s_self = try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, is0));
                            break :m0_b try sb2.binOp(Op.bitwise_or, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, s_hi, bc.c4), try sb2.binOp(Op.shift_left_logical, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, s_self, bc.c6), bc.c4));
                        };
                        const sc1_u: Id = if (pair == 0) sc1_b: {
                            break :sc1_b try sb2.binOp(Op.bitwise_and, sb2.t_u32, try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, is1)), bc.c0x3f);
                        } else sc1_b: {
                            const s_hi = try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, try sb2.binOp(Op.i_add, sb2.t_u32, is1, bc.c4)));
                            const s_lo = try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, try sb2.binOp(Op.i_sub, sb2.t_u32, is1, bc.c4)));
                            break :sc1_b try sb2.binOp(Op.bitwise_or, sb2.t_u32, try sb2.binOp(Op.bitwise_and, sb2.t_u32, s_hi, bc.c0x0f), try sb2.binOp(Op.shift_left_logical, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, s_lo, bc.c6), bc.c4));
                        };
                        const m1_u: Id = if (pair == 0) m1_b: {
                            break :m1_b try sb2.binOp(Op.bitwise_and, sb2.t_u32, try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, try sb2.binOp(Op.i_add, sb2.t_u32, is1, bc.c4))), bc.c0x3f);
                        } else m1_b: {
                            const s_hi = try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, try sb2.binOp(Op.i_add, sb2.t_u32, is1, bc.c4)));
                            const s_self = try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, is1));
                            break :m1_b try sb2.binOp(Op.bitwise_or, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, s_hi, bc.c4), try sb2.binOp(Op.shift_left_logical, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, s_self, bc.c6), bc.c4));
                        };

                        const d1 = try sb2.binOp(Op.f_mul, sb2.t_f32, d, try sb2.unOp(Op.convert_u_to_f, sb2.t_f32, sc0_u));
                        const m1 = try sb2.binOp(Op.f_mul, sb2.t_f32, dmin, try sb2.unOp(Op.convert_u_to_f, sb2.t_f32, m0_u));
                        const d2 = try sb2.binOp(Op.f_mul, sb2.t_f32, d, try sb2.unOp(Op.convert_u_to_f, sb2.t_f32, sc1_u));
                        const m2 = try sb2.binOp(Op.f_mul, sb2.t_f32, dmin, try sb2.unOp(Op.convert_u_to_f, sb2.t_f32, m1_u));

                        const q_idx = try sb2.binOp(Op.i_add, sb2.t_u32, blk_byte, try sb2.binOp(Op.i_add, sb2.t_u32, bc.c16, try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, j, bc.c32), bc.l)));
                        const q_byte = try sb2.loadBufU8(bc.c.w, q_idx);
                        const lo_f = try sb2.unOp(Op.convert_u_to_f, sb2.t_f32, try sb2.binOp(Op.bitwise_and, sb2.t_u32, q_byte, bc.c0x0f));
                        const hi_f = try sb2.unOp(Op.convert_u_to_f, sb2.t_f32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, q_byte, bc.c4));

                        const x_base = try sb2.binOp(Op.i_add, sb2.t_u32, x_blk, try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, j, bc.c64), bc.l));
                        const x0 = try sb2.loadBufF32(bc.c.x, x_base);
                        const x1 = try sb2.loadBufF32(bc.c.x, try sb2.binOp(Op.i_add, sb2.t_u32, x_base, bc.c32));
                        const p0 = try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_sub, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, d1, lo_f), m1), x0);
                        const p1 = try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_sub, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, d2, hi_f), m2), x1);
                        const cur = try sb2.load(sb2.t_f32, bc.acc);
                        try sb2.store(bc.acc, try sb2.binOp(Op.f_add, sb2.t_f32, cur, try sb2.binOp(Op.f_add, sb2.t_f32, p0, p1)));
                    }
                }
            }.stepBlk);

            try sb.storeWgF32(c.wg, c.tid, try sb.load(sb.t_f32, acc.id));
            try sb.workgroupBarrier();
            try emitReduce64(sb, c.wg, c.tid);

            const is0 = try sb.binOp(Op.i_equal, sb.t_bool, c.tid, sb.c_u32_0);
            const OutCtx = struct { y: Id, row: Id, wg: Id };
            try sb.emitIf(is0, OutCtx{ .y = c.y, .row = c.row, .wg = c.wg }, struct {
                fn write(sb2: *Builder, oc: OutCtx) Allocator.Error!void {
                    try sb2.storeBufF32(oc.y, oc.row, try sb2.loadWgF32(oc.wg, sb2.c_u32_0));
                }
            }.write);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// Quantized `Q6_K` matrix-vector multiply: `Y[row] = dot(W_q6k[row, 0..K], X[0..K])`.
/// Bindings: 0=X(f32), 1=W(u32 packed bytes), 2=Y(f32).
/// Push (12B): `{ N: u32, K: u32, grid_x_stride: u32 }`.
/// `local_size = (64, 1, 1)`, Grid: `(min(N, grid_x_stride), ceil(N / grid_x_stride), 1)`.
pub fn buildMatvecQ6K(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const x_buf = try b.addStorageF32(0, 0);
    const w_buf = try b.addStorageU32(0, 1);
    const y_buf = try b.addStorageF32(0, 2);
    const wg = try b.addWorkgroupArray(b.t_f32, 64);
    _ = try b.addPushConstants(3);
    const n_dim = try b.loadPushU32(0);
    const k_dim = try b.loadPushU32(1);
    const grid_x_stride = try b.loadPushU32(2);

    const wx = try b.wid(0);
    const wy = try b.wid(1);
    const tid = try b.lid(0);
    const row = try b.binOp(Op.i_add, b.t_u32, try b.binOp(Op.i_mul, b.t_u32, wy, grid_x_stride), wx);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, row, n_dim);

    const Ctx = struct { x: Id, w: Id, y: Id, wg: Id, row: Id, tid: Id, k_dim: Id };
    try b.emitIf(ok, Ctx{ .x = x_buf, .w = w_buf, .y = y_buf, .wg = wg, .row = row, .tid = tid, .k_dim = k_dim }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const c2 = try sb.constU32(2);
            const c3 = try sb.constU32(3);
            const c4 = try sb.constU32(4);
            const c5 = try sb.constU32(5);
            const c6 = try sb.constU32(6);
            const c8 = try sb.constU32(8);
            const c31 = try sb.constU32(31);
            const c32 = try sb.constU32(32);
            const c64 = try sb.constU32(64);
            const c96 = try sb.constU32(96);
            const c128 = try sb.constU32(128);
            const c192 = try sb.constU32(192);
            const c208 = try sb.constU32(208);
            const c210 = try sb.constU32(210);
            const c256 = try sb.constU32(256);
            const c0x0f = try sb.constU32(0x0F);
            const c32f = try sb.constF32(32.0);

            const n_blocks = try sb.binOp(Op.shift_right_logical, sb.t_u32, c.k_dim, c8);
            const row_blk_base = try sb.binOp(Op.i_mul, sb.t_u32, c.row, n_blocks);
            const n128 = try sb.binOp(Op.shift_right_logical, sb.t_u32, c.tid, c5);
            const l = try sb.binOp(Op.bitwise_and, sb.t_u32, c.tid, c31);
            const is = try sb.binOp(Op.shift_right_logical, sb.t_u32, l, c4);

            const acc = try sb.localVar(sb.t_f32);
            try sb.store(acc.id, try sb.constF32(0.0));

            const BCtx = struct {
                c: Ctx,
                acc: Id,
                row_blk_base: Id,
                n128: Id,
                l: Id,
                is: Id,
                c2: Id,
                c3: Id,
                c4: Id,
                c6: Id,
                c8: Id,
                c32: Id,
                c64: Id,
                c96: Id,
                c128: Id,
                c192: Id,
                c208: Id,
                c210: Id,
                c256: Id,
                c0x0f: Id,
                c32f: Id,
            };
            try sb.emitFor(sb.c_u32_0, n_blocks, sb.c_u32_1, BCtx{
                .c = c,
                .acc = acc.id,
                .row_blk_base = row_blk_base,
                .n128 = n128,
                .l = l,
                .is = is,
                .c2 = c2,
                .c3 = c3,
                .c4 = c4,
                .c6 = c6,
                .c8 = c8,
                .c32 = c32,
                .c64 = c64,
                .c96 = c96,
                .c128 = c128,
                .c192 = c192,
                .c208 = c208,
                .c210 = c210,
                .c256 = c256,
                .c0x0f = c0x0f,
                .c32f = c32f,
            }, struct {
                fn stepBlk(sb2: *Builder, blk: Id, bc: BCtx) Allocator.Error!void {
                    const blk_byte = try sb2.binOp(Op.i_mul, sb2.t_u32, try sb2.binOp(Op.i_add, sb2.t_u32, bc.row_blk_base, blk), bc.c210);
                    const d = try sb2.f16BitsToF32(try sb2.loadBufU16Unaligned(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, blk_byte, bc.c208)));

                    const ql_off = try sb2.binOp(Op.i_add, sb2.t_u32, blk_byte, try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, bc.n128, bc.c64), bc.l));
                    const ql0 = try sb2.loadBufU8(bc.c.w, ql_off);
                    const ql1 = try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, ql_off, bc.c32));
                    const qh_off = try sb2.binOp(Op.i_add, sb2.t_u32, blk_byte, try sb2.binOp(Op.i_add, sb2.t_u32, bc.c128, try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, bc.n128, bc.c32), bc.l)));
                    const qh = try sb2.loadBufU8(bc.c.w, qh_off);

                    const sc_base = try sb2.binOp(Op.i_add, sb2.t_u32, blk_byte, try sb2.binOp(Op.i_add, sb2.t_u32, bc.c192, try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, bc.n128, bc.c8), bc.is)));

                    const q1_u = try sb2.binOp(Op.bitwise_or, sb2.t_u32, try sb2.binOp(Op.bitwise_and, sb2.t_u32, ql0, bc.c0x0f), try sb2.binOp(Op.shift_left_logical, sb2.t_u32, try sb2.binOp(Op.bitwise_and, sb2.t_u32, qh, bc.c3), bc.c4));
                    const q2_u = try sb2.binOp(Op.bitwise_or, sb2.t_u32, try sb2.binOp(Op.bitwise_and, sb2.t_u32, ql1, bc.c0x0f), try sb2.binOp(Op.shift_left_logical, sb2.t_u32, try sb2.binOp(Op.bitwise_and, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, qh, bc.c2), bc.c3), bc.c4));
                    const q3_u = try sb2.binOp(Op.bitwise_or, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, ql0, bc.c4), try sb2.binOp(Op.shift_left_logical, sb2.t_u32, try sb2.binOp(Op.bitwise_and, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, qh, bc.c4), bc.c3), bc.c4));
                    const q4_u = try sb2.binOp(Op.bitwise_or, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, ql1, bc.c4), try sb2.binOp(Op.shift_left_logical, sb2.t_u32, try sb2.binOp(Op.bitwise_and, sb2.t_u32, try sb2.binOp(Op.shift_right_logical, sb2.t_u32, qh, bc.c6), bc.c3), bc.c4));

                    const q1 = try sb2.binOp(Op.f_sub, sb2.t_f32, try sb2.unOp(Op.convert_u_to_f, sb2.t_f32, q1_u), bc.c32f);
                    const q2 = try sb2.binOp(Op.f_sub, sb2.t_f32, try sb2.unOp(Op.convert_u_to_f, sb2.t_f32, q2_u), bc.c32f);
                    const q3 = try sb2.binOp(Op.f_sub, sb2.t_f32, try sb2.unOp(Op.convert_u_to_f, sb2.t_f32, q3_u), bc.c32f);
                    const q4 = try sb2.binOp(Op.f_sub, sb2.t_f32, try sb2.unOp(Op.convert_u_to_f, sb2.t_f32, q4_u), bc.c32f);

                    const s1 = try sb2.i8FromU8ToF32(try sb2.loadBufU8(bc.c.w, sc_base));
                    const s2 = try sb2.i8FromU8ToF32(try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, bc.c2)));
                    const s3 = try sb2.i8FromU8ToF32(try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, bc.c4)));
                    const s4 = try sb2.i8FromU8ToF32(try sb2.loadBufU8(bc.c.w, try sb2.binOp(Op.i_add, sb2.t_u32, sc_base, bc.c6)));

                    const x_base = try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, blk, bc.c256), try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, bc.n128, bc.c128), bc.l));
                    const p1 = try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, s1, q1), try sb2.loadBufF32(bc.c.x, x_base));
                    const p2 = try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, s2, q2), try sb2.loadBufF32(bc.c.x, try sb2.binOp(Op.i_add, sb2.t_u32, x_base, bc.c32)));
                    const p3 = try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, s3, q3), try sb2.loadBufF32(bc.c.x, try sb2.binOp(Op.i_add, sb2.t_u32, x_base, bc.c64)));
                    const p4 = try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, s4, q4), try sb2.loadBufF32(bc.c.x, try sb2.binOp(Op.i_add, sb2.t_u32, x_base, bc.c96)));
                    const sum12 = try sb2.binOp(Op.f_add, sb2.t_f32, p1, p2);
                    const sum34 = try sb2.binOp(Op.f_add, sb2.t_f32, p3, p4);
                    const blk_sum = try sb2.binOp(Op.f_mul, sb2.t_f32, d, try sb2.binOp(Op.f_add, sb2.t_f32, sum12, sum34));
                    const cur = try sb2.load(sb2.t_f32, bc.acc);
                    try sb2.store(bc.acc, try sb2.binOp(Op.f_add, sb2.t_f32, cur, blk_sum));
                }
            }.stepBlk);

            try sb.storeWgF32(c.wg, c.tid, try sb.load(sb.t_f32, acc.id));
            try sb.workgroupBarrier();
            try emitReduce64(sb, c.wg, c.tid);

            const is0 = try sb.binOp(Op.i_equal, sb.t_bool, c.tid, sb.c_u32_0);
            const OutCtx = struct { y: Id, row: Id, wg: Id };
            try sb.emitIf(is0, OutCtx{ .y = c.y, .row = c.row, .wg = c.wg }, struct {
                fn write(sb2: *Builder, oc: OutCtx) Allocator.Error!void {
                    try sb2.storeBufF32(oc.y, oc.row, try sb2.loadWgF32(oc.wg, sb2.c_u32_0));
                }
            }.write);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

test "qwen35 Q4_K and Q6_K SPIR-V modules emit valid headers" {
    const gpa = std.testing.allocator;
    const s4 = try buildMatvecQ4K(gpa);
    defer gpa.free(s4);
    try std.testing.expectEqual(spv.MAGIC, s4[0]);
    try std.testing.expectEqual(spv.VERSION_1_5, s4[1]);
    try std.testing.expect(s4.len > 80);

    const s6 = try buildMatvecQ6K(gpa);
    defer gpa.free(s6);
    try std.testing.expectEqual(spv.MAGIC, s6[0]);
    try std.testing.expectEqual(spv.VERSION_1_5, s6[1]);
    try std.testing.expect(s6.len > 80);
}

fn emitSilu(sb: *Builder, x: Id) Allocator.Error!Id {
    const one = try sb.constF32(1.0);
    const neg_x = try sb.unOp(Op.f_negate, sb.t_f32, x);
    const sig = try sb.binOp(Op.f_div, sb.t_f32, one, try sb.binOp(Op.f_add, sb.t_f32, one, try sb.glsl1(sb.t_f32, .exp, neg_x)));
    return sb.binOp(Op.f_mul, sb.t_f32, x, sig);
}

fn emitSigmoid(sb: *Builder, x: Id) Allocator.Error!Id {
    const one = try sb.constF32(1.0);
    const neg_x = try sb.unOp(Op.f_negate, sb.t_f32, x);
    return sb.binOp(Op.f_div, sb.t_f32, one, try sb.binOp(Op.f_add, sb.t_f32, one, try sb.glsl1(sb.t_f32, .exp, neg_x)));
}

/// RMSNorm over `[rows, D]`: `Y[r, i] = X[r, i] * rsqrt(mean(X[r]^2) + eps) * W[i]`.
/// Bindings: 0=X, 1=W, 2=Y. Push (12B): `{ rows, D, eps }`. `local_size=(64,1,1)`, Grid `(rows,1,1)`.
pub fn buildRmsNorm(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const x_buf = try b.addStorageF32(0, 0);
    const w_buf = try b.addStorageF32(0, 1);
    const y_buf = try b.addStorageF32(0, 2);
    const wg = try b.addWorkgroupArray(b.t_f32, 64);
    _ = try b.addPushConstants(3);
    const rows = try b.loadPushU32(0);
    const d_dim = try b.loadPushU32(1);
    const eps = try b.loadPushF32(2);

    const row = try b.wid(0);
    const tid = try b.lid(0);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, row, rows);
    const Ctx = struct { x: Id, w: Id, y: Id, wg: Id, row: Id, tid: Id, d: Id, eps: Id };
    try b.emitIf(ok, Ctx{ .x = x_buf, .w = w_buf, .y = y_buf, .wg = wg, .row = row, .tid = tid, .d = d_dim, .eps = eps }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const c64 = try sb.constU32(64);
            const base = try sb.binOp(Op.i_mul, sb.t_u32, c.row, c.d);
            const acc = try sb.localVar(sb.t_f32);
            try sb.store(acc.id, try sb.constF32(0.0));
            const S = struct { x: Id, base: Id, acc: Id };
            try sb.emitFor(c.tid, c.d, c64, S{ .x = c.x, .base = base, .acc = acc.id }, struct {
                fn step(sb2: *Builder, i: Id, sc: S) Allocator.Error!void {
                    const v = try sb2.loadBufF32(sc.x, try sb2.binOp(Op.i_add, sb2.t_u32, sc.base, i));
                    try sb2.store(sc.acc, try sb2.binOp(Op.f_add, sb2.t_f32, try sb2.load(sb2.t_f32, sc.acc), try sb2.binOp(Op.f_mul, sb2.t_f32, v, v)));
                }
            }.step);
            try sb.storeWgF32(c.wg, c.tid, try sb.load(sb.t_f32, acc.id));
            try sb.workgroupBarrier();
            try emitReduce64(sb, c.wg, c.tid);

            const sum2 = try sb.loadWgF32(c.wg, sb.c_u32_0);
            const inv_d = try sb.binOp(Op.f_div, sb.t_f32, try sb.constF32(1.0), try sb.unOp(Op.convert_u_to_f, sb.t_f32, c.d));
            const inv_rms = try sb.binOp(Op.f_div, sb.t_f32, try sb.constF32(1.0), try sb.glsl1(sb.t_f32, .sqrt, try sb.binOp(Op.f_add, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, sum2, inv_d), c.eps)));

            const W = struct { x: Id, w: Id, y: Id, base: Id, inv_rms: Id };
            try sb.emitFor(c.tid, c.d, c64, W{ .x = c.x, .w = c.w, .y = c.y, .base = base, .inv_rms = inv_rms }, struct {
                fn step(sb2: *Builder, i: Id, wc: W) Allocator.Error!void {
                    const idx = try sb2.binOp(Op.i_add, sb2.t_u32, wc.base, i);
                    const v = try sb2.loadBufF32(wc.x, idx);
                    const wv = try sb2.loadBufF32(wc.w, i);
                    try sb2.storeBufF32(wc.y, idx, try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, v, wc.inv_rms), wv));
                }
            }.step);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// Per-head RMSNorm * SiLU(Z): `Y[r, i] = X[r, i] * inv_rms * W[i] * silu(Z[r, i])`.
/// Bindings: 0=X, 1=W[D], 2=Z, 3=Y. Push (12B): `{ rows, D, eps }`. `local_size=(64,1,1)`, Grid `(rows,1,1)`.
pub fn buildRmsNormGatedSilu(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const x_buf = try b.addStorageF32(0, 0);
    const w_buf = try b.addStorageF32(0, 1);
    const z_buf = try b.addStorageF32(0, 2);
    const y_buf = try b.addStorageF32(0, 3);
    const wg = try b.addWorkgroupArray(b.t_f32, 64);
    _ = try b.addPushConstants(3);
    const rows = try b.loadPushU32(0);
    const d_dim = try b.loadPushU32(1);
    const eps = try b.loadPushF32(2);

    const row = try b.wid(0);
    const tid = try b.lid(0);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, row, rows);
    const Ctx = struct { x: Id, w: Id, z: Id, y: Id, wg: Id, row: Id, tid: Id, d: Id, eps: Id };
    try b.emitIf(ok, Ctx{ .x = x_buf, .w = w_buf, .z = z_buf, .y = y_buf, .wg = wg, .row = row, .tid = tid, .d = d_dim, .eps = eps }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const c64 = try sb.constU32(64);
            const base = try sb.binOp(Op.i_mul, sb.t_u32, c.row, c.d);
            const acc = try sb.localVar(sb.t_f32);
            try sb.store(acc.id, try sb.constF32(0.0));
            const S = struct { x: Id, base: Id, acc: Id };
            try sb.emitFor(c.tid, c.d, c64, S{ .x = c.x, .base = base, .acc = acc.id }, struct {
                fn step(sb2: *Builder, i: Id, sc: S) Allocator.Error!void {
                    const v = try sb2.loadBufF32(sc.x, try sb2.binOp(Op.i_add, sb2.t_u32, sc.base, i));
                    try sb2.store(sc.acc, try sb2.binOp(Op.f_add, sb2.t_f32, try sb2.load(sb2.t_f32, sc.acc), try sb2.binOp(Op.f_mul, sb2.t_f32, v, v)));
                }
            }.step);
            try sb.storeWgF32(c.wg, c.tid, try sb.load(sb.t_f32, acc.id));
            try sb.workgroupBarrier();
            try emitReduce64(sb, c.wg, c.tid);

            const sum2 = try sb.loadWgF32(c.wg, sb.c_u32_0);
            const inv_d = try sb.binOp(Op.f_div, sb.t_f32, try sb.constF32(1.0), try sb.unOp(Op.convert_u_to_f, sb.t_f32, c.d));
            const inv_rms = try sb.binOp(Op.f_div, sb.t_f32, try sb.constF32(1.0), try sb.glsl1(sb.t_f32, .sqrt, try sb.binOp(Op.f_add, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, sum2, inv_d), c.eps)));

            const W = struct { x: Id, w: Id, z: Id, y: Id, base: Id, inv_rms: Id };
            try sb.emitFor(c.tid, c.d, c64, W{ .x = c.x, .w = c.w, .z = c.z, .y = c.y, .base = base, .inv_rms = inv_rms }, struct {
                fn step(sb2: *Builder, i: Id, wc: W) Allocator.Error!void {
                    const idx = try sb2.binOp(Op.i_add, sb2.t_u32, wc.base, i);
                    const v = try sb2.loadBufF32(wc.x, idx);
                    const wv = try sb2.loadBufF32(wc.w, i);
                    const zv = try sb2.loadBufF32(wc.z, idx);
                    const g = try emitSilu(sb2, zv);
                    try sb2.storeBufF32(wc.y, idx, try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, v, wc.inv_rms), wv), g));
                }
            }.step);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// `out[i] = silu(gate[i]) * up[i]`. Bindings: 0=gate, 1=up, 2=out. Push (4B): `{ n }`.
pub fn buildSwiGluMul(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const g_buf = try b.addStorageF32(0, 0);
    const u_buf = try b.addStorageF32(0, 1);
    const o_buf = try b.addStorageF32(0, 2);
    _ = try b.addPushConstants(1);
    const n = try b.loadPushU32(0);
    const i = try b.gid(0);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, i, n);
    const Ctx = struct { g: Id, u: Id, o: Id, i: Id };
    try b.emitIf(ok, Ctx{ .g = g_buf, .u = u_buf, .o = o_buf, .i = i }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const gv = try emitSilu(sb, try sb.loadBufF32(c.g, c.i));
            const uv = try sb.loadBufF32(c.u, c.i);
            try sb.storeBufF32(c.o, c.i, try sb.binOp(Op.f_mul, sb.t_f32, gv, uv));
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// `dst[i] += src[i]`. Bindings: 0=dst, 1=src. Push (4B): `{ n }`.
pub fn buildAddInplace(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const dst = try b.addStorageF32(0, 0);
    const src = try b.addStorageF32(0, 1);
    _ = try b.addPushConstants(1);
    const n = try b.loadPushU32(0);
    const i = try b.gid(0);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, i, n);
    const Ctx = struct { d: Id, s: Id, i: Id };
    try b.emitIf(ok, Ctx{ .d = dst, .s = src, .i = i }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            try sb.storeBufF32(c.d, c.i, try sb.binOp(Op.f_add, sb.t_f32, try sb.loadBufF32(c.d, c.i), try sb.loadBufF32(c.s, c.i)));
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// Causal depthwise conv1d (`k=4`) + state shift + SiLU for Qwen3.5 Gated DeltaNet.
/// `conv_state` layout: `[3, C]` (`s0=state[c]`, `s1=state[C+c]`, `s2=state[2*C+c]`).
/// `conv_w` layout (GGUF `[4, C]` row-major): `w[c*4 + k]`.
/// Bindings: 0=qkv, 1=conv_state, 2=conv_w, 3=out. Push (4B): `{ C }`.
pub fn buildSsmConv1dSilu(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const qkv = try b.addStorageF32(0, 0);
    const state = try b.addStorageF32(0, 1);
    const weight = try b.addStorageF32(0, 2);
    const out_b = try b.addStorageF32(0, 3);
    _ = try b.addPushConstants(1);
    const channels = try b.loadPushU32(0);
    const c_idx = try b.gid(0);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, c_idx, channels);
    const Ctx = struct { qkv: Id, st: Id, w: Id, o: Id, c: Id, ch: Id };
    try b.emitIf(ok, Ctx{ .qkv = qkv, .st = state, .w = weight, .o = out_b, .c = c_idx, .ch = channels }, struct {
        fn run(sb: *Builder, ctx: Ctx) Allocator.Error!void {
            const c2 = try sb.constU32(2);
            const c3 = try sb.constU32(3);
            const c4 = try sb.constU32(4);
            const idx1 = try sb.binOp(Op.i_add, sb.t_u32, ctx.ch, ctx.c);
            const idx2 = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, c2, ctx.ch), ctx.c);
            const s0 = try sb.loadBufF32(ctx.st, ctx.c);
            const s1 = try sb.loadBufF32(ctx.st, idx1);
            const s2 = try sb.loadBufF32(ctx.st, idx2);
            const x = try sb.loadBufF32(ctx.qkv, ctx.c);

            try sb.storeBufF32(ctx.st, ctx.c, s1);
            try sb.storeBufF32(ctx.st, idx1, s2);
            try sb.storeBufF32(ctx.st, idx2, x);

            const wb = try sb.binOp(Op.i_mul, sb.t_u32, ctx.c, c4);
            const p0 = try sb.binOp(Op.f_mul, sb.t_f32, s0, try sb.loadBufF32(ctx.w, wb));
            const p1 = try sb.binOp(Op.f_mul, sb.t_f32, s1, try sb.loadBufF32(ctx.w, try sb.binOp(Op.i_add, sb.t_u32, wb, sb.c_u32_1)));
            const p2 = try sb.binOp(Op.f_mul, sb.t_f32, s2, try sb.loadBufF32(ctx.w, try sb.binOp(Op.i_add, sb.t_u32, wb, c2)));
            const p3 = try sb.binOp(Op.f_mul, sb.t_f32, x, try sb.loadBufF32(ctx.w, try sb.binOp(Op.i_add, sb.t_u32, wb, c3)));
            const sum = try sb.binOp(Op.f_add, sb.t_f32, try sb.binOp(Op.f_add, sb.t_f32, p0, p1), try sb.binOp(Op.f_add, sb.t_f32, p2, p3));
            try sb.storeBufF32(ctx.o, ctx.c, try emitSilu(sb, sum));
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// One recurrent Gated DeltaNet step (`head_dim = 128`, `local_size = (64,1,1)`, Grid `(128, n_head, 1)`).
/// Bindings: 0=qkv_conv, 1=alpha, 2=beta_raw, 3=ssm_a, 4=dt_bias, 5=state_S, 6=y_out.
/// Push (12B): `{ n_head, head_dim, eps }`.
pub fn buildDeltaNetStep(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const qkv_b = try b.addStorageF32(0, 0);
    const alpha_b = try b.addStorageF32(0, 1);
    const beta_b = try b.addStorageF32(0, 2);
    const a_b = try b.addStorageF32(0, 3);
    const dt_b = try b.addStorageF32(0, 4);
    const st_b = try b.addStorageF32(0, 5);
    const y_b = try b.addStorageF32(0, 6);
    const wg = try b.addWorkgroupArray(b.t_f32, 64);
    _ = try b.addPushConstants(3);
    const n_head = try b.loadPushU32(0);
    const hd = try b.loadPushU32(1);
    const eps = try b.loadPushF32(2);

    const v_idx = try b.wid(0);
    const h = try b.wid(1);
    const tid = try b.lid(0);
    const ok = try b.binOp(Op.logical_and, b.t_bool, try b.binOp(Op.u_less_than, b.t_bool, v_idx, hd), try b.binOp(Op.u_less_than, b.t_bool, h, n_head));

    const Ctx = struct { qkv: Id, alpha: Id, beta: Id, a: Id, dt: Id, st: Id, y: Id, wg: Id, v_idx: Id, h: Id, tid: Id, n_head: Id, hd: Id, eps: Id };
    try b.emitIf(ok, Ctx{ .qkv = qkv_b, .alpha = alpha_b, .beta = beta_b, .a = a_b, .dt = dt_b, .st = st_b, .y = y_b, .wg = wg, .v_idx = v_idx, .h = h, .tid = tid, .n_head = n_head, .hd = hd, .eps = eps }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const c64 = try sb.constU32(64);
            const inner = try sb.binOp(Op.i_mul, sb.t_u32, c.n_head, c.hd); // 2048
            const h_off = try sb.binOp(Op.i_mul, sb.t_u32, c.h, c.hd);
            const k0 = c.tid;
            const k1 = try sb.binOp(Op.i_add, sb.t_u32, c.tid, c64);

            // Load Q[h, k0/k1] and K[h, k0/k1].
            const q0_raw = try sb.loadBufF32(c.qkv, try sb.binOp(Op.i_add, sb.t_u32, h_off, k0));
            const q1_raw = try sb.loadBufF32(c.qkv, try sb.binOp(Op.i_add, sb.t_u32, h_off, k1));
            const k_base = try sb.binOp(Op.i_add, sb.t_u32, inner, h_off);
            const k0_raw = try sb.loadBufF32(c.qkv, try sb.binOp(Op.i_add, sb.t_u32, k_base, k0));
            const k1_raw = try sb.loadBufF32(c.qkv, try sb.binOp(Op.i_add, sb.t_u32, k_base, k1));

            // L2 normalize Q (scaled by 1/sqrt(128)) and K.
            try sb.storeWgF32(c.wg, c.tid, try sb.binOp(Op.f_add, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, q0_raw, q0_raw), try sb.binOp(Op.f_mul, sb.t_f32, q1_raw, q1_raw)));
            try sb.workgroupBarrier();
            try emitReduce64(sb, c.wg, c.tid);
            const q_norm = try sb.glsl1(sb.t_f32, .sqrt, try sb.binOp(Op.f_add, sb.t_f32, try sb.loadWgF32(c.wg, sb.c_u32_0), c.eps));
            const inv_q = try sb.binOp(Op.f_div, sb.t_f32, try sb.constF32(0.0883883476), q_norm);
            const q0 = try sb.binOp(Op.f_mul, sb.t_f32, q0_raw, inv_q);
            const q1 = try sb.binOp(Op.f_mul, sb.t_f32, q1_raw, inv_q);
            try sb.workgroupBarrier();

            try sb.storeWgF32(c.wg, c.tid, try sb.binOp(Op.f_add, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, k0_raw, k0_raw), try sb.binOp(Op.f_mul, sb.t_f32, k1_raw, k1_raw)));
            try sb.workgroupBarrier();
            try emitReduce64(sb, c.wg, c.tid);
            const k_norm = try sb.glsl1(sb.t_f32, .sqrt, try sb.binOp(Op.f_add, sb.t_f32, try sb.loadWgF32(c.wg, sb.c_u32_0), c.eps));
            const inv_k = try sb.binOp(Op.f_div, sb.t_f32, try sb.constF32(1.0), k_norm);
            const kk0 = try sb.binOp(Op.f_mul, sb.t_f32, k0_raw, inv_k);
            const kk1 = try sb.binOp(Op.f_mul, sb.t_f32, k1_raw, inv_k);
            try sb.workgroupBarrier();

            // Decay = exp(ssm_a[h] * softplus(alpha[h] + dt_bias[h])), beta = sigmoid(beta_raw[h]).
            const u = try sb.binOp(Op.f_add, sb.t_f32, try sb.loadBufF32(c.alpha, c.h), try sb.loadBufF32(c.dt, c.h));
            const gt20 = try sb.binOp(Op.f_ord_greater_than, sb.t_bool, u, try sb.constF32(20.0));
            const sp = try sb.select(sb.t_f32, gt20, u, try sb.glsl1(sb.t_f32, .log, try sb.binOp(Op.f_add, sb.t_f32, try sb.constF32(1.0), try sb.glsl1(sb.t_f32, .exp, u))));
            const decay = try sb.glsl1(sb.t_f32, .exp, try sb.binOp(Op.f_mul, sb.t_f32, try sb.loadBufF32(c.a, c.h), sp));
            const beta = try emitSigmoid(sb, try sb.loadBufF32(c.beta, c.h));

            // State index: S[h, v_idx, k] = ((h * hd) + v_idx) * hd + k.
            const st_base = try sb.binOp(Op.i_mul, sb.t_u32, try sb.binOp(Op.i_add, sb.t_u32, h_off, c.v_idx), c.hd);
            const s0_idx = try sb.binOp(Op.i_add, sb.t_u32, st_base, k0);
            const s1_idx = try sb.binOp(Op.i_add, sb.t_u32, st_base, k1);
            const s0_d = try sb.binOp(Op.f_mul, sb.t_f32, try sb.loadBufF32(c.st, s0_idx), decay);
            const s1_d = try sb.binOp(Op.f_mul, sb.t_f32, try sb.loadBufF32(c.st, s1_idx), decay);

            // v_pred = dot(s_d, k), delta = beta * (v[h, v_idx] - v_pred).
            try sb.storeWgF32(c.wg, c.tid, try sb.binOp(Op.f_add, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, s0_d, kk0), try sb.binOp(Op.f_mul, sb.t_f32, s1_d, kk1)));
            try sb.workgroupBarrier();
            try emitReduce64(sb, c.wg, c.tid);
            const v_pred = try sb.loadWgF32(c.wg, sb.c_u32_0);
            const v_off = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_add, sb.t_u32, inner, inner), try sb.binOp(Op.i_add, sb.t_u32, h_off, c.v_idx));
            const v_val = try sb.loadBufF32(c.qkv, v_off);
            const delta = try sb.binOp(Op.f_mul, sb.t_f32, beta, try sb.binOp(Op.f_sub, sb.t_f32, v_val, v_pred));
            try sb.workgroupBarrier();

            const s0_n = try sb.binOp(Op.f_add, sb.t_f32, s0_d, try sb.binOp(Op.f_mul, sb.t_f32, delta, kk0));
            const s1_n = try sb.binOp(Op.f_add, sb.t_f32, s1_d, try sb.binOp(Op.f_mul, sb.t_f32, delta, kk1));
            try sb.storeBufF32(c.st, s0_idx, s0_n);
            try sb.storeBufF32(c.st, s1_idx, s1_n);

            // y = dot(s_n, q).
            try sb.storeWgF32(c.wg, c.tid, try sb.binOp(Op.f_add, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, s0_n, q0), try sb.binOp(Op.f_mul, sb.t_f32, s1_n, q1)));
            try sb.workgroupBarrier();
            try emitReduce64(sb, c.wg, c.tid);

            const is0 = try sb.binOp(Op.i_equal, sb.t_bool, c.tid, sb.c_u32_0);
            const OutCtx = struct { y: Id, idx: Id, wg: Id };
            try sb.emitIf(is0, OutCtx{ .y = c.y, .idx = try sb.binOp(Op.i_add, sb.t_u32, h_off, c.v_idx), .wg = c.wg }, struct {
                fn write(sb2: *Builder, oc: OutCtx) Allocator.Error!void {
                    try sb2.storeBufF32(oc.y, oc.idx, try sb2.loadWgF32(oc.wg, sb2.c_u32_0));
                }
            }.write);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// Splits interleaved `[n_head, 2 * hd]` Q+Gate projection into separate `q_out` and `gate_out`.
/// Bindings: 0=q_full, 1=q_out, 2=gate_out. Push (8B): `{ n_head, hd }`.
pub fn buildSplitQGate(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const qf = try b.addStorageF32(0, 0);
    const qo = try b.addStorageF32(0, 1);
    const go = try b.addStorageF32(0, 2);
    _ = try b.addPushConstants(2);
    const n_head = try b.loadPushU32(0);
    const hd = try b.loadPushU32(1);
    const i = try b.gid(0);
    const total = try b.binOp(Op.i_mul, b.t_u32, n_head, hd);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, i, total);
    const Ctx = struct { qf: Id, qo: Id, go: Id, i: Id, hd: Id };
    try b.emitIf(ok, Ctx{ .qf = qf, .qo = qo, .go = go, .i = i, .hd = hd }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const c2 = try sb.constU32(2);
            const h = try sb.binOp(Op.u_div, sb.t_u32, c.i, c.hd);
            const d = try sb.binOp(Op.u_mod, sb.t_u32, c.i, c.hd);
            const base = try sb.binOp(Op.i_mul, sb.t_u32, h, try sb.binOp(Op.i_mul, sb.t_u32, c2, c.hd));
            try sb.storeBufF32(c.qo, c.i, try sb.loadBufF32(c.qf, try sb.binOp(Op.i_add, sb.t_u32, base, d)));
            try sb.storeBufF32(c.go, c.i, try sb.loadBufF32(c.qf, try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_add, sb.t_u32, base, c.hd), d)));
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// Partial NeoX RoPE in-place over first `rotary_dim` elements of each head (`local_size=(32,1,1)`, Grid `(n_head,1,1)`).
/// Binding: 0=buf. Push (20B): `{ n_head, hd, rotary_dim, pos, freq_base_f32 }`.
pub fn buildRopeNeoxPartial(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const buf = try b.addStorageF32(0, 0);
    _ = try b.addPushConstants(5);
    const n_head = try b.loadPushU32(0);
    const hd = try b.loadPushU32(1);
    const rotary_dim = try b.loadPushU32(2);
    const pos = try b.loadPushU32(3);
    const freq_base = try b.loadPushF32(4);

    const h = try b.wid(0);
    const i = try b.lid(0);
    const half = try b.binOp(Op.shift_right_logical, b.t_u32, rotary_dim, b.c_u32_1);
    const ok = try b.binOp(Op.logical_and, b.t_bool, try b.binOp(Op.u_less_than, b.t_bool, h, n_head), try b.binOp(Op.u_less_than, b.t_bool, i, half));
    const Ctx = struct { buf: Id, h: Id, i: Id, hd: Id, rdim: Id, half: Id, pos: Id, fb: Id };
    try b.emitIf(ok, Ctx{ .buf = buf, .h = h, .i = i, .hd = hd, .rdim = rotary_dim, .half = half, .pos = pos, .fb = freq_base }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const neg2 = try sb.constF32(-2.0);
            const exp_v = try sb.binOp(Op.f_div, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, neg2, try sb.unOp(Op.convert_u_to_f, sb.t_f32, c.i)), try sb.unOp(Op.convert_u_to_f, sb.t_f32, c.rdim));
            const inv_freq = try sb.glsl2(sb.t_f32, .pow, c.fb, exp_v);
            const theta = try sb.binOp(Op.f_mul, sb.t_f32, try sb.unOp(Op.convert_u_to_f, sb.t_f32, c.pos), inv_freq);
            const cs = try sb.glsl1(sb.t_f32, .cos, theta);
            const sn = try sb.glsl1(sb.t_f32, .sin, theta);
            const base = try sb.binOp(Op.i_mul, sb.t_u32, c.h, c.hd);
            const idx0 = try sb.binOp(Op.i_add, sb.t_u32, base, c.i);
            const idx1 = try sb.binOp(Op.i_add, sb.t_u32, idx0, c.half);
            const x0 = try sb.loadBufF32(c.buf, idx0);
            const x1 = try sb.loadBufF32(c.buf, idx1);
            try sb.storeBufF32(c.buf, idx0, try sb.binOp(Op.f_sub, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, x0, cs), try sb.binOp(Op.f_mul, sb.t_f32, x1, sn)));
            try sb.storeBufF32(c.buf, idx1, try sb.binOp(Op.f_add, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, x0, sn), try sb.binOp(Op.f_mul, sb.t_f32, x1, cs)));
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 32, 1, 1);
}

/// Copies `src[0..D]` into `dst[pos * D .. pos * D + D]`.
/// Bindings: 0=src, 1=dst. Push (8B): `{ D, pos }`.
pub fn buildCopyKv(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const src = try b.addStorageF32(0, 0);
    const dst = try b.addStorageF32(0, 1);
    _ = try b.addPushConstants(2);
    const d_dim = try b.loadPushU32(0);
    const pos = try b.loadPushU32(1);
    const d = try b.gid(0);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, d, d_dim);
    const Ctx = struct { src: Id, dst: Id, d_dim: Id, pos: Id, d: Id };
    try b.emitIf(ok, Ctx{ .src = src, .dst = dst, .d_dim = d_dim, .pos = pos, .d = d }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const dst_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, c.pos, c.d_dim), c.d);
            try sb.storeBufF32(c.dst, dst_idx, try sb.loadBufF32(c.src, c.d));
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// Single-token GQA attention with sigmoid output gate (`head_dim = 256`, `local_size=(64,1,1)`, Grid `(n_head,1,1)`).
/// Each thread handles 4 dims (`tid, tid+64, tid+128, tid+192`).
/// Bindings: 0=Q, 1=K_cache, 2=V_cache, 3=Gate, 4=Out. Push (24B): `{ kv_len, n_head, n_kv_head, hd, scale_f32, _pad }`.
pub fn buildGqaAttnGated(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const q_buf = try b.addStorageF32(0, 0);
    const k_buf = try b.addStorageF32(0, 1);
    const v_buf = try b.addStorageF32(0, 2);
    const g_buf = try b.addStorageF32(0, 3);
    const o_buf = try b.addStorageF32(0, 4);
    const wg = try b.addWorkgroupArray(b.t_f32, 64);
    _ = try b.addPushConstants(6);
    const kv_len = try b.loadPushU32(0);
    const n_head = try b.loadPushU32(1);
    const n_kv_head = try b.loadPushU32(2);
    const hd = try b.loadPushU32(3);
    const scale = try b.loadPushF32(4);

    const h = try b.wid(0);
    const tid = try b.lid(0);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, h, n_head);
    const Ctx = struct { q: Id, k: Id, v: Id, g: Id, o: Id, wg: Id, kv_len: Id, n_head: Id, n_kv: Id, hd: Id, scale: Id, h: Id, tid: Id };
    try b.emitIf(ok, Ctx{ .q = q_buf, .k = k_buf, .v = v_buf, .g = g_buf, .o = o_buf, .wg = wg, .kv_len = kv_len, .n_head = n_head, .n_kv = n_kv_head, .hd = hd, .scale = scale, .h = h, .tid = tid }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const zero = try sb.constF32(0.0);
            const g_ratio = try sb.binOp(Op.u_div, sb.t_u32, c.n_head, c.n_kv);
            const kv_h = try sb.binOp(Op.u_div, sb.t_u32, c.h, g_ratio);
            const kv_stride = try sb.binOp(Op.i_mul, sb.t_u32, c.n_kv, c.hd);
            const q_base = try sb.binOp(Op.i_mul, sb.t_u32, c.h, c.hd);
            const kv_h_off = try sb.binOp(Op.i_mul, sb.t_u32, kv_h, c.hd);

            var qv: [4]Id = undefined;
            var acc: [4]Id = undefined;
            inline for (0..4) |j| {
                const off = try sb.constU32(@intCast(j * 64));
                const d = try sb.binOp(Op.i_add, sb.t_u32, c.tid, off);
                qv[j] = try sb.loadBufF32(c.q, try sb.binOp(Op.i_add, sb.t_u32, q_base, d));
                const av = try sb.localVar(sb.t_f32);
                try sb.store(av.id, zero);
                acc[j] = av.id;
            }
            const m_var = try sb.localVar(sb.t_f32);
            const l_var = try sb.localVar(sb.t_f32);
            try sb.store(m_var.id, try sb.constF32(-1.0e30));
            try sb.store(l_var.id, zero);

            const LCtx = struct { c: Ctx, kv_stride: Id, kv_h_off: Id, qv: [4]Id, acc: [4]Id, m_var: Id, l_var: Id };
            try sb.emitFor(sb.c_u32_0, c.kv_len, sb.c_u32_1, LCtx{ .c = c, .kv_stride = kv_stride, .kv_h_off = kv_h_off, .qv = qv, .acc = acc, .m_var = m_var.id, .l_var = l_var.id }, struct {
                fn step(sb2: *Builder, kj: Id, lc: LCtx) Allocator.Error!void {
                    const kb = try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, kj, lc.kv_stride), lc.kv_h_off);
                    var kv: [4]Id = undefined;
                    var vv: [4]Id = undefined;
                    inline for (0..4) |j| {
                        const off = try sb2.constU32(@intCast(j * 64));
                        const idx = try sb2.binOp(Op.i_add, sb2.t_u32, kb, try sb2.binOp(Op.i_add, sb2.t_u32, lc.c.tid, off));
                        kv[j] = try sb2.loadBufF32(lc.c.k, idx);
                        vv[j] = try sb2.loadBufF32(lc.c.v, idx);
                    }
                    const d0 = try sb2.binOp(Op.f_mul, sb2.t_f32, lc.qv[0], kv[0]);
                    const d1 = try sb2.binOp(Op.f_mul, sb2.t_f32, lc.qv[1], kv[1]);
                    const d2 = try sb2.binOp(Op.f_mul, sb2.t_f32, lc.qv[2], kv[2]);
                    const d3 = try sb2.binOp(Op.f_mul, sb2.t_f32, lc.qv[3], kv[3]);
                    const dot_p = try sb2.binOp(Op.f_add, sb2.t_f32, try sb2.binOp(Op.f_add, sb2.t_f32, d0, d1), try sb2.binOp(Op.f_add, sb2.t_f32, d2, d3));
                    try sb2.storeWgF32(lc.c.wg, lc.c.tid, dot_p);
                    try sb2.workgroupBarrier();
                    try emitReduce64(sb2, lc.c.wg, lc.c.tid);

                    const score = try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.loadWgF32(lc.c.wg, sb2.c_u32_0), lc.c.scale);
                    const m_old = try sb2.load(sb2.t_f32, lc.m_var);
                    const m_new = try sb2.glsl2(sb2.t_f32, .f_max, m_old, score);
                    const alpha = try sb2.glsl1(sb2.t_f32, .exp, try sb2.binOp(Op.f_sub, sb2.t_f32, m_old, m_new));
                    const p = try sb2.glsl1(sb2.t_f32, .exp, try sb2.binOp(Op.f_sub, sb2.t_f32, score, m_new));
                    try sb2.store(lc.l_var, try sb2.binOp(Op.f_add, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.load(sb2.t_f32, lc.l_var), alpha), p));
                    inline for (0..4) |j| {
                        const na = try sb2.binOp(Op.f_add, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.load(sb2.t_f32, lc.acc[j]), alpha), try sb2.binOp(Op.f_mul, sb2.t_f32, p, vv[j]));
                        try sb2.store(lc.acc[j], na);
                    }
                    try sb2.store(lc.m_var, m_new);
                    try sb2.workgroupBarrier();
                }
            }.step);

            const l_val = try sb.load(sb.t_f32, l_var.id);
            inline for (0..4) |j| {
                const off = try sb.constU32(@intCast(j * 64));
                const idx = try sb.binOp(Op.i_add, sb.t_u32, q_base, try sb.binOp(Op.i_add, sb.t_u32, c.tid, off));
                const attn_v = try sb.binOp(Op.f_div, sb.t_f32, try sb.load(sb.t_f32, acc[j]), l_val);
                const gate_v = try emitSigmoid(sb, try sb.loadBufF32(c.g, idx));
                try sb.storeBufF32(c.o, idx, try sb.binOp(Op.f_mul, sb.t_f32, attn_v, gate_v));
            }
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}
