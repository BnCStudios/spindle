//! Pure-Zig SPIR-V 1.5 Vulkan compute kernels for quantized GGUF (`Q4_K`, `Q6_K`) inference.
//!
//! Designed for `qwen35` (and any standard GGML K-quant model) with zero external shader compilers
//! and zero C/C++ dependencies. Both matvec kernels use 2D grid wrapping via `grid_x_stride` so large
//! output projections (e.g. `N = 248320` LM head) stay under Vulkan's 65535 per-axis workgroup limit.
const std = @import("std");
const spv = @import("../vk/spv.zig");
const Allocator = std.mem.Allocator;
const Builder = spv.Builder;
const Op = spv.Op;
const Id = spv.Id;

pub const DEFAULT_GRID_X_STRIDE: u32 = 32768;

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
