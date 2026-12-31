//! Pure-Zig SPIR-V 1.5 Vulkan compute pipelines for FP16 inference.
//!
//! Zero external shader compilers, zero C/C++, zero 16-bit storage extensions required.
//! All FP16 weights are decoded via pure bit-math `spv.Builder.f16BitsToF32` (immune to driver `UnpackHalf2x16` quirks).
const std = @import("std");
const spv = @import("../vk/spv.zig");
const sl = @import("../vk/sl.zig");
const Allocator = std.mem.Allocator;
const Builder = spv.Builder;
const Op = spv.Op;
const Id = spv.Id;

pub fn validateK(k: u32) !void {
    if (k == 0 or k % 2 != 0) return error.InvalidK;
}

fn optionalBias(b: *Builder, enabled: Id, buf: Id, index: Id) Allocator.Error!Id {
    const slot = try b.localVar(b.t_f32);
    try b.store(slot.id, try b.constF32(0));
    const Bias = struct { slot: Id, buf: Id, index: Id };
    try b.emitIf(enabled, Bias{ .slot = slot.id, .buf = buf, .index = index }, struct {
        fn load(sb: *Builder, c: Bias) Allocator.Error!void {
            try sb.store(c.slot, try sb.loadBufF32(c.buf, c.index));
        }
    }.load);
    return b.load(b.t_f32, slot.id);
}

/// `Y[m, n] = (has_bias != 0 ? B[n] : 0) + sum_{k=0..K-1} X[m, k] * f32(W_f16[n, k])`
/// Bindings: 0=X(f32), 1=W(u32 packed f16), 2=B(f32), 3=Y(f32).
/// Push (16B): `{ M: u32, N: u32, K: u32, has_bias: u32 }`. Grid: `(ceil(N/64), M, 1)`.
pub fn buildLinearF16(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const x_buf = try b.addStorageF32(0, 0);
    const w_buf = try b.addStorageU32(0, 1);
    const b_buf = try b.addStorageF32(0, 2);
    const y_buf = try b.addStorageF32(0, 3);
    _ = try b.addPushConstants(4);
    const m_dim = try b.loadPushU32(0);
    const n_dim = try b.loadPushU32(1);
    const k_dim = try b.loadPushU32(2);
    const has_bias = try b.loadPushU32(3);

    const n_idx = try b.gid(0);
    const m_idx = try b.gid(1);
    const ok_n = try b.binOp(Op.u_less_than, b.t_bool, n_idx, n_dim);
    const ok_m = try b.binOp(Op.u_less_than, b.t_bool, m_idx, m_dim);
    const ok = try b.binOp(Op.logical_and, b.t_bool, ok_n, ok_m);

    const Ctx = struct { x: Id, w: Id, b: Id, y: Id, m: Id, n: Id, n_dim: Id, k_dim: Id, has_bias: Id };
    try b.emitIf(ok, Ctx{ .x = x_buf, .w = w_buf, .b = b_buf, .y = y_buf, .m = m_idx, .n = n_idx, .n_dim = n_dim, .k_dim = k_dim, .has_bias = has_bias }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const acc = try sb.localVar(sb.t_f32);
            const use_b = try sb.binOp(Op.i_not_equal, sb.t_bool, c.has_bias, sb.c_u32_0);
            try sb.store(acc.id, try optionalBias(sb, use_b, c.b, c.n));

            const k_pairs = try sb.binOp(Op.shift_right_logical, sb.t_u32, c.k_dim, sb.c_u32_1);
            const x_base = try sb.binOp(Op.i_mul, sb.t_u32, c.m, c.k_dim);
            const w_base = try sb.binOp(Op.i_mul, sb.t_u32, c.n, k_pairs);
            const two = try sb.constU32(2);

            const Inner = struct { x: Id, w: Id, acc: Id, xb: Id, wb: Id, two: Id };
            try sb.emitFor(sb.c_u32_0, k_pairs, sb.c_u32_1, Inner{ .x = c.x, .w = c.w, .acc = acc.id, .xb = x_base, .wb = w_base, .two = two }, struct {
                fn step(sb2: *Builder, kp: Id, ic: Inner) Allocator.Error!void {
                    const pair = try sb2.loadHalfPair(ic.w, try sb2.binOp(Op.i_add, sb2.t_u32, ic.wb, kp));
                    const k0 = try sb2.binOp(Op.i_add, sb2.t_u32, ic.xb, try sb2.binOp(Op.i_mul, sb2.t_u32, kp, ic.two));
                    const k1 = try sb2.binOp(Op.i_add, sb2.t_u32, k0, sb2.c_u32_1);
                    const p0 = try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.loadBufF32(ic.x, k0), pair.lo);
                    const p1 = try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.loadBufF32(ic.x, k1), pair.hi);
                    const cur = try sb2.load(sb2.t_f32, ic.acc);
                    try sb2.store(ic.acc, try sb2.binOp(Op.f_add, sb2.t_f32, cur, try sb2.binOp(Op.f_add, sb2.t_f32, p0, p1)));
                }
            }.step);

            const y_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, c.m, c.n_dim), c.n);
            try sb.storeBufF32(c.y, y_idx, try sb.load(sb.t_f32, acc.id));
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// Workgroup-tiled FP16 GEMM (`BM=64, BN=64, BK=16`, `local_size=(16, 16, 1)`, 4x4 register tile per thread).
/// `Y[m, n] = (has_bias != 0 ? B[n] : 0) + sum_{k=0..K-1} X[m, k] * f32(W_f16[n, k])`
/// Bindings: 0=X(f32), 1=W(u32 packed f16), 2=B(f32), 3=Y(f32).
/// Push (16B): `{ M: u32, N: u32, K: u32, has_bias: u32 }`. Grid: `(ceil(N/64), ceil(M/64), 1)`.
pub fn buildGemmF16(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const x_buf = try b.addStorageF32(0, 0);
    const w_buf = try b.addStorageU32(0, 1);
    const b_buf = try b.addStorageF32(0, 2);
    const y_buf = try b.addStorageF32(0, 3);
    const s_x = try b.addWorkgroupArray(b.t_f32, 64 * 16);
    const s_w = try b.addWorkgroupArray(b.t_f32, 64 * 16);
    _ = try b.addPushConstants(4);
    const m_dim = try b.loadPushU32(0);
    const n_dim = try b.loadPushU32(1);
    const k_dim = try b.loadPushU32(2);
    const has_bias = try b.loadPushU32(3);

    const lx = try b.lid(0);
    const ly = try b.lid(1);
    const c16 = try b.constU32(16);
    const c64 = try b.constU32(64);
    const zero = try b.constF32(0.0);
    const n0 = try b.binOp(Op.i_mul, b.t_u32, try b.wid(0), c64);
    const m0 = try b.binOp(Op.i_mul, b.t_u32, try b.wid(1), c64);

    var acc: [4][4]Id = undefined;
    inline for (0..4) |r| {
        inline for (0..4) |c| {
            const v = try b.localVar(b.t_f32);
            try b.store(v.id, zero);
            acc[r][c] = v.id;
        }
    }

    const KCtx = struct {
        x: Id,
        w: Id,
        sx: Id,
        sw: Id,
        m_dim: Id,
        n_dim: Id,
        k_dim: Id,
        m0: Id,
        n0: Id,
        lx: Id,
        ly: Id,
        c16: Id,
        zero: Id,
        acc: [4][4]Id,
    };
    try b.emitFor(b.c_u32_0, k_dim, c16, KCtx{
        .x = x_buf,
        .w = w_buf,
        .sx = s_x,
        .sw = s_w,
        .m_dim = m_dim,
        .n_dim = n_dim,
        .k_dim = k_dim,
        .m0 = m0,
        .n0 = n0,
        .lx = lx,
        .ly = ly,
        .c16 = c16,
        .zero = zero,
        .acc = acc,
    }, struct {
        fn stepK(sb: *Builder, k0: Id, kc: KCtx) Allocator.Error!void {
            const gk = try sb.binOp(Op.i_add, sb.t_u32, k0, kc.lx);
            const ok_k = try sb.binOp(Op.u_less_than, sb.t_bool, gk, kc.k_dim);
            const safe_k = try sb.select(sb.t_u32, ok_k, gk, sb.c_u32_0);

            // Cooperative load s_x[64, 16] and s_w[64, 16].
            inline for (0..4) |r| {
                const off_c = try sb.constU32(@intCast(r * 16));
                const rm = try sb.binOp(Op.i_add, sb.t_u32, kc.ly, off_c);
                const gm = try sb.binOp(Op.i_add, sb.t_u32, kc.m0, rm);
                const ok_m = try sb.binOp(Op.u_less_than, sb.t_bool, gm, kc.m_dim);
                const safe_m = try sb.select(sb.t_u32, ok_m, gm, sb.c_u32_0);
                const x_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, safe_m, kc.k_dim), safe_k);
                const x_val = try sb.select(sb.t_f32, try sb.binOp(Op.logical_and, sb.t_bool, ok_m, ok_k), try sb.loadBufF32(kc.x, x_idx), kc.zero);
                const sx_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, rm, kc.c16), kc.lx);
                try sb.storeWgF32(kc.sx, sx_idx, x_val);
            }
            inline for (0..4) |c| {
                const off_c = try sb.constU32(@intCast(c * 16));
                const rn = try sb.binOp(Op.i_add, sb.t_u32, kc.ly, off_c);
                const gn = try sb.binOp(Op.i_add, sb.t_u32, kc.n0, rn);
                const ok_n = try sb.binOp(Op.u_less_than, sb.t_bool, gn, kc.n_dim);
                const safe_n = try sb.select(sb.t_u32, ok_n, gn, sb.c_u32_0);
                const w_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, safe_n, kc.k_dim), safe_k);
                const w_val = try sb.select(sb.t_f32, try sb.binOp(Op.logical_and, sb.t_bool, ok_n, ok_k), try sb.loadHalfF32(kc.w, w_idx), kc.zero);
                const sw_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, rn, kc.c16), kc.lx);
                try sb.storeWgF32(kc.sw, sw_idx, w_val);
            }
            try sb.workgroupBarrier();

            try sb.emitFor(sb.c_u32_0, kc.c16, sb.c_u32_1, kc, struct {
                fn stepKk(sb2: *Builder, kk: Id, ic: KCtx) Allocator.Error!void {
                    var xv: [4]Id = undefined;
                    var wv: [4]Id = undefined;
                    inline for (0..4) |r| {
                        const off_c = try sb2.constU32(@intCast(r * 16));
                        const rm = try sb2.binOp(Op.i_add, sb2.t_u32, ic.ly, off_c);
                        xv[r] = try sb2.loadWgF32(ic.sx, try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, rm, ic.c16), kk));
                    }
                    inline for (0..4) |c| {
                        const off_c = try sb2.constU32(@intCast(c * 16));
                        const rn = try sb2.binOp(Op.i_add, sb2.t_u32, ic.lx, off_c);
                        wv[c] = try sb2.loadWgF32(ic.sw, try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, rn, ic.c16), kk));
                    }
                    inline for (0..4) |r| {
                        inline for (0..4) |c| {
                            const prod = try sb2.binOp(Op.f_mul, sb2.t_f32, xv[r], wv[c]);
                            const cur = try sb2.load(sb2.t_f32, ic.acc[r][c]);
                            try sb2.store(ic.acc[r][c], try sb2.binOp(Op.f_add, sb2.t_f32, cur, prod));
                        }
                    }
                }
            }.stepKk);
            try sb.workgroupBarrier();
        }
    }.stepK);

    // Epilogue: add optional bias and write valid Y[gm, gn] elements.
    const use_b = try b.binOp(Op.i_not_equal, b.t_bool, has_bias, b.c_u32_0);
    inline for (0..4) |c| {
        const off_c = try b.constU32(@intCast(c * 16));
        const gn = try b.binOp(Op.i_add, b.t_u32, n0, try b.binOp(Op.i_add, b.t_u32, lx, off_c));
        const ok_n = try b.binOp(Op.u_less_than, b.t_bool, gn, n_dim);
        const bias = try optionalBias(&b, try b.binOp(Op.logical_and, b.t_bool, use_b, ok_n), b_buf, gn);
        inline for (0..4) |r| {
            const off_r = try b.constU32(@intCast(r * 16));
            const gm = try b.binOp(Op.i_add, b.t_u32, m0, try b.binOp(Op.i_add, b.t_u32, ly, off_r));
            const ok = try b.binOp(Op.logical_and, b.t_bool, try b.binOp(Op.u_less_than, b.t_bool, gm, m_dim), ok_n);
            const OutCtx = struct { y: Id, gm: Id, gn: Id, n_dim: Id, acc: Id, bias: Id };
            try b.emitIf(ok, OutCtx{ .y = y_buf, .gm = gm, .gn = gn, .n_dim = n_dim, .acc = acc[r][c], .bias = bias }, struct {
                fn write(sb: *Builder, oc: OutCtx) Allocator.Error!void {
                    const y_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, oc.gm, oc.n_dim), oc.gn);
                    const val = try sb.binOp(Op.f_add, sb.t_f32, try sb.load(sb.t_f32, oc.acc), oc.bias);
                    try sb.storeBufF32(oc.y, y_idx, val);
                }
            }.write);
        }
    }
    try b.ret();
    return b.finish(gpa, 16, 16, 1);
}

/// 1D convolution (kernel_size=3, padding=1) with packed FP16 weights `[C_out, C_in, 3]`, bias, and GELU.
/// `in_layout == 0`: input is `[C_in, T_in]` (mel spectrogram).
/// `in_layout == 1`: input is `[T_in, C_in]` (output of conv1).
/// Output is always `[T_out, C_out]`.
/// Bindings: 0=in(f32), 1=W(u32 packed f16), 2=B(f32), 3=out(f32).
/// Push (24B): `{ C_in, C_out, T_in, T_out, stride, in_layout }`. Grid: `(ceil(C_out/64), T_out, 1)`.
pub fn buildConv1dF16(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const in_buf = try b.addStorageF32(0, 0);
    const w_buf = try b.addStorageU32(0, 1);
    const b_buf = try b.addStorageF32(0, 2);
    const out_buf = try b.addStorageF32(0, 3);
    _ = try b.addPushConstants(6);
    const c_in = try b.loadPushU32(0);
    const c_out = try b.loadPushU32(1);
    const t_in = try b.loadPushU32(2);
    const t_out = try b.loadPushU32(3);
    const stride = try b.loadPushU32(4);
    const in_layout = try b.loadPushU32(5);

    const oc = try b.gid(0);
    const t = try b.gid(1);
    const ok = try b.binOp(Op.logical_and, b.t_bool, try b.binOp(Op.u_less_than, b.t_bool, oc, c_out), try b.binOp(Op.u_less_than, b.t_bool, t, t_out));

    const Ctx = struct { in_b: Id, w_b: Id, b_b: Id, o_b: Id, c_in: Id, c_out: Id, t_in: Id, stride: Id, layout: Id, oc: Id, t: Id };
    try b.emitIf(ok, Ctx{ .in_b = in_buf, .w_b = w_buf, .b_b = b_buf, .o_b = out_buf, .c_in = c_in, .c_out = c_out, .t_in = t_in, .stride = stride, .layout = in_layout, .oc = oc, .t = t }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const acc = try sb.localVar(sb.t_f32);
            try sb.store(acc.id, try sb.loadBufF32(c.b_b, c.oc));
            const c3 = try sb.constU32(3);
            const oc_base = try sb.binOp(Op.i_mul, sb.t_u32, c.oc, try sb.binOp(Op.i_mul, sb.t_u32, c.c_in, c3));
            const t_base = try sb.binOp(Op.i_mul, sb.t_u32, c.t, c.stride);

            const Inner = struct { c: Ctx, acc: Id, oc_base: Id, t_base: Id, c3: Id };
            try sb.emitFor(sb.c_u32_0, c.c_in, sb.c_u32_1, Inner{ .c = c, .acc = acc.id, .oc_base = oc_base, .t_base = t_base, .c3 = c3 }, struct {
                fn stepIc(sb2: *Builder, ic: Id, ic_ctx: Inner) Allocator.Error!void {
                    const ic_w_base = try sb2.binOp(Op.i_add, sb2.t_u32, ic_ctx.oc_base, try sb2.binOp(Op.i_mul, sb2.t_u32, ic, ic_ctx.c3));
                    const KCtx = struct { ic_ctx: Inner, ic: Id, ic_w_base: Id };
                    try sb2.emitFor(sb2.c_u32_0, ic_ctx.c3, sb2.c_u32_1, KCtx{ .ic_ctx = ic_ctx, .ic = ic, .ic_w_base = ic_w_base }, struct {
                        fn stepK(sb3: *Builder, k: Id, kc: KCtx) Allocator.Error!void {
                            const cc = kc.ic_ctx.c;
                            // Valid when `t * stride + k >= 1` and `t * stride + k - 1 < t_in`.
                            const tk = try sb3.binOp(Op.i_add, sb3.t_u32, kc.ic_ctx.t_base, k);
                            const valid_lo = try sb3.binOp(Op.u_greater_than, sb3.t_bool, tk, sb3.c_u32_0);
                            const src_t = try sb3.binOp(Op.i_sub, sb3.t_u32, tk, sb3.c_u32_1);
                            const valid_hi = try sb3.binOp(Op.u_less_than, sb3.t_bool, src_t, cc.t_in);
                            const valid = try sb3.binOp(Op.logical_and, sb3.t_bool, valid_lo, valid_hi);
                            const ValidCtx = struct { kc: KCtx, src_t: Id, k: Id };
                            try sb3.emitIf(valid, ValidCtx{ .kc = kc, .src_t = src_t, .k = k }, struct {
                                fn mac(sb4: *Builder, vc: ValidCtx) Allocator.Error!void {
                                    const ccc = vc.kc.ic_ctx.c;
                                    const idx_l0 = try sb4.binOp(Op.i_add, sb4.t_u32, try sb4.binOp(Op.i_mul, sb4.t_u32, vc.kc.ic, ccc.t_in), vc.src_t);
                                    const idx_l1 = try sb4.binOp(Op.i_add, sb4.t_u32, try sb4.binOp(Op.i_mul, sb4.t_u32, vc.src_t, ccc.c_in), vc.kc.ic);
                                    const is_l0 = try sb4.binOp(Op.i_equal, sb4.t_bool, ccc.layout, sb4.c_u32_0);
                                    const in_idx = try sb4.select(sb4.t_u32, is_l0, idx_l0, idx_l1);
                                    const w_idx = try sb4.binOp(Op.i_add, sb4.t_u32, vc.kc.ic_w_base, vc.k);
                                    const xv = try sb4.loadBufF32(ccc.in_b, in_idx);
                                    const wv = try sb4.loadHalfF32(ccc.w_b, w_idx);
                                    const cur = try sb4.load(sb4.t_f32, vc.kc.ic_ctx.acc);
                                    try sb4.store(vc.kc.ic_ctx.acc, try sb4.binOp(Op.f_add, sb4.t_f32, cur, try sb4.binOp(Op.f_mul, sb4.t_f32, xv, wv)));
                                }
                            }.mac);
                        }
                    }.stepK);
                }
            }.stepIc);

            // Inline GELU.
            const half = try sb.constF32(0.5);
            const one = try sb.constF32(1.0);
            const k0 = try sb.constF32(0.7978845608);
            const k1 = try sb.constF32(0.044715);
            const xv = try sb.load(sb.t_f32, acc.id);
            const x3 = try sb.binOp(Op.f_mul, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, xv, xv), xv);
            const inner = try sb.binOp(Op.f_mul, sb.t_f32, k0, try sb.binOp(Op.f_add, sb.t_f32, xv, try sb.binOp(Op.f_mul, sb.t_f32, k1, x3)));
            const th = try @import("elementwise.zig").emitTanh(sb, inner);
            const r = try sb.binOp(Op.f_mul, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, half, xv), try sb.binOp(Op.f_add, sb.t_f32, one, th));

            const out_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, c.t, c.c_out), c.oc);
            try sb.storeBufF32(c.o_b, out_idx, r);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// `out[d] = f32(tok_emb_f16[tok * D + d]) + pos_emb_f32[pos * D + d]`.
/// Bindings: 0=tok_emb(u32 packed f16), 1=pos_emb(f32), 2=out(f32).
/// Push (12B): `{ D, tok, pos }`. Grid: `(ceil(D/64), 1, 1)`.
pub fn buildEmbedPosF16(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const te = try b.addStorageU32(0, 0);
    const pe = try b.addStorageF32(0, 1);
    const out_b = try b.addStorageF32(0, 2);
    _ = try b.addPushConstants(3);
    const d_dim = try b.loadPushU32(0);
    const tok = try b.loadPushU32(1);
    const pos = try b.loadPushU32(2);
    const d = try b.gid(0);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, d, d_dim);
    const Ctx = struct { te: Id, pe: Id, out_b: Id, d_dim: Id, tok: Id, pos: Id, d: Id };
    try b.emitIf(ok, Ctx{ .te = te, .pe = pe, .out_b = out_b, .d_dim = d_dim, .tok = tok, .pos = pos, .d = d }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const t_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, c.tok, c.d_dim), c.d);
            const p_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, c.pos, c.d_dim), c.d);
            const val = try sb.binOp(Op.f_add, sb.t_f32, try sb.loadHalfF32(c.te, t_idx), try sb.loadBufF32(c.pe, p_idx));
            try sb.storeBufF32(c.out_b, c.d, val);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// Cooperative-matrix FP16 GEMM (`BM=32, BN=32, BK=16`, `local_size=(SG, 1, 1)`).
/// Uses `VK_KHR_cooperative_matrix` 16x16x16 FP16->FP32 Tensor Cores when available.
/// Same bindings/push as `buildGemmF16`. Grid: `(ceil(N/32), ceil(M/32), 1)`.
pub const gemm_coopmat_src =
    \\local SG;
    \\push { uint m_dim, n_dim, k_dim, has_bias; };
    \\buffer(0) readonly float x[];
    \\buffer(1) readonly uint w[];
    \\buffer(2) readonly float b[];
    \\buffer(3) float y[];
    \\shared half xs[512];
    \\shared half ws[512];
    \\shared float cs[1024];
    \\void main() {
    \\  const uint m0 = wid.y * 32;
    \\  const uint n0 = wid.x * 32;
    \\  mat_c c00 = matZero();
    \\  mat_c c01 = matZero();
    \\  mat_c c10 = matZero();
    \\  mat_c c11 = matZero();
    \\  for (uint k0 = 0; k0 < k_dim; k0 += 16) {
    \\    for (uint idx = sg_lid; idx < 512; idx += SG) {
    \\      const uint k = idx >> 5;
    \\      const uint m = idx & 31;
    \\      const uint gm = m0 + m;
    \\      const uint gk = k0 + k;
    \\      const float xv = (gm < m_dim && gk < k_dim) ? clamp(x[gm * k_dim + gk], -65504.0, 65504.0) : 0.0;
    \\      xs[idx] = half(xv);
    \\      const uint gn = n0 + m;
    \\      float wv = 0.0;
    \\      if (gn < n_dim && gk < k_dim) {
    \\        const uint lin = gn * k_dim + gk;
    \\        const vec2 pair = unpackHalf2x16(w[lin >> 1]);
    \\        wv = ((lin & 1) == 0) ? pair.x : pair.y;
    \\      }
    \\      ws[idx] = half(wv);
    \\    }
    \\    subgroupBarrier();
    \\    const mat_a a0 = loadA(xs[0], 32);
    \\    const mat_a a1 = loadA(xs[16], 32);
    \\    const mat_b b0 = loadB(ws[0], 32);
    \\    const mat_b b1 = loadB(ws[16], 32);
    \\    c00 = matMulAdd(a0, b0, c00);
    \\    c01 = matMulAdd(a0, b1, c01);
    \\    c10 = matMulAdd(a1, b0, c10);
    \\    c11 = matMulAdd(a1, b1, c11);
    \\    subgroupBarrier();
    \\  }
    \\  storeC(cs[0], 32, c00);
    \\  storeC(cs[16], 32, c01);
    \\  storeC(cs[512], 32, c10);
    \\  storeC(cs[528], 32, c11);
    \\  subgroupBarrier();
    \\  for (uint idx = sg_lid; idx < 1024; idx += SG) {
    \\    const uint m = idx >> 5;
    \\    const uint n = idx & 31;
    \\    const uint gm = m0 + m;
    \\    const uint gn = n0 + n;
    \\    if (gm < m_dim && gn < n_dim) {
    \\      const float bias = (has_bias != 0) ? b[gn] : 0.0;
    \\      y[gm * n_dim + gn] = cs[idx] + bias;
    \\    }
    \\  }
    \\}
;

pub fn buildGemmF16CoopMat(gpa: Allocator, subgroup_size: u32) !sl.Shader {
    const sg_val: []const u8 = if (subgroup_size == 64) "64" else "32";
    const defs = [_]sl.Def{.{ "SG", sg_val }};
    return sl.compile(gpa, "gemm_f16_coopmat", gemm_coopmat_src, &defs);
}

/// 4-warp cooperative-matrix FP16 GEMM (`BM=64, BN=64, BK=32`, `local_size=(128, 1, 1)`).
/// Vectorized `vec4` X loads and 4-half W loads feed 16x16x16 FP16->FP32 Tensor Cores.
/// Requires 32-lane subgroups (4 disjoint warps). Grid: `(ceil(N/64), ceil(M/64), 1)`.
pub const gemm_coopmat_64_src =
    \\local 128;
    \\push { uint m_dim, n_dim, k_dim, has_bias; };
    \\buffer(0) readonly vec4 x4[];
    \\buffer(1) readonly uint w[];
    \\buffer(2) readonly float b[];
    \\buffer(3) float y[];
    \\shared half xs[2048];
    \\shared half ws[2048];
    \\shared float cs[4096];
    \\void main() {
    \\  const uint m0 = wid.y * 64;
    \\  const uint n0 = wid.x * 64;
    \\  const uint wid_sg = lidx >> 5;
    \\  const uint bm_w = (wid_sg >> 1) * 32;
    \\  const uint bn_w = (wid_sg & 1) * 32;
    \\  const uint k_vec = k_dim >> 2;
    \\  const uint k_pairs = k_dim >> 1;
    \\  const bool k_aligned = (k_dim & 3) == 0;
    \\  mat_c c00 = matZero();
    \\  mat_c c01 = matZero();
    \\  mat_c c10 = matZero();
    \\  mat_c c11 = matZero();
    \\  for (uint k0 = 0; k0 < k_dim; k0 += 32) {
    \\    for (uint idx = lidx; idx < 512; idx += 128) {
    \\      const uint m = idx >> 3;
    \\      const uint kl = (idx & 7) << 2;
    \\      const uint gk = k0 + kl;
    \\      const uint gm = m0 + m;
    \\      const uint gn = n0 + m;
    \\      if (gm < m_dim && k_aligned && gk + 3 < k_dim) {
    \\        const vec4 xv = clamp(x4[gm * k_vec + (gk >> 2)], vec4(-65504.0), vec4(65504.0));
    \\        xs[kl * 64 + m] = half(xv.x);
    \\        xs[(kl + 1) * 64 + m] = half(xv.y);
    \\        xs[(kl + 2) * 64 + m] = half(xv.z);
    \\        xs[(kl + 3) * 64 + m] = half(xv.w);
    \\      } else {
    \\        xs[kl * 64 + m] = half(0.0);
    \\        xs[(kl + 1) * 64 + m] = half(0.0);
    \\        xs[(kl + 2) * 64 + m] = half(0.0);
    \\        xs[(kl + 3) * 64 + m] = half(0.0);
    \\      }
    \\      if (gn < n_dim && k_aligned && gk + 3 < k_dim) {
    \\        const uint wp = gn * k_pairs + (gk >> 1);
    \\        const vec2 p0 = unpackHalf2x16(w[wp]);
    \\        const vec2 p1 = unpackHalf2x16(w[wp + 1]);
    \\        ws[kl * 64 + m] = half(p0.x);
    \\        ws[(kl + 1) * 64 + m] = half(p0.y);
    \\        ws[(kl + 2) * 64 + m] = half(p1.x);
    \\        ws[(kl + 3) * 64 + m] = half(p1.y);
    \\      } else {
    \\        ws[kl * 64 + m] = half(0.0);
    \\        ws[(kl + 1) * 64 + m] = half(0.0);
    \\        ws[(kl + 2) * 64 + m] = half(0.0);
    \\        ws[(kl + 3) * 64 + m] = half(0.0);
    \\      }
    \\    }
    \\    barrier();
    \\    const mat_a a0_0 = loadA(xs[bm_w], 64);
    \\    const mat_a a1_0 = loadA(xs[bm_w + 16], 64);
    \\    const mat_b b0_0 = loadB(ws[bn_w], 64);
    \\    const mat_b b1_0 = loadB(ws[bn_w + 16], 64);
    \\    c00 = matMulAdd(a0_0, b0_0, c00);
    \\    c01 = matMulAdd(a0_0, b1_0, c01);
    \\    c10 = matMulAdd(a1_0, b0_0, c10);
    \\    c11 = matMulAdd(a1_0, b1_0, c11);
    \\    const mat_a a0_1 = loadA(xs[1024 + bm_w], 64);
    \\    const mat_a a1_1 = loadA(xs[1024 + bm_w + 16], 64);
    \\    const mat_b b0_1 = loadB(ws[1024 + bn_w], 64);
    \\    const mat_b b1_1 = loadB(ws[1024 + bn_w + 16], 64);
    \\    c00 = matMulAdd(a0_1, b0_1, c00);
    \\    c01 = matMulAdd(a0_1, b1_1, c01);
    \\    c10 = matMulAdd(a1_1, b0_1, c10);
    \\    c11 = matMulAdd(a1_1, b1_1, c11);
    \\    barrier();
    \\  }
    \\  const uint c_base = bm_w * 64 + bn_w;
    \\  storeC(cs[c_base], 64, c00);
    \\  storeC(cs[c_base + 16], 64, c01);
    \\  storeC(cs[c_base + 1024], 64, c10);
    \\  storeC(cs[c_base + 1040], 64, c11);
    \\  barrier();
    \\  for (uint idx = lidx; idx < 4096; idx += 128) {
    \\    const uint m = idx >> 6;
    \\    const uint n = idx & 63;
    \\    const uint gm = m0 + m;
    \\    const uint gn = n0 + n;
    \\    if (gm < m_dim && gn < n_dim) {
    \\      const float bias = (has_bias != 0) ? b[gn] : 0.0;
    \\      y[gm * n_dim + gn] = cs[idx] + bias;
    \\    }
    \\  }
    \\}
;

pub fn buildGemmF16CoopMat64(gpa: Allocator) !sl.Shader {
    return sl.compile(gpa, "gemm_f16_coopmat64", gemm_coopmat_64_src, &.{});
}

test "packed linear inputs require whole pairs" {
    try validateK(48);
    try std.testing.expectError(error.InvalidK, validateK(47));
    try std.testing.expectError(error.InvalidK, validateK(0));
}

test "coopmat FP16 GEMM compiles for 32-lane and 64-lane subgroups" {
    for ([_]u32{ 32, 64 }) |sg| {
        var s = try buildGemmF16CoopMat(std.testing.allocator, sg);
        defer s.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 4), s.bindings);
        try std.testing.expectEqual(@as(u32, 16), s.push_bytes);
    }
    var s64 = try buildGemmF16CoopMat64(std.testing.allocator);
    defer s64.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 4), s64.bindings);
    try std.testing.expectEqual(@as(u32, 16), s64.push_bytes);
}
