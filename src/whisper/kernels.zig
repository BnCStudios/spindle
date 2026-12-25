//! Pure-Zig SPIR-V 1.5 Vulkan compute pipelines for Whisper FP16 inference.
//!
//! Zero external shader compilers, zero C/C++, zero 16-bit storage extensions required.
//! All FP16 weights are decoded via pure bit-math `spv.Builder.f16BitsToF32` (immune to driver `UnpackHalf2x16` quirks).
const std = @import("std");
const spv = @import("../vk/spv.zig");
const rt = @import("../vk/runtime.zig");
const Allocator = std.mem.Allocator;
const Builder = spv.Builder;
const Op = spv.Op;
const Id = spv.Id;

pub const Pipelines = struct {
    linear_f16: rt.Pipeline,
    gemm_f16: rt.Pipeline,
    layernorm: rt.Pipeline,
    add_inplace: rt.Pipeline,
    gelu_inplace: rt.Pipeline,
    conv1d_f16: rt.Pipeline,
    attention: rt.Pipeline,
    embed_pos_f16: rt.Pipeline,
    copy_kv: rt.Pipeline,

    pub fn init(gpa: Allocator, ctx: *rt.Context) !Pipelines {
        const s_lin = try buildLinearF16(gpa);
        defer gpa.free(s_lin);
        const s_gemm = try buildGemmF16(gpa);
        defer gpa.free(s_gemm);
        const s_ln = try buildLayerNorm(gpa);
        defer gpa.free(s_ln);
        const s_add = try buildAddInplace(gpa);
        defer gpa.free(s_add);
        const s_gelu = try buildGeluInplace(gpa);
        defer gpa.free(s_gelu);
        const s_conv = try buildConv1dF16(gpa);
        defer gpa.free(s_conv);
        const s_attn = try buildAttention(gpa);
        defer gpa.free(s_attn);
        const s_emb = try buildEmbedPosF16(gpa);
        defer gpa.free(s_emb);
        const s_cp = try buildCopyKv(gpa);
        defer gpa.free(s_cp);

        var p: Pipelines = undefined;
        p.linear_f16 = try ctx.createPipeline(s_lin, 4, 16);
        errdefer p.linear_f16.deinit(ctx);
        p.gemm_f16 = try ctx.createPipeline(s_gemm, 4, 16);
        errdefer p.gemm_f16.deinit(ctx);
        p.layernorm = try ctx.createPipeline(s_ln, 4, 12);
        errdefer p.layernorm.deinit(ctx);
        p.add_inplace = try ctx.createPipeline(s_add, 2, 4);
        errdefer p.add_inplace.deinit(ctx);
        p.gelu_inplace = try ctx.createPipeline(s_gelu, 1, 4);
        errdefer p.gelu_inplace.deinit(ctx);
        p.conv1d_f16 = try ctx.createPipeline(s_conv, 4, 24);
        errdefer p.conv1d_f16.deinit(ctx);
        p.attention = try ctx.createPipeline(s_attn, 4, 24);
        errdefer p.attention.deinit(ctx);
        p.embed_pos_f16 = try ctx.createPipeline(s_emb, 3, 12);
        errdefer p.embed_pos_f16.deinit(ctx);
        p.copy_kv = try ctx.createPipeline(s_cp, 2, 8);
        return p;
    }

    pub fn deinit(self: *Pipelines, ctx: *rt.Context) void {
        self.linear_f16.deinit(ctx);
        self.gemm_f16.deinit(ctx);
        self.layernorm.deinit(ctx);
        self.add_inplace.deinit(ctx);
        self.gelu_inplace.deinit(ctx);
        self.conv1d_f16.deinit(ctx);
        self.attention.deinit(ctx);
        self.embed_pos_f16.deinit(ctx);
        self.copy_kv.deinit(ctx);
        self.* = undefined;
    }
};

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
            const zero = try sb.constF32(0.0);
            const bval = try sb.loadBufF32(c.b, c.n);
            const use_b = try sb.binOp(Op.i_not_equal, sb.t_bool, c.has_bias, sb.c_u32_0);
            try sb.store(acc.id, try sb.select(sb.t_f32, use_b, bval, zero));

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
        const safe_n = try b.select(b.t_u32, ok_n, gn, b.c_u32_0);
        const bias = try b.select(b.t_f32, try b.binOp(Op.logical_and, b.t_bool, use_b, ok_n), try b.loadBufF32(b_buf, safe_n), zero);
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

/// Row-wise LayerNorm over `[rows, D]`: one workgroup per row (local_x = 1 for simple, exact reduction).
/// Bindings: 0=X(f32), 1=gamma(f32), 2=beta(f32), 3=Y(f32).
/// Push (12B): `{ rows: u32, D: u32, eps: f32 }`. Grid: `(ceil(rows/64), 1, 1)`.
pub fn buildLayerNorm(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const x_buf = try b.addStorageF32(0, 0);
    const g_buf = try b.addStorageF32(0, 1);
    const b_buf = try b.addStorageF32(0, 2);
    const y_buf = try b.addStorageF32(0, 3);
    _ = try b.addPushConstants(3);
    const rows = try b.loadPushU32(0);
    const d_dim = try b.loadPushU32(1);
    const eps = try b.loadPushF32(2);

    const row = try b.gid(0);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, row, rows);
    const Ctx = struct { x: Id, g: Id, bt: Id, y: Id, row: Id, d: Id, eps: Id };
    try b.emitIf(ok, Ctx{ .x = x_buf, .g = g_buf, .bt = b_buf, .y = y_buf, .row = row, .d = d_dim, .eps = eps }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const base = try sb.binOp(Op.i_mul, sb.t_u32, c.row, c.d);
            const sum = try sb.localVar(sb.t_f32);
            const sum2 = try sb.localVar(sb.t_f32);
            const zero = try sb.constF32(0.0);
            const one = try sb.constF32(1.0);
            try sb.store(sum.id, zero);
            try sb.store(sum2.id, zero);

            const S1 = struct { x: Id, base: Id, sum: Id };
            try sb.emitFor(sb.c_u32_0, c.d, sb.c_u32_1, S1{ .x = c.x, .base = base, .sum = sum.id }, struct {
                fn step(sb2: *Builder, i: Id, sc: S1) Allocator.Error!void {
                    const v = try sb2.loadBufF32(sc.x, try sb2.binOp(Op.i_add, sb2.t_u32, sc.base, i));
                    try sb2.store(sc.sum, try sb2.binOp(Op.f_add, sb2.t_f32, try sb2.load(sb2.t_f32, sc.sum), v));
                }
            }.step);
            const inv_d = try sb.binOp(Op.f_div, sb.t_f32, one, try sb.unOp(Op.convert_u_to_f, sb.t_f32, c.d));
            const mean = try sb.binOp(Op.f_mul, sb.t_f32, try sb.load(sb.t_f32, sum.id), inv_d);

            const S2 = struct { x: Id, base: Id, mean: Id, sum2: Id };
            try sb.emitFor(sb.c_u32_0, c.d, sb.c_u32_1, S2{ .x = c.x, .base = base, .mean = mean, .sum2 = sum2.id }, struct {
                fn step(sb2: *Builder, i: Id, sc: S2) Allocator.Error!void {
                    const v = try sb2.loadBufF32(sc.x, try sb2.binOp(Op.i_add, sb2.t_u32, sc.base, i));
                    const diff = try sb2.binOp(Op.f_sub, sb2.t_f32, v, sc.mean);
                    try sb2.store(sc.sum2, try sb2.binOp(Op.f_add, sb2.t_f32, try sb2.load(sb2.t_f32, sc.sum2), try sb2.binOp(Op.f_mul, sb2.t_f32, diff, diff)));
                }
            }.step);
            const variance = try sb.binOp(Op.f_mul, sb.t_f32, try sb.load(sb.t_f32, sum2.id), inv_d);
            const inv_std = try sb.binOp(Op.f_div, sb.t_f32, one, try sb.glsl1(sb.t_f32, .sqrt, try sb.binOp(Op.f_add, sb.t_f32, variance, c.eps)));

            const S3 = struct { x: Id, g: Id, bt: Id, y: Id, base: Id, mean: Id, inv_std: Id };
            try sb.emitFor(sb.c_u32_0, c.d, sb.c_u32_1, S3{ .x = c.x, .g = c.g, .bt = c.bt, .y = c.y, .base = base, .mean = mean, .inv_std = inv_std }, struct {
                fn step(sb2: *Builder, i: Id, sc: S3) Allocator.Error!void {
                    const idx = try sb2.binOp(Op.i_add, sb2.t_u32, sc.base, i);
                    const v = try sb2.loadBufF32(sc.x, idx);
                    const norm = try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_sub, sb2.t_f32, v, sc.mean), sc.inv_std);
                    const g = try sb2.loadBufF32(sc.g, i);
                    const bt = try sb2.loadBufF32(sc.bt, i);
                    try sb2.storeBufF32(sc.y, idx, try sb2.binOp(Op.f_add, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, norm, g), bt));
                }
            }.step);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// `dst[i] += src[i]`. Bindings: 0=dst, 1=src. Push (4B): `{ n: u32 }`. Grid: `(ceil(n/64), 1, 1)`.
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
            const v = try sb.binOp(Op.f_add, sb.t_f32, try sb.loadBufF32(c.d, c.i), try sb.loadBufF32(c.s, c.i));
            try sb.storeBufF32(c.d, c.i, v);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// In-place tanh GELU: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
/// Binding: 0=X. Push (4B): `{ n: u32 }`. Grid: `(ceil(n/64), 1, 1)`.
pub fn buildGeluInplace(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const x_buf = try b.addStorageF32(0, 0);
    _ = try b.addPushConstants(1);
    const n = try b.loadPushU32(0);
    const i = try b.gid(0);
    const ok = try b.binOp(Op.u_less_than, b.t_bool, i, n);
    const Ctx = struct { x: Id, i: Id };
    try b.emitIf(ok, Ctx{ .x = x_buf, .i = i }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const half = try sb.constF32(0.5);
            const one = try sb.constF32(1.0);
            const k0 = try sb.constF32(0.7978845608);
            const k1 = try sb.constF32(0.044715);
            const xv = try sb.loadBufF32(c.x, c.i);
            const x3 = try sb.binOp(Op.f_mul, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, xv, xv), xv);
            const inner = try sb.binOp(Op.f_mul, sb.t_f32, k0, try sb.binOp(Op.f_add, sb.t_f32, xv, try sb.binOp(Op.f_mul, sb.t_f32, k1, x3)));
            const th = try sb.glsl1(sb.t_f32, .tanh, inner);
            const r = try sb.binOp(Op.f_mul, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, half, xv), try sb.binOp(Op.f_add, sb.t_f32, one, th));
            try sb.storeBufF32(c.x, c.i, r);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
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
            const th = try sb.glsl1(sb.t_f32, .tanh, inner);
            const r = try sb.binOp(Op.f_mul, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, half, xv), try sb.binOp(Op.f_add, sb.t_f32, one, th));

            const out_idx = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, c.t, c.c_out), c.oc);
            try sb.storeBufF32(c.o_b, out_idx, r);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}

/// Multi-head scaled dot-product attention (1-pass workgroup online softmax, head_dim <= 64).
/// One workgroup per `(qi, h)` pair, one thread per head dimension `d = lid(0)`.
/// Q, K, V, Out are row-major `[len, D]` where `D = n_head * head_dim`.
/// Bindings: 0=Q, 1=K, 2=V, 3=Out.
/// Push (24B): `{ q_len, kv_len, n_head, head_dim, causal, scale_f32 }`. Grid: `(q_len, n_head, 1)`.
pub fn buildAttention(gpa: Allocator) Allocator.Error![]u32 {
    var b = try Builder.init(gpa);
    defer b.deinit();
    const q_buf = try b.addStorageF32(0, 0);
    const k_buf = try b.addStorageF32(0, 1);
    const v_buf = try b.addStorageF32(0, 2);
    const o_buf = try b.addStorageF32(0, 3);
    const wg_dot = try b.addWorkgroupArray(b.t_f32, 64);
    _ = try b.addPushConstants(6);
    const q_len = try b.loadPushU32(0);
    const kv_len = try b.loadPushU32(1);
    const n_head = try b.loadPushU32(2);
    const head_dim = try b.loadPushU32(3);
    const causal = try b.loadPushU32(4);
    const scale = try b.loadPushF32(5);

    const qi = try b.wid(0);
    const h = try b.wid(1);
    const d = try b.lid(0);
    const ok = try b.binOp(Op.logical_and, b.t_bool, try b.binOp(Op.u_less_than, b.t_bool, qi, q_len), try b.binOp(Op.u_less_than, b.t_bool, h, n_head));

    const Ctx = struct { q: Id, k: Id, v: Id, o: Id, wg: Id, kv_len: Id, n_head: Id, hd: Id, causal: Id, scale: Id, qi: Id, h: Id, d: Id };
    try b.emitIf(ok, Ctx{ .q = q_buf, .k = k_buf, .v = v_buf, .o = o_buf, .wg = wg_dot, .kv_len = kv_len, .n_head = n_head, .hd = head_dim, .causal = causal, .scale = scale, .qi = qi, .h = h, .d = d }, struct {
        fn run(sb: *Builder, c: Ctx) Allocator.Error!void {
            const zero = try sb.constF32(0.0);
            const d_ok = try sb.binOp(Op.u_less_than, sb.t_bool, c.d, c.hd);
            const d_safe = try sb.select(sb.t_u32, d_ok, c.d, sb.c_u32_0);
            const d_tot = try sb.binOp(Op.i_mul, sb.t_u32, c.n_head, c.hd);
            const h_off = try sb.binOp(Op.i_mul, sb.t_u32, c.h, c.hd);
            const q_base = try sb.binOp(Op.i_add, sb.t_u32, try sb.binOp(Op.i_mul, sb.t_u32, c.qi, d_tot), h_off);
            const q_idx = try sb.binOp(Op.i_add, sb.t_u32, q_base, d_safe);
            const q_val = try sb.select(sb.t_f32, d_ok, try sb.loadBufF32(c.q, q_idx), zero);

            const qi1 = try sb.binOp(Op.i_add, sb.t_u32, c.qi, sb.c_u32_1);
            const is_c = try sb.binOp(Op.i_not_equal, sb.t_bool, c.causal, sb.c_u32_0);
            const c_lim = try sb.select(sb.t_u32, try sb.binOp(Op.u_less_than, sb.t_bool, qi1, c.kv_len), qi1, c.kv_len);
            const lim = try sb.select(sb.t_u32, is_c, c_lim, c.kv_len);

            const m_var = try sb.localVar(sb.t_f32);
            const l_var = try sb.localVar(sb.t_f32);
            const acc_var = try sb.localVar(sb.t_f32);
            try sb.store(m_var.id, try sb.constF32(-1.0e30));
            try sb.store(l_var.id, zero);
            try sb.store(acc_var.id, zero);

            const LoopCtx = struct {
                c: Ctx,
                d_ok: Id,
                d_safe: Id,
                d_tot: Id,
                h_off: Id,
                q_val: Id,
                zero: Id,
                m_var: Id,
                l_var: Id,
                acc_var: Id,
            };
            try sb.emitFor(sb.c_u32_0, lim, sb.c_u32_1, LoopCtx{
                .c = c,
                .d_ok = d_ok,
                .d_safe = d_safe,
                .d_tot = d_tot,
                .h_off = h_off,
                .q_val = q_val,
                .zero = zero,
                .m_var = m_var.id,
                .l_var = l_var.id,
                .acc_var = acc_var.id,
            }, struct {
                fn step(sb2: *Builder, kj: Id, lc: LoopCtx) Allocator.Error!void {
                    const k_base = try sb2.binOp(Op.i_add, sb2.t_u32, try sb2.binOp(Op.i_mul, sb2.t_u32, kj, lc.d_tot), lc.h_off);
                    const kv_idx = try sb2.binOp(Op.i_add, sb2.t_u32, k_base, lc.d_safe);
                    const k_val = try sb2.select(sb2.t_f32, lc.d_ok, try sb2.loadBufF32(lc.c.k, kv_idx), lc.zero);
                    const v_val = try sb2.select(sb2.t_f32, lc.d_ok, try sb2.loadBufF32(lc.c.v, kv_idx), lc.zero);
                    const prod = try sb2.binOp(Op.f_mul, sb2.t_f32, lc.q_val, k_val);
                    try sb2.storeWgF32(lc.c.wg, lc.c.d, prod);
                    try sb2.workgroupBarrier();

                    inline for ([_]u32{ 32, 16, 8, 4, 2, 1 }) |stride| {
                        const s_c = try sb2.constU32(stride);
                        const active = try sb2.binOp(Op.u_less_than, sb2.t_bool, lc.c.d, s_c);
                        const RCtx = struct { wg: Id, d: Id, s: Id };
                        try sb2.emitIf(active, RCtx{ .wg = lc.c.wg, .d = lc.c.d, .s = s_c }, struct {
                            fn addPair(sb3: *Builder, rc: RCtx) Allocator.Error!void {
                                const a = try sb3.loadWgF32(rc.wg, rc.d);
                                const b_val = try sb3.loadWgF32(rc.wg, try sb3.binOp(Op.i_add, sb3.t_u32, rc.d, rc.s));
                                try sb3.storeWgF32(rc.wg, rc.d, try sb3.binOp(Op.f_add, sb3.t_f32, a, b_val));
                            }
                        }.addPair);
                        try sb2.workgroupBarrier();
                    }

                    const dot = try sb2.loadWgF32(lc.c.wg, sb2.c_u32_0);
                    const score = try sb2.binOp(Op.f_mul, sb2.t_f32, dot, lc.c.scale);
                    const m_old = try sb2.load(sb2.t_f32, lc.m_var);
                    const m_new = try sb2.glsl2(sb2.t_f32, .f_max, m_old, score);
                    const alpha = try sb2.glsl1(sb2.t_f32, .exp, try sb2.binOp(Op.f_sub, sb2.t_f32, m_old, m_new));
                    const p = try sb2.glsl1(sb2.t_f32, .exp, try sb2.binOp(Op.f_sub, sb2.t_f32, score, m_new));

                    const l_new = try sb2.binOp(Op.f_add, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.load(sb2.t_f32, lc.l_var), alpha), p);
                    const acc_new = try sb2.binOp(Op.f_add, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.load(sb2.t_f32, lc.acc_var), alpha), try sb2.binOp(Op.f_mul, sb2.t_f32, p, v_val));
                    try sb2.store(lc.l_var, l_new);
                    try sb2.store(lc.acc_var, acc_new);
                    try sb2.store(lc.m_var, m_new);
                    try sb2.workgroupBarrier();
                }
            }.step);

            const OutCtx = struct { o: Id, q_base: Id, d: Id, acc: Id, l: Id };
            try sb.emitIf(d_ok, OutCtx{ .o = c.o, .q_base = q_base, .d = c.d, .acc = acc_var.id, .l = l_var.id }, struct {
                fn writeOut(sb2: *Builder, oc: OutCtx) Allocator.Error!void {
                    const o_idx = try sb2.binOp(Op.i_add, sb2.t_u32, oc.q_base, oc.d);
                    const val = try sb2.binOp(Op.f_div, sb2.t_f32, try sb2.load(sb2.t_f32, oc.acc), try sb2.load(sb2.t_f32, oc.l));
                    try sb2.storeBufF32(oc.o, o_idx, val);
                }
            }.writeOut);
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

/// Copies `src[0..D]` into `dst[pos * D .. pos * D + D]`.
/// Bindings: 0=src, 1=dst. Push (8B): `{ D, pos }`. Grid: `(ceil(D/64), 1, 1)`.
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
