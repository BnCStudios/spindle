const std = @import("std");
const spv = @import("../vk/spv.zig");
const Allocator = std.mem.Allocator;
const Builder = spv.Builder;
const Op = spv.Op;
const Id = spv.Id;
const elementwise = @import("elementwise.zig");

/// Causal depthwise conv1d (`k=4`) + state shift + SiLU for Gated DeltaNet.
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
            try sb.storeBufF32(ctx.o, ctx.c, try elementwise.emitSilu(sb, sum));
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
            try spv.emitReduce64(sb, c.wg, c.tid);
            const q_norm = try sb.glsl1(sb.t_f32, .sqrt, try sb.binOp(Op.f_add, sb.t_f32, try sb.loadWgF32(c.wg, sb.c_u32_0), c.eps));
            const inv_q = try sb.binOp(Op.f_div, sb.t_f32, try sb.constF32(0.0883883476), q_norm);
            const q0 = try sb.binOp(Op.f_mul, sb.t_f32, q0_raw, inv_q);
            const q1 = try sb.binOp(Op.f_mul, sb.t_f32, q1_raw, inv_q);
            try sb.workgroupBarrier();

            try sb.storeWgF32(c.wg, c.tid, try sb.binOp(Op.f_add, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, k0_raw, k0_raw), try sb.binOp(Op.f_mul, sb.t_f32, k1_raw, k1_raw)));
            try sb.workgroupBarrier();
            try spv.emitReduce64(sb, c.wg, c.tid);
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
            const beta = try elementwise.emitSigmoid(sb, try sb.loadBufF32(c.beta, c.h));

            // State index: S[h, v_idx, k] = ((h * hd) + v_idx) * hd + k.
            const st_base = try sb.binOp(Op.i_mul, sb.t_u32, try sb.binOp(Op.i_add, sb.t_u32, h_off, c.v_idx), c.hd);
            const s0_idx = try sb.binOp(Op.i_add, sb.t_u32, st_base, k0);
            const s1_idx = try sb.binOp(Op.i_add, sb.t_u32, st_base, k1);
            const s0_d = try sb.binOp(Op.f_mul, sb.t_f32, try sb.loadBufF32(c.st, s0_idx), decay);
            const s1_d = try sb.binOp(Op.f_mul, sb.t_f32, try sb.loadBufF32(c.st, s1_idx), decay);

            // v_pred = dot(s_d, k), delta = beta * (v[h, v_idx] - v_pred).
            try sb.storeWgF32(c.wg, c.tid, try sb.binOp(Op.f_add, sb.t_f32, try sb.binOp(Op.f_mul, sb.t_f32, s0_d, kk0), try sb.binOp(Op.f_mul, sb.t_f32, s1_d, kk1)));
            try sb.workgroupBarrier();
            try spv.emitReduce64(sb, c.wg, c.tid);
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
            try spv.emitReduce64(sb, c.wg, c.tid);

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
