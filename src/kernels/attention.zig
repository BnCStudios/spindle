const std = @import("std");
const spv = @import("../vk/spv.zig");
const sl = @import("../vk/sl.zig");
const Allocator = std.mem.Allocator;
const Builder = spv.Builder;
const Op = spv.Op;
const Id = spv.Id;
const elementwise = @import("elementwise.zig");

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

/// Subgroup-reduction multi-head attention (`hd <= 64`, zero workgroup barriers).
/// Each subgroup handles one `(qi, h)` pair, computing `Q.K` via `subgroupAdd`.
/// Same bindings/push/grid as `buildAttention`.
pub const attention_fast_src =
    \\local SG;
    \\push { uint q_len, kv_len, n_head, hd, causal; float scale; };
    \\buffer(0) readonly float q[];
    \\buffer(1) readonly float k[];
    \\buffer(2) readonly float v[];
    \\buffer(3) float o[];
    \\void main() {
    \\  const uint qi = wid.x;
    \\  const uint h = wid.y;
    \\  if (qi >= q_len || h >= n_head) { return; }
    \\  const uint d0 = sg_lid;
    \\  const uint d1 = sg_lid + SG;
    \\  const uint d_tot = n_head * hd;
    \\  const uint h_off = h * hd;
    \\  const uint q_base = qi * d_tot + h_off;
    \\  const bool ok0 = d0 < hd;
    \\  const bool ok1 = d1 < hd;
    \\  const float q0 = ok0 ? q[q_base + d0] : 0.0;
    \\  const float q1 = ok1 ? q[q_base + d1] : 0.0;
    \\  const uint lim = (causal != 0) ? min(qi + 1, kv_len) : kv_len;
    \\  float m = -1.0e30;
    \\  float l = 0.0;
    \\  float acc0 = 0.0;
    \\  float acc1 = 0.0;
    \\  for (uint kj = 0; kj < lim; kj += 1) {
    \\    const uint kv_base = kj * d_tot + h_off;
    \\    const float k0 = ok0 ? k[kv_base + d0] : 0.0;
    \\    const float k1 = ok1 ? k[kv_base + d1] : 0.0;
    \\    const float dot = subgroupAdd(q0 * k0 + q1 * k1);
    \\    const float score = dot * scale;
    \\    const float m_new = max(m, score);
    \\    const float alpha = exp(m - m_new);
    \\    const float p = exp(score - m_new);
    \\    l = l * alpha + p;
    \\    const float v0 = ok0 ? v[kv_base + d0] : 0.0;
    \\    const float v1 = ok1 ? v[kv_base + d1] : 0.0;
    \\    acc0 = acc0 * alpha + p * v0;
    \\    acc1 = acc1 * alpha + p * v1;
    \\    m = m_new;
    \\  }
    \\  const float inv_l = 1.0 / l;
    \\  if (ok0) { o[q_base + d0] = acc0 * inv_l; }
    \\  if (ok1) { o[q_base + d1] = acc1 * inv_l; }
    \\}
;

pub fn buildAttentionFast(gpa: Allocator, subgroup_size: u32) !sl.Shader {
    const sg_val: []const u8 = if (subgroup_size == 64) "64" else "32";
    const defs = [_]sl.Def{.{ "SG", sg_val }};
    return sl.compile(gpa, "attention_fast", attention_fast_src, &defs);
}

/// Tiled Tensor-Core FlashAttention (`BQ=16, BKV=16, hd=64`, `local_size=(32, 1, 1)`).
/// Each 32-lane warp computes 16 query rows simultaneously against shared-memory K/V tiles,
/// cutting global K/V DRAM reads by 16x and executing Q.K^T and P.V via `matMulAdd`.
/// Requires `hd == 64` and `causal == 0`. Grid: `(ceil(q_len/16), n_head, 1)`.
pub const attention_coopmat_src =
    \\local 32;
    \\push { uint q_len, kv_len, n_head, hd, causal; float scale; };
    \\buffer(0) readonly float q[];
    \\buffer(1) readonly float k[];
    \\buffer(2) readonly float v[];
    \\buffer(3) float o[];
    \\shared half qs[1024];
    \\shared half ks[1024];
    \\shared half vs[1024];
    \\shared half ps[256];
    \\shared float ss[256];
    \\shared float os[1024];
    \\shared float pv_tmp[1024];
    \\shared float ms[16];
    \\shared float ls[16];
    \\shared float alphas[16];
    \\void main() {
    \\  const uint q0 = wid.x * 16;
    \\  const uint h = wid.y;
    \\  if (q0 >= q_len || h >= n_head) { return; }
    \\  const uint d_tot = n_head * 64;
    \\  const uint h_off = h * 64;
    \\  for (uint idx = sg_lid; idx < 1024; idx += 32) {
    \\    const uint r = idx >> 6;
    \\    const uint d = idx & 63;
    \\    const uint qi = q0 + r;
    \\    const float qv = (qi < q_len) ? clamp(q[qi * d_tot + h_off + d], -65504.0, 65504.0) : 0.0;
    \\    qs[d * 16 + r] = half(qv);
    \\    os[idx] = 0.0;
    \\  }
    \\  if (sg_lid < 16) {
    \\    ms[sg_lid] = -1.0e30;
    \\    ls[sg_lid] = 0.0;
    \\  }
    \\  subgroupBarrier();
    \\  const mat_a qa0 = loadA(qs[0], 16);
    \\  const mat_a qa1 = loadA(qs[256], 16);
    \\  const mat_a qa2 = loadA(qs[512], 16);
    \\  const mat_a qa3 = loadA(qs[768], 16);
    \\  for (uint kv0 = 0; kv0 < kv_len; kv0 += 16) {
    \\    for (uint idx = sg_lid; idx < 1024; idx += 32) {
    \\      const uint j = idx >> 6;
    \\      const uint d = idx & 63;
    \\      const uint kj = kv0 + j;
    \\      const bool ok = kj < kv_len;
    \\      const uint off = kj * d_tot + h_off + d;
    \\      const float kv_val = ok ? clamp(k[off], -65504.0, 65504.0) : 0.0;
    \\      const float vv_val = ok ? clamp(v[off], -65504.0, 65504.0) : 0.0;
    \\      ks[d * 16 + j] = half(kv_val);
    \\      vs[idx] = half(vv_val);
    \\    }
    \\    subgroupBarrier();
    \\    mat_c sc = matZero();
    \\    sc = matMulAdd(qa0, loadB(ks[0], 16), sc);
    \\    sc = matMulAdd(qa1, loadB(ks[256], 16), sc);
    \\    sc = matMulAdd(qa2, loadB(ks[512], 16), sc);
    \\    sc = matMulAdd(qa3, loadB(ks[768], 16), sc);
    \\    storeC(ss[0], 16, sc);
    \\    subgroupBarrier();
    \\    if (sg_lid < 16) {
    \\      const uint r = sg_lid;
    \\      const float m_old = ms[r];
    \\      float m_new = m_old;
    \\      for (uint j = 0; j < 16; j += 1) {
    \\        if (kv0 + j < kv_len) {
    \\          const float s_val = ss[r * 16 + j] * scale;
    \\          m_new = max(m_new, s_val);
    \\        }
    \\      }
    \\      const float alpha = exp(m_old - m_new);
    \\      float l_sum = ls[r] * alpha;
    \\      for (uint j = 0; j < 16; j += 1) {
    \\        float p_val = 0.0;
    \\        if (kv0 + j < kv_len) {
    \\          p_val = exp(ss[r * 16 + j] * scale - m_new);
    \\          l_sum += p_val;
    \\        }
    \\        ps[j * 16 + r] = half(p_val);
    \\      }
    \\      ms[r] = m_new;
    \\      ls[r] = l_sum;
    \\      alphas[r] = alpha;
    \\    }
    \\    subgroupBarrier();
    \\    const mat_a pa = loadA(ps[0], 16);
    \\    mat_c pv0 = matZero();
    \\    mat_c pv1 = matZero();
    \\    mat_c pv2 = matZero();
    \\    mat_c pv3 = matZero();
    \\    pv0 = matMulAdd(pa, loadB(vs[0], 64), pv0);
    \\    pv1 = matMulAdd(pa, loadB(vs[16], 64), pv1);
    \\    pv2 = matMulAdd(pa, loadB(vs[32], 64), pv2);
    \\    pv3 = matMulAdd(pa, loadB(vs[48], 64), pv3);
    \\    storeC(pv_tmp[0], 64, pv0);
    \\    storeC(pv_tmp[16], 64, pv1);
    \\    storeC(pv_tmp[32], 64, pv2);
    \\    storeC(pv_tmp[48], 64, pv3);
    \\    subgroupBarrier();
    \\    for (uint idx = sg_lid; idx < 1024; idx += 32) {
    \\      os[idx] = os[idx] * alphas[idx >> 6] + pv_tmp[idx];
    \\    }
    \\    subgroupBarrier();
    \\  }
    \\  for (uint idx = sg_lid; idx < 1024; idx += 32) {
    \\    const uint r = idx >> 6;
    \\    const uint d = idx & 63;
    \\    const uint qi = q0 + r;
    \\    if (qi < q_len) {
    \\      o[qi * d_tot + h_off + d] = os[idx] / ls[r];
    \\    }
    \\  }
    \\}
;

pub fn buildAttentionCoopMat(gpa: Allocator) !sl.Shader {
    return sl.compile(gpa, "attention_coopmat", attention_coopmat_src, &.{});
}

test "subgroup attention compiles for 32-lane and 64-lane subgroups" {
    for ([_]u32{ 32, 64 }) |sg| {
        var s = try buildAttentionFast(std.testing.allocator, sg);
        defer s.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 4), s.bindings);
        try std.testing.expectEqual(@as(u32, 24), s.push_bytes);
    }
    var scm = try buildAttentionCoopMat(std.testing.allocator);
    defer scm.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 4), scm.bindings);
    try std.testing.expectEqual(@as(u32, 24), scm.push_bytes);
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

/// Partial split-half RoPE in-place over first `rotary_dim` elements of each head (`local_size=(32,1,1)`, Grid `(n_head,1,1)`).
/// Binding: 0=buf. Push (20B): `{ n_head, hd, rotary_dim, pos, freq_base_f32 }`.
pub fn buildRopePartial(gpa: Allocator) Allocator.Error![]u32 {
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
            const inv_2pi = try sb.constF32(0.15915494309189535);
            const two_pi_1 = try sb.constF32(6.28125);
            const two_pi_2 = try sb.constF32(0.001934051513671875);
            const two_pi_3 = try sb.constF32(1.2556659e-6);
            const turns = try sb.glsl1(sb.t_f32, .round_even, try sb.binOp(Op.f_mul, sb.t_f32, theta, inv_2pi));
            const m1 = try sb.binOp(Op.f_mul, sb.t_f32, turns, two_pi_1);
            const r1 = try sb.binOp(Op.f_sub, sb.t_f32, theta, m1);
            const m2 = try sb.binOp(Op.f_mul, sb.t_f32, turns, two_pi_2);
            const r2 = try sb.binOp(Op.f_sub, sb.t_f32, r1, m2);
            const m3 = try sb.binOp(Op.f_mul, sb.t_f32, turns, two_pi_3);
            const reduced = try sb.binOp(Op.f_sub, sb.t_f32, r2, m3);
            for ([_]Id{ m1, r1, m2, r2, m3, reduced }) |id| try sb.decorate(id, .no_contraction, &.{});
            const cs = try sb.glsl1(sb.t_f32, .cos, reduced);
            const sn = try sb.glsl1(sb.t_f32, .sin, reduced);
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
                    try spv.emitReduce64(sb2, lc.c.wg, lc.c.tid);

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
                const gate_v = try elementwise.emitSigmoid(sb, try sb.loadBufF32(c.g, idx));
                try sb.storeBufF32(c.o, idx, try sb.binOp(Op.f_mul, sb.t_f32, attn_v, gate_v));
            }
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}
