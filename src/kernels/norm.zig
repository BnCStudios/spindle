const std = @import("std");
const spv = @import("../vk/spv.zig");
const sl = @import("../vk/sl.zig");
const Allocator = std.mem.Allocator;
const Builder = spv.Builder;
const Op = spv.Op;
const Id = spv.Id;
const elementwise = @import("elementwise.zig");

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

/// Coalesced subgroup LayerNorm: one subgroup per row, zero shared memory/barriers.
/// Same bindings/push as `buildLayerNorm`. Grid: `(rows, 1, 1)`.
pub const layernorm_fast_src =
    \\local SG;
    \\push { uint rows, d_dim; float eps; };
    \\buffer(0) readonly float x[];
    \\buffer(1) readonly float g[];
    \\buffer(2) readonly float bt[];
    \\buffer(3) float y[];
    \\void main() {
    \\  const uint row = wid.x;
    \\  if (row >= rows) { return; }
    \\  const uint base = row * d_dim;
    \\  float s = 0.0;
    \\  for (uint i = sg_lid; i < d_dim; i += SG) {
    \\    s += x[base + i];
    \\  }
    \\  const float inv_d = 1.0 / float(d_dim);
    \\  const float mean = subgroupAdd(s) * inv_d;
    \\  float s2 = 0.0;
    \\  for (uint i = sg_lid; i < d_dim; i += SG) {
    \\    const float diff = x[base + i] - mean;
    \\    s2 += diff * diff;
    \\  }
    \\  const float inv_std = 1.0 / sqrt(subgroupAdd(s2) * inv_d + eps);
    \\  for (uint i = sg_lid; i < d_dim; i += SG) {
    \\    const uint idx = base + i;
    \\    y[idx] = (x[idx] - mean) * inv_std * g[i] + bt[i];
    \\  }
    \\}
;

pub fn buildLayerNormFast(gpa: Allocator, subgroup_size: u32) !sl.Shader {
    const sg_val: []const u8 = if (subgroup_size == 64) "64" else "32";
    const defs = [_]sl.Def{.{ "SG", sg_val }};
    return sl.compile(gpa, "layernorm_fast", layernorm_fast_src, &defs);
}

test "subgroup layernorm compiles for 32-lane and 64-lane subgroups" {
    for ([_]u32{ 32, 64 }) |sg| {
        var s = try buildLayerNormFast(std.testing.allocator, sg);
        defer s.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 4), s.bindings);
        try std.testing.expectEqual(@as(u32, 12), s.push_bytes);
    }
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
            try spv.emitReduce64(sb, c.wg, c.tid);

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
            try spv.emitReduce64(sb, c.wg, c.tid);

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
                    const g = try elementwise.emitSilu(sb2, zv);
                    try sb2.storeBufF32(wc.y, idx, try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, try sb2.binOp(Op.f_mul, sb2.t_f32, v, wc.inv_rms), wv), g));
                }
            }.step);
        }
    }.run);
    try b.ret();
    return b.finish(gpa, 64, 1, 1);
}
