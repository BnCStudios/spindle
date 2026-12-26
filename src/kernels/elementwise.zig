const std = @import("std");
const spv = @import("../vk/spv.zig");
const Allocator = std.mem.Allocator;
const Builder = spv.Builder;
const Op = spv.Op;
const Id = spv.Id;

pub fn emitSilu(sb: *Builder, x: Id) Allocator.Error!Id {
    const one = try sb.constF32(1.0);
    const neg_x = try sb.unOp(Op.f_negate, sb.t_f32, x);
    const sig = try sb.binOp(Op.f_div, sb.t_f32, one, try sb.binOp(Op.f_add, sb.t_f32, one, try sb.glsl1(sb.t_f32, .exp, neg_x)));
    return sb.binOp(Op.f_mul, sb.t_f32, x, sig);
}

pub fn emitSigmoid(sb: *Builder, x: Id) Allocator.Error!Id {
    const one = try sb.constF32(1.0);
    const neg_x = try sb.unOp(Op.f_negate, sb.t_f32, x);
    return sb.binOp(Op.f_div, sb.t_f32, one, try sb.binOp(Op.f_add, sb.t_f32, one, try sb.glsl1(sb.t_f32, .exp, neg_x)));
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

/// `dst[i] += src[i]`. Bindings: 0=dst, 1=src. Push (4B): `{ n }`.
pub fn buildAddInplaceHybrid(gpa: Allocator) Allocator.Error![]u32 {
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

/// Copies `src[0..D]` into `dst[pos * D .. pos * D + D]`.
/// Bindings: 0=src, 1=dst. Push (8B): `{ D, pos }`.
pub fn buildCopyKvHybrid(gpa: Allocator) Allocator.Error![]u32 {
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
