//! Deterministic live Vulkan checks. Each shader runs with fresh storage and a scalar reference.
const std = @import("std");
const spindle = @import("spindle");
const rt = spindle.vk.runtime;
const quant = spindle.format.quant;
const Allocator = std.mem.Allocator;
const Buffer = rt.Buffer;
const bytes = std.mem.sliceAsBytes;
const seed = 0x5eed_2047;
const eps: f32 = 1e-5;

pub fn run(gpa: Allocator, io: std.Io, out: *std.Io.Writer, index: ?usize) !void {
    const start = std.Io.Timestamp.now(io, .awake);
    var ctx = try rt.Context.initDevice(gpa, index);
    defer ctx.deinit();
    const uuid = ctx.deviceUuid();
    try out.print("gpu-test {s} uuid={s} seed=0x{x}\n", .{ ctx.deviceName(), std.fmt.bytesToHex(uuid, .lower), seed });
    try out.flush();
    for (0..10) |_| {
        var other = try rt.Context.initDevice(gpa, index);
        defer other.deinit();
        if (!std.mem.eql(u8, &uuid, &other.deviceUuid())) return error.AdapterChanged;
    }
    try staging(&ctx);
    try rollover(&ctx);
    try out.writeAll("PASS 10 context cycles, 68 MiB staged copy with guards, 2049 dispatches, batch and push guards\n");
    var prng = std.Random.DefaultPrng.init(seed);
    inline for (spindle.shaders.all) |shader| {
        try out.print("{s} ", .{shader.name});
        try out.flush();
        var c = try Case.init(&ctx, shader, prng.random());
        defer c.deinit();
        try @field(Tests, shader.name)(&c);
        if (c.checks == 0) return error.NoComparison;
        try out.print("PASS (checks={d}, max_abs={d:.8})\n", .{ c.checks, c.largest });
    }
    try out.writeAll("RoPE uses base 2^32 at 65535 to isolate trigonometry from FP32 power rounding. All RoPE checks use atol=rtol=1e-4.\n");
    try @import("gpu_batch_test.zig").run(gpa, out, index);
    const elapsed = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    try out.print("PASS {d} shaders in {d} ms\n", .{ spindle.shaders.all.len, elapsed });
}

/// Correctness and latency of the host-memory all-reduce between two adapters.
pub fn allReduce(gpa: Allocator, io: std.Io, out: *std.Io.Writer, ids: [2]usize, sync: spindle.vk.tp.Sync) !void {
    const tp = spindle.vk.tp;
    var gpus: [2]tp.Gpu = undefined;
    gpus[0] = try tp.Gpu.initOpts(gpa, ids[0], false);
    defer gpus[0].deinit();
    gpus[1] = try tp.Gpu.initOpts(gpa, ids[1], false);
    defer gpus[1].deinit();
    if (std.mem.eql(u8, &gpus[0].ctx.uuid, &gpus[1].ctx.uuid)) return error.DuplicateAdapter;
    try tp.checkRecovery(gpa, io, &gpus, sync);
    try out.print("{t}: recovers from a refused submission and a missing reduction\n", .{sync});
    for ([_]u32{ 2048, 16384, 131072 }) |n| {
        for ([_]u32{ 1, 80 }) |chain| {
            const r = try tp.benchAllReduce(gpa, io, &gpus, n, chain, if (chain == 1) 200 else 20, sync);
            try out.print("{t}: all-reduce {d} floats, {d} per submit: {d:.1} us each, max_err={d:.6}\n", .{ sync, n, chain, r.us, r.max_err });
            try out.flush();
            if (!std.math.isFinite(r.max_err) or r.max_err > 1e-4) return error.Mismatch;
        }
    }
}

fn staging(ctx: *rt.Context) !void {
    // Force staging even when the device-local heap is also host coherent.
    const n = 68 * 1024 * 1024;
    const guard = 64;
    var buf = try ctx.createBuffer(n + guard * 2, false);
    defer buf.deinit(ctx);
    const input = try ctx.gpa.alloc(u32, n / 4);
    defer ctx.gpa.free(input);
    const result = try ctx.gpa.alloc(u8, n + guard * 2);
    defer ctx.gpa.free(result);
    for (input, 0..) |*x, i| x.* = @as(u32, @intCast(i)) *% 0x9e3779b9 +% seed;
    const left: [guard]u8 = @splat(0x5a);
    const right: [guard]u8 = @splat(0xa5);
    try ctx.uploadStaged(&buf, 0, &left);
    try ctx.uploadStaged(&buf, n + guard, &right);
    try ctx.uploadStaged(&buf, guard, bytes(input));
    try ctx.downloadStaged(&buf, 0, result);
    if (!std.mem.eql(u8, &left, result[0..guard]) or !std.mem.eql(u8, &right, result[n + guard ..])) return error.GuardCorrupted;
    if (!std.mem.eql(u8, bytes(input), result[guard..][0..n])) return error.StagingMismatch;
}

fn rejected(expected: rt.Error, result: rt.Error!void) !void {
    result catch |err| {
        if (err != expected) return err;
        return;
    };
    return error.MissingRejection;
}

fn rollover(ctx: *rt.Context) !void {
    const shader = spindle.shaders.get("add_inplace");
    const code = try shader.build(ctx.gpa);
    defer ctx.gpa.free(code);
    var p = try ctx.createPipeline(code, shader.bindings, shader.push_bytes);
    defer p.deinit(ctx);
    var sum = try ctx.createBuffer(16, false);
    defer sum.deinit(ctx);
    var one = try ctx.createBuffer(16, true);
    defer one.deinit(ctx);
    var value = [_]f32{0};
    try sum.upload(ctx, bytes(&value));
    try one.upload(ctx, bytes(&[_]f32{1}));
    const pair = [_]*const Buffer{ &sum, &one };
    try ctx.beginBatch();
    try rejected(error.InvalidPushConstants, ctx.dispatch(&p, &pair, &.{}, 1, 1, 1));
    try rejected(error.InvalidPushConstants, ctx.dispatch(&p, &pair, bytes(&[_]u32{ 1, 1 }), 1, 1, 1));
    for (0..2049) |i| {
        try ctx.dispatch(&p, &pair, bytes(&[_]u32{1}), 1, 1, 1);
        if (i == 1) {
            try rejected(error.BatchInProgress, sum.upload(ctx, bytes(&value)));
            try rejected(error.BatchInProgress, one.download(ctx, bytes(&value)));
        }
    }
    if (ctx.sets_used != 1) return error.NoPoolRollover;
    try ctx.endBatch();
    try sum.download(ctx, bytes(&value));
    _ = try spindle.compare(&value, &.{2049}, 0, 0);
}

const Case = struct {
    ctx: *rt.Context,
    pipeline: rt.Pipeline,
    arena: std.heap.ArenaAllocator,
    buffers: std.ArrayList(*Buffer) = .empty,
    random: std.Random,
    largest: f32 = 0,
    checks: usize = 0,

    fn init(ctx: *rt.Context, shader: spindle.shaders.Shader, random: std.Random) !Case {
        const code = try shader.build(ctx.gpa);
        defer ctx.gpa.free(code);
        return .{ .ctx = ctx, .pipeline = try ctx.createPipeline(code, shader.bindings, shader.push_bytes), .arena = std.heap.ArenaAllocator.init(ctx.gpa), .random = random };
    }

    fn deinit(c: *Case) void {
        for (c.buffers.items) |b| b.deinit(c.ctx);
        c.arena.deinit();
        c.pipeline.deinit(c.ctx);
    }

    fn alloc(c: *Case, comptime T: type, n: usize) ![]T {
        return c.arena.allocator().alloc(T, n);
    }

    fn floats(c: *Case, n: usize) ![]f32 {
        const x = try c.alloc(f32, n);
        c.fill(x);
        return x;
    }

    fn fill(c: *Case, x: []f32) void {
        for (x) |*v| v.* = c.random.float(f32) * 2 - 1;
    }

    fn halves(c: *Case, n: usize) ![]f16 {
        const x = try c.alloc(f16, n);
        for (x) |*v| v.* = @floatCast(c.random.float(f32) - 0.5);
        return x;
    }

    fn input(c: *Case, values: anytype) !*Buffer {
        const raw = bytes(values);
        const a = c.arena.allocator();
        const b = try a.create(Buffer);
        b.* = try c.ctx.createBuffer(std.mem.alignForward(usize, raw.len, 4), false);
        errdefer b.deinit(c.ctx);
        try b.upload(c.ctx, raw);
        try c.buffers.append(a, b);
        return b;
    }

    fn output(c: *Case, n: usize) !*Buffer {
        const poison = try c.alloc(f32, n);
        @memset(poison, std.math.nan(f32));
        return c.input(poison);
    }

    fn dispatch(c: *Case, buffers: []const *const Buffer, pc: []const u32, x: u32, y: u32) !void {
        try c.ctx.beginBatch();
        try c.ctx.dispatch(&c.pipeline, buffers, bytes(pc), x, y, 1);
        try c.ctx.endBatch();
    }

    fn check(c: *Case, b: *Buffer, expected: []const f32, tol: f32) !void {
        const actual = try c.alloc(f32, expected.len);
        try b.download(c.ctx, bytes(actual));
        const delta = spindle.compare(actual, expected, tol, tol) catch |err| {
            for (actual, expected, 0..) |a, e, i| {
                if (!std.math.isFinite(a) or !std.math.isFinite(e) or @abs(a - e) > tol + tol * @abs(e)) {
                    std.debug.print("element {d}, actual {d}, expected {d}, atol=rtol={d}\n", .{ i, a, e, tol });
                    break;
                }
            }
            return err;
        };
        if (tol == 0 and !std.mem.eql(u8, bytes(actual), bytes(expected))) return error.BitMismatch;
        c.checks += 1;
        if (delta > c.largest) c.largest = delta;
    }
};

fn groups(n: u32) u32 {
    return (n + 63) / 64;
}
fn silu(x: f32) f32 {
    return x / (1 + @exp(-x));
}
fn geluRef(x: f32) f32 {
    return 0.5 * x * (1 + std.math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
}

const Tests = struct {
    fn vec_scale(c: *Case) !void {
        const x = try c.floats(1027);
        const y = try c.output(x.len);
        try c.dispatch(&.{ try c.input(x), y }, &.{ 1027, @bitCast(@as(f32, 3.25)) }, groups(1027), 1);
        for (x) |*v| v.* *= 3.25;
        try c.check(y, x, 1e-6);
    }

    fn matvec_f16(c: *Case) !void {
        try matrix(c, 1, 67, 128, .matvec);
    }
    fn linear(c: *Case) !void {
        try matrix(c, 3, 73, 46, .linear);
    }
    fn gemm(c: *Case) !void {
        try matrix(c, 70, 75, 48, .gemm);
    }

    fn matrix(c: *Case, comptime m: u32, comptime n: u32, comptime k: u32, comptime mode: enum { matvec, linear, gemm }) !void {
        try spindle.kernels.dense_f16.validateK(k);
        const x = try c.floats(m * k);
        const w = try c.halves(n * k);
        const bias = try c.floats(n);
        const dx = try c.input(x);
        const dw = try c.input(w);
        const ref = try c.alloc(f32, m * n);
        for (0..if (mode == .matvec) @as(usize, 1) else 2) |flag| {
            const y = try c.output(ref.len);
            if (mode == .matvec) {
                try c.dispatch(&.{ dx, dw, y }, &.{ n, k / 2 }, groups(n), 1);
            } else {
                const db = try c.input(if (flag == 0) bias[0..4] else bias);
                try c.dispatch(&.{ dx, dw, db, y }, &.{ m, n, k, @intCast(flag) }, groups(n), if (mode == .linear) m else groups(m));
            }
            for (ref, 0..) |*value, i| {
                var acc: f32 = if (flag == 1) bias[i % n] else 0;
                for (0..k) |j| acc += x[i / n * k + j] * @as(f32, w[i % n * k + j]);
                value.* = acc;
            }
            try c.check(y, ref, 1e-5);
        }
    }

    fn conv1d(c: *Case) !void {
        const ci = 6;
        const co = 67;
        const t = 17;
        const x = try c.floats(ci * t);
        const w = try c.halves(co * ci * 3);
        const b = try c.floats(co);
        b[0] = 50;
        b[1] = -50;
        for (0..2) |layout| {
            const stride = layout + 1;
            const len = (t + stride - 1) / stride;
            const ref = try c.alloc(f32, len * co);
            for (ref, 0..) |*r, i| {
                var acc = b[i % co];
                for (0..ci) |ch| {
                    for (0..3) |j| {
                        const at = i / co * stride + j;
                        if (at == 0 or at > t) continue;
                        const idx = if (layout == 0) ch * t + at - 1 else (at - 1) * ci + ch;
                        acc += x[idx] * @as(f32, w[(i % co * ci + ch) * 3 + j]);
                    }
                }
                r.* = geluRef(acc);
            }
            const y = try c.output(ref.len);
            try c.dispatch(&.{ try c.input(x), try c.input(w), try c.input(b), y }, &.{ ci, co, t, @intCast(len), @intCast(stride), @intCast(layout) }, groups(co), @intCast(len));
            try c.check(y, ref, 1e-4);
        }
    }

    fn embed_pos(c: *Case) !void {
        const d = 130;
        const tok = try c.halves(8 * d);
        const pos = try c.floats(9 * d);
        const ref = try c.alloc(f32, d);
        for (ref, 0..) |*v, i| v.* = @as(f32, tok[5 * d + i]) + pos[7 * d + i];
        const y = try c.output(d);
        try c.dispatch(&.{ try c.input(tok), try c.input(pos), y }, &.{ d, 5, 7 }, groups(d), 1);
        try c.check(y, ref, 1e-6);
    }

    fn q4_k(c: *Case) !void {
        try quantized(c, quant.Q4_KBlock, quant.dotQ4_KScalar);
    }
    fn q6_k(c: *Case) !void {
        try quantized(c, quant.Q6_KBlock, quant.dotQ6_KScalar);
    }
    fn quantized(c: *Case, comptime Block: type, comptime dot: anytype) !void {
        const n = 37;
        const k = 512;
        const stride = 16;
        try spindle.kernels.kquant.validateK(k);
        const x = try c.floats(k);
        const blocks = try c.alloc(Block, n * k / 256);
        c.random.bytes(bytes(blocks));
        for (blocks, 0..) |*b, i| {
            b.d = @floatCast(@as(f32, @floatFromInt(i % 7)) / 16384);
            if (Block == quant.Q4_KBlock) b.dmin = 0.00390625;
        }
        const ref = try c.alloc(f32, n);
        for (ref, 0..) |*v, i| v.* = dot(&blocks[2 * i], x[0..256]) + dot(&blocks[2 * i + 1], x[256..512]);
        const y = try c.output(n);
        try c.dispatch(&.{ try c.input(x), try c.input(blocks), y }, &.{ n, k, stride }, stride, (n + stride - 1) / stride);
        try c.check(y, ref, 1e-4);
    }

    fn add_inplace(c: *Case) !void {
        const n = 259;
        const ref = try c.floats(n);
        const x = try c.input(ref);
        try c.dispatch(&.{ x, x }, &.{n}, groups(n), 1);
        for (ref) |*v| v.* *= 2;
        try c.check(x, ref, 0);
    }

    fn copy_kv(c: *Case) !void {
        const d = 137;
        const src = try c.floats(d);
        src[0] = -0.0;
        const cache = try c.floats(5 * d);
        const dst = try c.input(cache);
        try c.dispatch(&.{ try c.input(src), dst }, &.{ d, 3 }, groups(d), 1);
        @memcpy(cache[d * 3 ..][0..d], src);
        try c.check(dst, cache, 0);
    }

    fn gelu(c: *Case) !void {
        try activation(c, false);
    }
    fn swiglu(c: *Case) !void {
        try activation(c, true);
    }

    fn activation(c: *Case, comptime gated: bool) !void {
        const n = 1001;
        const values = try c.floats(n);
        const up = try c.floats(n);
        for (values, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i)) - 500) / 10;
        const x = try c.input(values);
        const y = if (gated) try c.output(n) else x;
        if (gated) {
            try c.dispatch(&.{ x, try c.input(up), y }, &.{n}, groups(n), 1);
        } else try c.dispatch(&.{x}, &.{n}, groups(n), 1);
        for (values, up) |*v, u| v.* = if (gated) silu(v.*) * u else geluRef(v.*);
        try c.check(y, values, 1e-4);
    }

    fn layer_norm(c: *Case) !void {
        try normalize(c, .layer);
    }
    fn rms_norm(c: *Case) !void {
        try normalize(c, .rms);
    }
    fn rms_norm_gated_silu(c: *Case) !void {
        try normalize(c, .gated);
    }

    fn normalize(c: *Case, comptime mode: enum { layer, rms, gated }) !void {
        const d = 130;
        const rows = 5;
        const x = try c.floats(rows * d);
        @memset(x[0..d], 0);
        const w = try c.floats(d);
        const aux = try c.floats(if (mode == .gated) x.len else d);
        const ref = try c.alloc(f32, x.len);
        for (0..rows) |r| {
            const row = x[r * d ..][0..d];
            var mean: f32 = 0;
            if (mode == .layer) {
                for (row) |v| mean += v;
                mean /= d;
            }
            var ss: f32 = 0;
            for (row) |v| ss += (v - mean) * (v - mean);
            for (row, 0..) |v, j| {
                const i = r * d + j;
                const base = (v - mean) / @sqrt(ss / d + eps) * w[j];
                ref[i] = switch (mode) {
                    .layer => base + aux[j],
                    .rms => base,
                    .gated => base * silu(aux[i]),
                };
            }
        }
        for ([_]bool{ false, true }) |alias| {
            const dx = try c.input(x);
            const dw = try c.input(w);
            const y = if (alias) dx else try c.output(x.len);
            const pc = [_]u32{ rows, d, @bitCast(eps) };
            if (mode == .rms) {
                try c.dispatch(&.{ dx, dw, y }, &pc, rows, 1);
            } else try c.dispatch(&.{ dx, dw, try c.input(aux), y }, &pc, if (mode == .layer) groups(rows) else rows, 1);
            try c.check(y, ref, 1e-5);
        }
    }

    fn split_q_gate(c: *Case) !void {
        const d = 256;
        const heads = 3;
        const q = try c.alloc(f32, heads * d);
        const gate = try c.alloc(f32, q.len);
        const both = try c.floats(q.len * 2);
        for (0..heads) |h| {
            @memcpy(q[h * d ..][0..d], both[2 * h * d ..][0..d]);
            @memcpy(gate[h * d ..][0..d], both[(2 * h + 1) * d ..][0..d]);
        }
        const dq = try c.output(q.len);
        const dg = try c.output(gate.len);
        try c.dispatch(&.{ try c.input(both), dq, dg }, &.{ heads, d }, groups(heads * d), 1);
        try c.check(dq, q, 0);
        try c.check(dg, gate, 0);
    }

    fn rope(c: *Case) !void {
        const d = 256;
        const heads = 3;
        const half = 32;
        for ([_]u32{ 0, 17, 2047, 65535 }) |pos| {
            // With base 2^32 each frequency is 2^-j. This isolates large-angle
            // sin/cos from device-specific pow rounding amplified by position.
            const base: f32 = if (pos == 65535) 0x1p32 else 10_000_000;
            const ref = try c.floats(heads * d);
            const buf = try c.input(ref);
            for (0..heads) |h| {
                for (0..half) |j| {
                    const frequency = if (pos == 65535) 1 / @as(f32, @floatFromInt(@as(u32, 1) << @intCast(j))) else std.math.pow(f32, base, -@as(f32, @floatFromInt(j)) / half);
                    const theta = @as(f32, @floatFromInt(pos)) * frequency;
                    const i = h * d + j;
                    const a = ref[i];
                    const b = ref[i + half];
                    ref[i] = a * @cos(theta) - b * @sin(theta);
                    ref[i + half] = a * @sin(theta) + b * @cos(theta);
                }
            }
            try c.dispatch(&.{buf}, &.{ heads, d, 2 * half, pos, @bitCast(base) }, heads, 1);
            try c.check(buf, ref, 1e-4);
        }
    }

    fn mha(c: *Case) !void {
        try attention(c, false);
    }
    fn gqa(c: *Case) !void {
        try attention(c, true);
    }

    fn attention(c: *Case, comptime gated: bool) !void {
        const d = if (gated) 256 else 64;
        const kv_heads = 2;
        const heads = if (gated) 4 else kv_heads;
        const q_len = if (gated) 1 else 3;
        const scale: f32 = 1.0 / @sqrt(@as(f32, d));
        const q = try c.floats(q_len * heads * d);
        const gate = try c.floats(heads * d);
        const k = try c.floats(2047 * kv_heads * d);
        const v = try c.floats(k.len);
        const dq = try c.input(q);
        const dk = try c.input(k);
        const dv = try c.input(v);
        const dg = try c.input(gate);
        const scores = try c.alloc(f32, 2047);
        const ref = try c.alloc(f32, q.len);
        for ([_]u32{ 1, 2, 64, 2047, 3 }) |len| {
            const causal = len == 3;
            if (gated and causal) continue;
            const y = try c.output(q.len);
            if (gated) {
                try c.dispatch(&.{ dq, dk, dv, dg, y }, &.{ len, heads, kv_heads, d, @bitCast(scale), 0 }, heads, 1);
            } else try c.dispatch(&.{ dq, dk, dv, y }, &.{ q_len, len, heads, d, @intFromBool(causal), @bitCast(scale) }, q_len, heads);
            // Two passes over each row, independent of the shader's online softmax.
            for (0..q_len * heads) |row| {
                const count = if (causal) row / heads + 1 else len;
                const group = (row % heads) / (heads / kv_heads);
                var peak: f32 = -std.math.inf(f32);
                for (scores[0..count], 0..) |*s, t| {
                    const start = (t * kv_heads + group) * d;
                    s.* = 0;
                    for (0..d) |i| s.* += q[row * d + i] * k[start + i];
                    s.* *= scale;
                    if (s.* > peak) peak = s.*;
                }
                const dst = ref[row * d ..][0..d];
                @memset(dst, 0);
                var total: f32 = 0;
                for (scores[0..count], 0..) |s, t| {
                    const weight = @exp(s - peak);
                    total += weight;
                    const start = (t * kv_heads + group) * d;
                    for (dst, 0..) |*r, i| r.* += weight * v[start + i];
                }
                for (dst, 0..) |*r, i| {
                    r.* /= total;
                    if (gated) r.* /= 1 + @exp(-gate[row * d + i]);
                }
            }
            try c.check(y, ref, 1e-4);
        }
    }

    fn ssm_conv1d_silu(c: *Case) !void {
        const n = 193;
        const w = try c.floats(n * 4);
        const state = try c.floats(n * 3);
        const dw = try c.input(w);
        const ds = try c.input(state);
        const ref = try c.alloc(f32, n);
        for (0..4) |_| {
            const x = try c.floats(n);
            const y = try c.output(n);
            try c.dispatch(&.{ try c.input(x), ds, dw, y }, &.{n}, groups(n), 1);
            for (ref, 0..) |*r, i| {
                var acc = x[i] * w[4 * i + 3];
                for (0..3) |j| acc += state[j * n + i] * w[4 * i + j];
                r.* = silu(acc);
            }
            @memcpy(state[0..n], state[n .. 2 * n]);
            @memcpy(state[n .. 2 * n], state[2 * n ..]);
            @memcpy(state[2 * n ..], x);
            try c.check(y, ref, 1e-4);
            try c.check(ds, state, 0);
        }
    }

    fn deltanet_step(c: *Case) !void {
        const heads = 2;
        const d = 128;
        const inner = heads * d;
        const state = try c.floats(heads * d * d);
        const alpha = try c.floats(heads);
        const beta = try c.floats(heads);
        const a = [_]f32{ -0.125, -0.65 };
        const bias = try c.floats(heads);
        const qkv = try c.floats(inner * 3);
        const ref = try c.alloc(f32, inner);
        const ds = try c.input(state);
        const da = try c.input(&a);
        const dbias = try c.input(bias);
        const dx = try c.input(qkv);
        const dalpha = try c.input(alpha);
        const dbeta = try c.input(beta);
        const y = try c.output(inner);
        for (0..32) |_| {
            c.fill(qkv);
            c.fill(alpha);
            c.fill(beta);
            try dx.upload(c.ctx, bytes(qkv));
            try dalpha.upload(c.ctx, bytes(alpha));
            try dbeta.upload(c.ctx, bytes(beta));
            try c.dispatch(&.{ dx, dalpha, dbeta, da, dbias, ds, y }, &.{ heads, d, @bitCast(eps) }, d, heads);
            for (0..heads) |h| {
                const q = qkv[h * d ..][0..d];
                const k = qkv[inner + h * d ..][0..d];
                const v = qkv[2 * inner + h * d ..][0..d];
                var qq: f32 = 0;
                var kk: f32 = 0;
                for (q, k) |qi, ki| {
                    qq += qi * qi;
                    kk += ki * ki;
                }
                for (q, k) |*qi, *ki| {
                    qi.* /= @sqrt(d * (qq + eps));
                    ki.* /= @sqrt(kk + eps);
                }
                const decay = @exp(a[h] * @log(1 + @exp(alpha[h] + bias[h])));
                const mix = 1 / (1 + @exp(-beta[h]));
                for (v, 0..) |value, j| {
                    const row = h * d + j;
                    const weights = state[row * d ..][0..d];
                    var prediction: f32 = 0;
                    for (weights, k) |*w, ki| {
                        w.* *= decay;
                        prediction += w.* * ki;
                    }
                    const delta = mix * (value - prediction);
                    ref[row] = 0;
                    for (weights, k, q) |*w, ki, qi| {
                        w.* += delta * ki;
                        ref[row] += w.* * qi;
                    }
                }
            }
            try c.check(y, ref, 1e-4);
        }
        try c.check(ds, state, 1e-4);
    }
};
