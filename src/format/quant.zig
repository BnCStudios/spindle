const std = @import("std");

pub const Q8_0Block = extern struct {
    d: f16,
    qs: [32]i8,
};

pub const Q2_KBlock = extern struct {
    scales: [16]u8,
    qs: [64]u8,
    d: f16,
    dmin: f16,
};

pub const Q4_KBlock = extern struct {
    d: f16,
    dmin: f16,
    scales: [12]u8,
    qs: [128]u8,
};

pub const Q5_KBlock = extern struct {
    d: f16,
    dmin: f16,
    scales: [12]u8,
    qh: [32]u8,
    qs: [128]u8,
};

pub const Q6_KBlock = extern struct {
    ql: [128]u8,
    qh: [64]u8,
    scales: [16]i8,
    d: f16,
};

pub const IQ2_XXSBlock = extern struct {
    d: f16,
    qs: [64]u8,
};

pub const IQ2_XSBlock = extern struct {
    d: f16,
    qs: [64]u8,
    scales: [8]u8,
};

pub const IQ2_SBlock = extern struct {
    d: f16,
    qs: [64]u8,
    qh: [8]u8,
    scales: [8]u8,
};

pub const IQ3_XXSBlock = extern struct {
    d: f16,
    qs: [96]u8,
};

pub const IQ3_SBlock = extern struct {
    d: f16,
    qs: [64]u8,
    qh: [8]u8,
    signs: [32]u8,
    scales: [4]u8,
};

pub const IQ4_XSBlock = extern struct {
    d: f16,
    scales_h: u16,
    scales_l: [4]u8,
    qs: [128]u8,
};

comptime {
    std.debug.assert(@sizeOf(Q8_0Block) == 34);
    std.debug.assert(@sizeOf(Q2_KBlock) == 84);
    std.debug.assert(@sizeOf(Q4_KBlock) == 144);
    std.debug.assert(@sizeOf(Q5_KBlock) == 176);
    std.debug.assert(@sizeOf(Q6_KBlock) == 210);
    std.debug.assert(@sizeOf(IQ2_XXSBlock) == 66);
    std.debug.assert(@sizeOf(IQ2_XSBlock) == 74);
    std.debug.assert(@sizeOf(IQ2_SBlock) == 82);
    std.debug.assert(@sizeOf(IQ3_XXSBlock) == 98);
    std.debug.assert(@sizeOf(IQ3_SBlock) == 110);
    std.debug.assert(@sizeOf(IQ4_XSBlock) == 136);
}

pub inline fn sanitizeScale(raw: f16) f32 {
    const f: f32 = @floatCast(raw);
    if (!std.math.isFinite(f)) return 0.0;
    if (@abs(f) < 1e-12) return 0.0;
    return f;
}

pub fn dotQ8_0Scalar(block: *const Q8_0Block, x: *const [32]f32) f32 {
    const d = sanitizeScale(block.d);
    if (d == 0.0) return 0.0;
    var acc: f32 = 0.0;
    for (0..32) |i| {
        acc += @as(f32, @floatFromInt(block.qs[i])) * x[i];
    }
    return d * acc;
}

pub fn dotQ8_0Simd(block: *const Q8_0Block, x: *const [32]f32) f32 {
    const d = sanitizeScale(block.d);
    if (d == 0.0) return 0.0;
    var acc: @Vector(8, f32) = @splat(0.0);
    inline for (0..4) |c| {
        const base = c * 8;
        const qi: @Vector(8, i8) = block.qs[base..][0..8].*;
        const qf: @Vector(8, f32) = @floatFromInt(qi);
        const xv: @Vector(8, f32) = x[base..][0..8].*;
        acc += qf * xv;
    }
    return d * @reduce(.Add, acc);
}

pub fn decodeQ4KScaleMin(j: usize, scales: *const [12]u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{ .sc = scales[j] & 63, .m = scales[j + 4] & 63 };
    }
    return .{
        .sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
        .m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
    };
}

pub fn dotQ4_KScalar(block: *const Q4_KBlock, x: *const [256]f32) f32 {
    const d = sanitizeScale(block.d);
    const dmin = sanitizeScale(block.dmin);
    var sum: f32 = 0.0;
    var is: usize = 0;
    var q_off: usize = 0;
    var j: usize = 0;
    while (j < 256) : (j += 64) {
        const sm1 = decodeQ4KScaleMin(is, &block.scales);
        const sm2 = decodeQ4KScaleMin(is + 1, &block.scales);
        const d1 = d * @as(f32, @floatFromInt(sm1.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm1.m));
        const d2 = d * @as(f32, @floatFromInt(sm2.sc));
        const m2 = dmin * @as(f32, @floatFromInt(sm2.m));
        for (0..32) |l| {
            const q = block.qs[q_off + l];
            sum += (d1 * @as(f32, @floatFromInt(q & 0x0F)) - m1) * x[j + l];
            sum += (d2 * @as(f32, @floatFromInt(q >> 4)) - m2) * x[j + 32 + l];
        }
        q_off += 32;
        is += 2;
    }
    return sum;
}

test "Q8_0 SIMD matches scalar and sanitizes NaN" {
    var blk = Q8_0Block{ .d = @floatCast(@as(f32, 0.25)), .qs = undefined };
    var x: [32]f32 = undefined;
    for (0..32) |i| {
        blk.qs[i] = @intCast(@as(i32, @intCast(i)) - 16);
        x[i] = @as(f32, @floatFromInt(i)) * 0.125 - 2.0;
    }
    const s = dotQ8_0Scalar(&blk, &x);
    const v = dotQ8_0Simd(&blk, &x);
    try std.testing.expectApproxEqAbs(s, v, 1e-4);

    blk.d = std.math.nan(f16);
    try std.testing.expectEqual(@as(f32, 0.0), dotQ8_0Simd(&blk, &x));
}

pub fn dequantQ6_KBlock(block: *const Q6_KBlock, out: *[256]f32) void {
    const d = sanitizeScale(block.d);
    if (d == 0.0) {
        @memset(out, 0.0);
        return;
    }
    inline for (0..2) |n128| {
        const ql_base = n128 * 64;
        const qh_base = n128 * 32;
        const sc_base = n128 * 8;
        const out_base = n128 * 128;
        for (0..32) |l| {
            const is = l / 16;
            const ql0 = block.ql[ql_base + l];
            const ql1 = block.ql[ql_base + l + 32];
            const qh = block.qh[qh_base + l];
            const q1: i32 = @as(i32, @intCast((ql0 & 0x0F) | (((qh >> 0) & 3) << 4))) - 32;
            const q2: i32 = @as(i32, @intCast((ql1 & 0x0F) | (((qh >> 2) & 3) << 4))) - 32;
            const q3: i32 = @as(i32, @intCast((ql0 >> 4) | (((qh >> 4) & 3) << 4))) - 32;
            const q4: i32 = @as(i32, @intCast((ql1 >> 4) | (((qh >> 6) & 3) << 4))) - 32;
            out[out_base + l + 0] = d * @as(f32, @floatFromInt(block.scales[sc_base + is + 0])) * @as(f32, @floatFromInt(q1));
            out[out_base + l + 32] = d * @as(f32, @floatFromInt(block.scales[sc_base + is + 2])) * @as(f32, @floatFromInt(q2));
            out[out_base + l + 64] = d * @as(f32, @floatFromInt(block.scales[sc_base + is + 4])) * @as(f32, @floatFromInt(q3));
            out[out_base + l + 96] = d * @as(f32, @floatFromInt(block.scales[sc_base + is + 6])) * @as(f32, @floatFromInt(q4));
        }
    }
}

pub fn dotQ6_KScalar(block: *const Q6_KBlock, x: *const [256]f32) f32 {
    var w: [256]f32 = undefined;
    dequantQ6_KBlock(block, &w);
    var sum: f32 = 0.0;
    for (0..256) |i| sum += w[i] * x[i];
    return sum;
}

test "Q4_K scale/min decoding and dot finite" {
    var blk = Q4_KBlock{
        .d = @floatCast(@as(f32, 0.5)),
        .dmin = @floatCast(@as(f32, 0.1)),
        .scales = @splat(2),
        .qs = @splat(0x53),
    };
    var x: [256]f32 = @splat(1.0);
    const got = dotQ4_KScalar(&blk, &x);
    try std.testing.expect(std.math.isFinite(got));
    try std.testing.expect(got > 0.0);
}

test "Q6_K dequant and dot handle signed scales and sanitize NaN" {
    var blk: Q6_KBlock = undefined;
    blk.d = @floatCast(@as(f32, 0.25));
    for (&blk.ql, 0..) |*v, i| v.* = @intCast((i * 13 + 7) & 0xFF);
    for (&blk.qh, 0..) |*v, i| v.* = @intCast((i * 29 + 3) & 0xFF);
    for (&blk.scales, 0..) |*s, i| s.* = @intCast(@as(i32, @intCast(i)) - 8);

    var w: [256]f32 = undefined;
    dequantQ6_KBlock(&blk, &w);
    var x: [256]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.09);

    var ref: f32 = 0.0;
    for (0..256) |i| ref += w[i] * x[i];
    const got = dotQ6_KScalar(&blk, &x);
    try std.testing.expectApproxEqAbs(ref, got, 1e-5);
    // Element 0: ql0=7 (lo=7), qh=3 (bits 0..1 = 3 -> +48), q1=55-32=23, sc=-8, d=0.25 => -46.0
    try std.testing.expectApproxEqAbs(@as(f32, -46.0), w[0], 1e-5);

    blk.d = std.math.nan(f16);
    try std.testing.expectEqual(@as(f32, 0.0), dotQ6_KScalar(&blk, &x));
}

test "Q8_0 signed endpoints and zero scale have exact golden dots" {
    const x: [32]f32 = @splat(1);
    var block = Q8_0Block{ .d = 0.5, .qs = @splat(-128) };
    block.qs[31] = 127;
    for ([_]f16{ 0.5, 0, 65504 }) |scale| {
        block.d = scale;
        const expected = @as(f32, scale) * (31 * -128 + 127);
        try std.testing.expectEqual(expected, dotQ8_0Scalar(&block, &x));
        try std.testing.expectEqual(expected, dotQ8_0Simd(&block, &x));
    }
}

test "Q4_K golden dot spans both scale encodings and both nibbles" {
    // All six-bit scales/minima are 63. Weight pairs are -15.75 and 456.75.
    var b = Q4_KBlock{ .d = 0.5, .dmin = 0.25, .scales = @splat(255), .qs = @splat(0xf0) };
    var x: [256]f32 = @splat(1);
    for (0..4) |i| @memset(x[i * 64 ..][0..32], -2);
    try std.testing.expectEqual(@as(f32, 128 * (31.5 + 456.75)), dotQ4_KScalar(&b, &x));
    b.d = 0;
    try std.testing.expectEqual(@as(f32, 128 * 15.75), dotQ4_KScalar(&b, &x));
    b.dmin = 0;
    try std.testing.expectEqual(@as(f32, 0), dotQ4_KScalar(&b, &x));
}

test "Q6_K golden dot uses both 128-element halves and signed scale extremes" {
    // Low nibbles are zero, high nibbles 15. Upper bits 00,00,11,11 give -32 and +31.
    var b = Q6_KBlock{ .d = 0.125, .ql = @splat(0xf0), .qh = @splat(0xf0), .scales = @splat(-128) };
    @memset(b.scales[8..], 127);
    var x: [256]f32 = @splat(1);
    @memset(x[128..], -1);
    try std.testing.expectEqual(@as(f32, 64 * 255 * 0.125), dotQ6_KScalar(&b, &x));
    b.d = 0;
    try std.testing.expectEqual(@as(f32, 0), dotQ6_KScalar(&b, &x));
}
