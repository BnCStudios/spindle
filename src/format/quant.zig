const std = @import("std");
const gguf = @import("gguf.zig");
pub const iq3s_grid = @import("quant_tables.zig").iq3s_grid;

/// Shared IQ4_NL / IQ4_XS codebook.
pub const iq4nl_values = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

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

pub const Q3_KBlock = extern struct {
    /// Upper bit of each element.
    hmask: [32]u8,
    /// Lower two bits.
    qs: [64]u8,
    scales: [12]u8,
    d: f16,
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

pub const IQ4_NLBlock = extern struct {
    d: f16,
    qs: [16]u8,
};

comptime {
    std.debug.assert(@sizeOf(IQ4_NLBlock) == 18);
    std.debug.assert(@sizeOf(Q8_0Block) == 34);
    std.debug.assert(@sizeOf(Q2_KBlock) == 84);
    std.debug.assert(@sizeOf(Q3_KBlock) == 110);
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

/// Signed scale of 16-element group `j` (0..16) of a `Q3_K` block.
pub fn decodeQ3KScale(j: usize, scales: *const [12]u8) i8 {
    const low = if (j < 8) scales[j] & 15 else scales[j - 8] >> 4;
    const high = (scales[8 + j % 4] >> @intCast(2 * (j / 4))) & 3;
    return @as(i8, @intCast(low | high << 4)) - 32;
}

/// Two-bit code of element `e` of a `Q2_K` block, and the lower two bits of one of a `Q3_K` block.
pub fn crumb(qs: *const [64]u8, e: usize) u8 {
    return (qs[e / 128 * 32 + e % 32] >> @intCast(e % 128 / 32 * 2)) & 3;
}

/// Three-bit code of element `e` of a `Q3_K` block. The element is `code - 4` times its scale.
pub fn codeQ3K(b: *const Q3_KBlock, e: usize) u8 {
    return crumb(&b.qs, e) | ((b.hmask[e % 32] >> @intCast(e / 32)) & 1) << 2;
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

fn blockAt(comptime T: type, bytes: []const u8, i: usize) T {
    return std.mem.bytesToValue(T, bytes[i * @sizeOf(T) ..][0..@sizeOf(T)]);
}

/// Scalar reference dequantization of one row (or any whole number of blocks) of raw GGUF data.
pub fn dequantRow(ty: gguf.GgmlType, src: []const u8, out: []f32) error{UnsupportedQuant}!void {
    switch (ty) {
        .f32 => for (out, 0..) |*o, i| {
            o.* = blockAt(f32, src, i);
        },
        .f16 => for (out, 0..) |*o, i| {
            o.* = blockAt(f16, src, i);
        },
        .bf16 => for (out, 0..) |*o, i| {
            o.* = @bitCast(@as(u32, blockAt(u16, src, i)) << 16);
        },
        .q8_0 => for (0..out.len / 32) |i| {
            const b = blockAt(Q8_0Block, src, i);
            for (0..32) |j| out[i * 32 + j] = @as(f32, b.d) * @as(f32, @floatFromInt(b.qs[j]));
        },
        .q2_k => for (0..out.len / 256) |i| {
            const b = blockAt(Q2_KBlock, src, i);
            for (out[i * 256 ..][0..256], 0..) |*o, e| {
                const s = b.scales[e / 16];
                const d = @as(f32, b.d) * @as(f32, @floatFromInt(s & 15));
                o.* = d * @as(f32, @floatFromInt(crumb(&b.qs, e))) - @as(f32, b.dmin) * @as(f32, @floatFromInt(s >> 4));
            }
        },
        .q3_k => for (0..out.len / 256) |i| {
            const b = blockAt(Q3_KBlock, src, i);
            for (out[i * 256 ..][0..256], 0..) |*o, e| {
                const d = @as(f32, b.d) * @as(f32, @floatFromInt(decodeQ3KScale(e / 16, &b.scales)));
                o.* = d * (@as(f32, @floatFromInt(codeQ3K(&b, e))) - 4);
            }
        },
        .q4_k => for (0..out.len / 256) |i| {
            const b = blockAt(Q4_KBlock, src, i);
            for (0..8) |j| {
                const sm = decodeQ4KScaleMin(j, &b.scales);
                const d = @as(f32, b.d) * @as(f32, @floatFromInt(sm.sc));
                const m = @as(f32, b.dmin) * @as(f32, @floatFromInt(sm.m));
                for (0..32) |l| {
                    const q = b.qs[(j / 2) * 32 + l];
                    out[i * 256 + j * 32 + l] = d * @as(f32, @floatFromInt(if (j % 2 == 0) q & 15 else q >> 4)) - m;
                }
            }
        },
        .q6_k => for (0..out.len / 256) |i| {
            const b = blockAt(Q6_KBlock, src, i);
            dequantQ6_KBlock(&b, out[i * 256 ..][0..256]);
        },
        .iq3_s => for (0..out.len / 256) |i| {
            const b = blockAt(IQ3_SBlock, src, i);
            for (0..64) |g| {
                const ib = g / 8;
                const nib = (b.scales[ib / 2] >> @intCast(4 * (ib % 2))) & 15;
                const db = @as(f32, b.d) * @as(f32, @floatFromInt(1 + 2 * @as(u32, nib)));
                const hi: u32 = (b.qh[ib] >> @intCast(g % 8)) & 1;
                const e = iq3s_grid[b.qs[g] | (hi << 8)];
                for (0..4) |j| {
                    const mag: f32 = @floatFromInt((e >> @intCast(8 * j)) & 255);
                    const neg = (b.signs[g / 2] >> @intCast(4 * (g % 2) + j)) & 1 != 0;
                    out[i * 256 + g * 4 + j] = if (neg) -db * mag else db * mag;
                }
            }
        },
        .iq4_xs => for (0..out.len / 256) |i| {
            const b = blockAt(IQ4_XSBlock, src, i);
            for (0..8) |ib| {
                const ls = ((b.scales_l[ib / 2] >> @intCast(4 * (ib % 2))) & 15) | (((b.scales_h >> @intCast(2 * ib)) & 3) << 4);
                const dl = @as(f32, b.d) * (@as(f32, @floatFromInt(ls)) - 32.0);
                for (0..16) |j| {
                    const q = b.qs[ib * 16 + j];
                    out[i * 256 + ib * 32 + j] = dl * @as(f32, @floatFromInt(iq4nl_values[q & 15]));
                    out[i * 256 + ib * 32 + j + 16] = dl * @as(f32, @floatFromInt(iq4nl_values[q >> 4]));
                }
            }
        },
        .iq4_nl => for (0..out.len / 32) |i| {
            const b = blockAt(IQ4_NLBlock, src, i);
            for (0..16) |j| {
                out[i * 32 + j] = @as(f32, b.d) * @as(f32, @floatFromInt(iq4nl_values[b.qs[j] & 15]));
                out[i * 32 + j + 16] = @as(f32, b.d) * @as(f32, @floatFromInt(iq4nl_values[b.qs[j] >> 4]));
            }
        },
        else => return error.UnsupportedQuant,
    }
}

test "dequantRow agrees with the per-block dot references" {
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    var x: [256]f32 = undefined;
    for (&x) |*v| v.* = r.float(f32) - 0.5;
    var w: [256]f32 = undefined;
    var q4: Q4_KBlock = undefined;
    r.bytes(std.mem.asBytes(&q4));
    q4.d = 0.01;
    q4.dmin = 0.02;
    try dequantRow(.q4_k, std.mem.asBytes(&q4), &w);
    var s: f32 = 0;
    for (w, x) |a, b| s += a * b;
    try std.testing.expectApproxEqAbs(dotQ4_KScalar(&q4, &x), s, 1e-4);

    // IQ3_S: codebook entry 0 is all ones, scale nibble 0 => +/- d.
    var q3 = std.mem.zeroes(IQ3_SBlock);
    q3.d = 0.5;
    q3.signs[0] = 0b10;
    try dequantRow(.iq3_s, std.mem.asBytes(&q3), &w);
    try std.testing.expectEqual(@as(f32, 0.5), w[0]);
    try std.testing.expectEqual(@as(f32, -0.5), w[1]);
}

test "Q2_K golden values cover both halves, all four shifts and the split scale byte" {
    var b = Q2_KBlock{ .scales = @splat(0), .qs = @splat(0b11_10_01_00), .d = 0.5, .dmin = 0.25 };
    // Scale 3 and minimum 2 for the first group, 15 and 15 for the last.
    b.scales[0] = 0x23;
    b.scales[15] = 0xff;
    // The second half starts at byte 32: code 3 for its element 0 only.
    b.scales[8] = 0x01;
    b.qs[32] = 0b11;
    var w: [256]f32 = undefined;
    try dequantRow(.q2_k, std.mem.asBytes(&b), &w);
    // The code of a run of 32 elements is its index, so elements 0..16 have code 0.
    for (w[0..16]) |x| try std.testing.expectEqual(@as(f32, -0.5), x);
    for (w[16..128]) |x| try std.testing.expectEqual(@as(f32, 0), x);
    try std.testing.expectEqual(@as(f32, 1.5), w[128]);
    try std.testing.expectEqual(@as(f32, 0), w[129]);
    for (w[240..]) |x| try std.testing.expectEqual(@as(f32, 0.5 * 15 * 3 - 0.25 * 15), x);
}

test "Q3_K golden values cover the scale encoding, the sign offset and every mask bit" {
    // Scale codes 0, 1, 2, ... 15 with upper bits 0..3: the 6-bit code of group j is j | (j % 4) << 4.
    var b = Q3_KBlock{ .hmask = undefined, .qs = @splat(0b11_10_01_00), .scales = undefined, .d = 0.5 };
    for (0..8) |j| b.scales[j] = @intCast(j | (j + 8) << 4);
    for (0..4) |j| b.scales[8 + j] = @intCast(j * 0b01_01_01_01);
    for (0..16) |j| try std.testing.expectEqual(@as(i8, @intCast(j + 16 * (j % 4))) - 32, decodeQ3KScale(j, &b.scales));
    // Mask bit k belongs to elements 32k..32k + 32. It is set for the even runs.
    b.hmask = @splat(0b01010101);
    var w: [256]f32 = undefined;
    try dequantRow(.q3_k, std.mem.asBytes(&b), &w);
    for (w, 0..) |x, e| {
        const run = e / 32;
        const code: f32 = @floatFromInt(run % 4 + if (run % 2 == 0) @as(usize, 4) else 0);
        const j = e / 16;
        try std.testing.expectEqual(0.5 * (@as(f32, @floatFromInt(j + 16 * (j % 4))) - 32) * (code - 4), x);
    }
}

/// The published reference decoder, which walks the block in memory order.
fn referenceCrumbs(comptime three: bool, block: anytype, out: *[256]f32) void {
    var at: usize = 0;
    var group: usize = 0;
    var bit: u3 = 0;
    for (0..2) |half| for (0..4) |j| {
        for (0..2) |side| {
            for (0..16) |l| {
                const low: i32 = (block.qs[half * 32 + side * 16 + l] >> @intCast(2 * j)) & 3;
                if (three) {
                    const set = block.hmask[side * 16 + l] & (@as(u8, 1) << bit) != 0;
                    const s: i32 = decodeQ3KScale(group, &block.scales);
                    out[at] = @as(f32, block.d) * @as(f32, @floatFromInt(s)) * @as(f32, @floatFromInt(low - if (set) @as(i32, 0) else 4));
                } else {
                    const s = block.scales[group];
                    out[at] = @as(f32, block.d) * @as(f32, @floatFromInt(s & 15)) * @as(f32, @floatFromInt(low)) - @as(f32, block.dmin) * @as(f32, @floatFromInt(s >> 4));
                }
                at += 1;
            }
            group += 1;
        }
        bit +%= 1;
    };
}

test "Q2_K and Q3_K agree with the reference decoding order on random blocks" {
    var prng = std.Random.DefaultPrng.init(23);
    for (0..32) |_| {
        var w: [256]f32 = undefined;
        var ref: [256]f32 = undefined;
        var two: Q2_KBlock = undefined;
        prng.random().bytes(std.mem.asBytes(&two));
        two.d = 0.01;
        two.dmin = 0.02;
        try dequantRow(.q2_k, std.mem.asBytes(&two), &w);
        referenceCrumbs(false, two, &ref);
        try std.testing.expectEqualSlices(f32, &ref, &w);
        var three: Q3_KBlock = undefined;
        prng.random().bytes(std.mem.asBytes(&three));
        three.d = 0.01;
        try dequantRow(.q3_k, std.mem.asBytes(&three), &w);
        referenceCrumbs(true, three, &ref);
        try std.testing.expectEqualSlices(f32, &ref, &w);
    }
}
