//! Lossless repacking of GGML blocks into the aligned layouts the matrix kernels read.
//!
//! A row is a sequence of 32-element sub-blocks. Each layout splits it into 16-byte-aligned payload words (`data`) and
//! small per-block words (`head`), so one shader lane owns one sub-block and fetches it with whole `uvec4` loads:
//!   - 4-bit (`q4_k`, `iq3_s`, `iq4_xs`, `iq4_nl`): 4 payload words. Byte `b` of word `p` holds element `8p+b%4` in its low
//!     nibble and `8p+4+b` in its high nibble. `iq3_s` codebook entries are signed odd integers, `2n-15` for a nibble `n`.
//!   - 6-bit (`q6_k`): the low nibbles as above, the upper two bits in `head`.
//!   - 2-bit (`q2_k`): 2 payload words. Element `j` is at bit `8 * (j % 4) + 2 * (j / 4 % 4)` of word `j / 16`.
//!   - 3-bit (`q3_k`): the lower two bits as above, the upper one at bit `8 * (j % 4) + j / 4` of a word in `head`.
//!   - 8-bit (`q8_0`): 8 payload words, biased by 128 so that the bytes are unsigned.
//!   - `f32`, `f16`, `bf16`: unchanged, 32/16/16 payload words.
const std = @import("std");
const gguf = @import("gguf.zig");
const quant = @import("quant.zig");
const Type = gguf.GgmlType;

pub const Layout = struct {
    /// Payload words per 32 elements.
    data: usize,
    /// Header words per `unit` elements.
    head: usize,
    unit: usize,

    pub fn dataWords(l: Layout, rows: usize, cols: usize) usize {
        return rows * (cols / 32) * l.data;
    }
    pub fn headWords(l: Layout, rows: usize, cols: usize) usize {
        return rows * (cols / l.unit) * l.head;
    }
};

pub fn layout(ty: Type) ?Layout {
    return switch (ty) {
        .q2_k => .{ .data = 2, .head = 5, .unit = 256 },
        .q3_k => .{ .data = 2, .head = 13, .unit = 256 },
        .q4_k, .iq3_s, .iq4_xs => .{ .data = 4, .head = 5, .unit = 256 },
        .iq4_nl => .{ .data = 4, .head = 1, .unit = 64 },
        .q6_k => .{ .data = 4, .head = 21, .unit = 256 },
        .q8_0 => .{ .data = 8, .head = 1, .unit = 64 },
        .f32 => .{ .data = 32, .head = 0, .unit = 256 },
        .f16, .bf16 => .{ .data = 16, .head = 0, .unit = 256 },
        else => null,
    };
}

fn at(comptime T: type, src: []const u8, i: usize) T {
    return std.mem.bytesToValue(T, src[i * @sizeOf(T) ..][0..@sizeOf(T)]);
}

fn pair(a: f16, b: f16) u32 {
    return @as(u32, @as(u16, @bitCast(a))) | @as(u32, @as(u16, @bitCast(b))) << 16;
}

fn putNibbles(q: *const [32]u8, out: []u32) void {
    for (out[0..4], 0..) |*w, p| {
        var v: u32 = 0;
        for (0..4) |b| v |= (@as(u32, q[p * 8 + b]) | @as(u32, q[p * 8 + 4 + b]) << 4) << @intCast(8 * b);
        w.* = v;
    }
}

/// Bit position of the lower two bits of element `j` of a sub-block in their word, `j / 16`.
fn crumbShift(j: usize) u5 {
    return @intCast(8 * (j % 4) + 2 * (j / 4 % 4));
}

/// Repacks one row slice of `cols` elements (whole native blocks, a multiple of 64 elements).
pub fn packRow(ty: Type, src: []const u8, cols: usize, data: []u32, head: []u32) error{UnsupportedQuant}!void {
    var q: [32]u8 = undefined;
    switch (ty) {
        .q2_k => for (0..cols / 256) |i| {
            const b = at(quant.Q2_KBlock, src, i);
            const h = head[i * 5 ..][0..5];
            h[0] = pair(b.d, b.dmin);
            for (h[1..], 0..) |*w, j| w.* = std.mem.readInt(u32, b.scales[j * 4 ..][0..4], .little);
            const out = data[i * 16 ..][0..16];
            @memset(out, 0);
            for (0..256) |e| out[e / 16] |= @as(u32, quant.crumb(&b.qs, e)) << crumbShift(e % 32);
        },
        .q3_k => for (0..cols / 256) |i| {
            const b = at(quant.Q3_KBlock, src, i);
            const h = head[i * 13 ..][0..13];
            h.* = @splat(0);
            h[0] = pair(b.d, 0);
            for (0..16) |s| h[1 + s / 4] |= @as(u32, @as(u8, @bitCast(quant.decodeQ3KScale(s, &b.scales)))) << @intCast(8 * (s % 4));
            const out = data[i * 16 ..][0..16];
            @memset(out, 0);
            for (0..256) |e| {
                const code: u32 = quant.codeQ3K(&b, e);
                out[e / 16] |= (code & 3) << crumbShift(e % 32);
                h[5 + e / 32] |= (code >> 2) << @intCast(8 * (e % 4) + e % 32 / 4);
            }
        },
        .q4_k => for (0..cols / 256) |i| {
            const b = at(quant.Q4_KBlock, src, i);
            const h = head[i * 5 ..][0..5];
            h.* = .{ pair(b.d, b.dmin), 0, 0, 0, 0 };
            for (0..8) |s| {
                const sm = quant.decodeQ4KScaleMin(s, &b.scales);
                h[1 + s / 2] |= (@as(u32, sm.sc) | @as(u32, sm.m) << 8) << @intCast(16 * (s % 2));
                for (&q, b.qs[(s / 2) * 32 ..][0..32]) |*o, v| o.* = if (s % 2 == 0) v & 15 else v >> 4;
                putNibbles(&q, data[(i * 8 + s) * 4 ..]);
            }
        },
        .iq3_s => for (0..cols / 256) |i| {
            const b = at(quant.IQ3_SBlock, src, i);
            const h = head[i * 5 ..][0..5];
            h.* = .{ pair(b.d, 0), 0, 0, 0, 0 };
            for (0..8) |s| {
                h[1 + s / 2] |= @as(u32, (b.scales[s / 2] >> @intCast(4 * (s % 2))) & 15) << @intCast(16 * (s % 2));
                for (0..8) |g| {
                    const hi: u32 = (b.qh[s] >> @intCast(g)) & 1;
                    const e = quant.iq3s_grid[b.qs[s * 8 + g] | (hi << 8)];
                    const signs = b.signs[(s * 8 + g) / 2] >> @intCast(4 * (g % 2));
                    for (0..4) |j| {
                        const mag: u8 = @truncate(e >> @intCast(8 * j));
                        q[g * 4 + j] = if ((signs >> @intCast(j)) & 1 != 0) (15 - mag) / 2 else (15 + mag) / 2;
                    }
                }
                putNibbles(&q, data[(i * 8 + s) * 4 ..]);
            }
        },
        .iq4_xs => for (0..cols / 256) |i| {
            const b = at(quant.IQ4_XSBlock, src, i);
            const h = head[i * 5 ..][0..5];
            h.* = .{ pair(b.d, 0), 0, 0, 0, 0 };
            for (0..8) |s| {
                const ls: u32 = ((b.scales_l[s / 2] >> @intCast(4 * (s % 2))) & 15) | (((b.scales_h >> @intCast(2 * s)) & 3) << 4);
                h[1 + s / 2] |= ls << @intCast(16 * (s % 2));
                for (0..16) |j| {
                    q[j] = b.qs[s * 16 + j] & 15;
                    q[j + 16] = b.qs[s * 16 + j] >> 4;
                }
                putNibbles(&q, data[(i * 8 + s) * 4 ..]);
            }
        },
        .iq4_nl => for (0..cols / 32) |s| {
            const b = at(quant.IQ4_NLBlock, src, s);
            if (s % 2 == 0) head[s / 2] = 0;
            head[s / 2] |= pair(b.d, 0) << @intCast(16 * (s % 2));
            for (0..16) |j| {
                q[j] = b.qs[j] & 15;
                q[j + 16] = b.qs[j] >> 4;
            }
            putNibbles(&q, data[s * 4 ..]);
        },
        .q6_k => for (0..cols / 256) |i| {
            const b = at(quant.Q6_KBlock, src, i);
            const h = head[i * 21 ..][0..21];
            h.* = @splat(0);
            h[0] = pair(b.d, 0);
            for (0..16) |s| h[1 + s / 4] |= @as(u32, @as(u8, @bitCast(b.scales[s]))) << @intCast(8 * (s % 4));
            for (0..8) |s| {
                for (0..32) |j| {
                    const e = s * 32 + j; // element
                    const grp = (e % 128) / 32;
                    const pos = (e / 128) * 32 + e % 32;
                    const lo = b.ql[(e / 128) * 64 + e % 64];
                    const hi: u32 = (b.qh[pos] >> @intCast(2 * grp)) & 3;
                    q[j] = if (grp >= 2) lo >> 4 else lo & 15;
                    // vec4 v = j/4 of word v/4, two bits at 2*(v%4) of byte j%4
                    h[5 + s * 2 + j / 16] |= hi << @intCast(8 * (j % 4) + 2 * ((j / 4) % 4));
                }
                putNibbles(&q, data[(i * 8 + s) * 4 ..]);
            }
        },
        .q8_0 => for (0..cols / 32) |s| {
            const b = at(quant.Q8_0Block, src, s);
            if (s % 2 == 0) head[s / 2] = 0;
            head[s / 2] |= pair(b.d, 0) << @intCast(16 * (s % 2));
            const out = data[s * 8 ..][0..8];
            @memcpy(std.mem.sliceAsBytes(out), std.mem.asBytes(&b.qs));
            for (out) |*w| w.* ^= 0x80808080;
        },
        .f32 => @memcpy(std.mem.sliceAsBytes(data[0..cols]), src[0 .. cols * 4]),
        .f16, .bf16 => @memcpy(std.mem.sliceAsBytes(data[0 .. cols / 2]), src[0 .. cols * 2]),
        else => return error.UnsupportedQuant,
    }
}

/// Native bytes of `cols` elements.
pub fn nativeBytes(ty: Type, cols: usize) usize {
    const l = ty.blockLayout().?;
    return @intCast(cols / l.elems_per_block * l.bytes_per_block);
}

/// Scalar decoder of the packed layout: the executable specification of what the shaders compute.
pub fn unpackRow(ty: Type, cols: usize, data: []const u32, head: []const u32, out: []f32) error{UnsupportedQuant}!void {
    const f = struct {
        fn half(w: u32, i: usize) f32 {
            return @as(f16, @bitCast(@as(u16, @truncate(w >> @intCast(16 * i)))));
        }
        fn byte(w: u32, i: usize) u32 {
            return (w >> @intCast(8 * i)) & 255;
        }
    };
    for (0..cols) |e| {
        const s = e / 32;
        const j = e % 32;
        const small = ty == .q2_k or ty == .q3_k;
        const two: u32 = if (small) (data[e / 16] >> crumbShift(j)) & 3 else 0;
        const nib = if (small or ty == .q8_0 or ty == .f32 or ty == .f16 or ty == .bf16) 0 else f.byte((data[s * 4 + j / 8] >> @intCast(4 * ((j / 4) % 2))) & 0x0f0f0f0f, j % 4);
        const n: f32 = @floatFromInt(nib);
        const h = if (ty == .q4_k or ty == .iq3_s or ty == .iq4_xs) head[s / 8 * 5 ..] else head;
        const hs = if (ty == .q4_k or ty == .iq3_s or ty == .iq4_xs) h[1 + (s % 8) / 2] >> @intCast(16 * (s % 2)) else 0;
        out[e] = switch (ty) {
            .q2_k => blk: {
                const g = head[s / 8 * 5 ..];
                const sm = f.byte(g[1 + s % 8 / 2], 2 * (s % 2) + j / 16);
                break :blk f.half(g[0], 0) * @as(f32, @floatFromInt(sm & 15)) * @as(f32, @floatFromInt(two)) - f.half(g[0], 1) * @as(f32, @floatFromInt(sm >> 4));
            },
            .q3_k => blk: {
                const g = head[s / 8 * 13 ..];
                const sc: i8 = @bitCast(@as(u8, @truncate(f.byte(g[1 + s % 8 / 2], 2 * (s % 2) + j / 16))));
                const code = two | ((g[5 + s % 8] >> @intCast(8 * (j % 4) + j / 4)) & 1) << 2;
                break :blk f.half(g[0], 0) * @as(f32, @floatFromInt(sc)) * (@as(f32, @floatFromInt(code)) - 4);
            },
            .q4_k => f.half(h[0], 0) * @as(f32, @floatFromInt(hs & 63)) * n - f.half(h[0], 1) * @as(f32, @floatFromInt((hs >> 8) & 63)),
            .iq3_s => f.half(h[0], 0) * @as(f32, @floatFromInt(1 + 2 * (hs & 15))) * (2 * n - 15),
            .iq4_xs => f.half(h[0], 0) * (@as(f32, @floatFromInt(hs & 63)) - 32) * @as(f32, @floatFromInt(quant.iq4nl_values[nib])),
            .iq4_nl => f.half(head[s / 2], s % 2) * @as(f32, @floatFromInt(quant.iq4nl_values[nib])),
            .q6_k => blk: {
                const g = head[s / 8 * 21 ..];
                const sc: i8 = @bitCast(@as(u8, @truncate(f.byte(g[1 + (s % 8) / 2], 2 * (s % 2) + j / 16))));
                const hi = f.byte((g[5 + (s % 8) * 2 + j / 16] >> @intCast(2 * ((j / 4) % 4))) & 0x03030303, j % 4);
                break :blk f.half(g[0], 0) * @as(f32, @floatFromInt(sc)) * (@as(f32, @floatFromInt(nib | hi << 4)) - 32);
            },
            .q8_0 => f.half(head[s / 2], s % 2) * (@as(f32, @floatFromInt(f.byte(data[s * 8 + j / 4], j % 4))) - 128),
            .f32 => @bitCast(data[e]),
            .f16 => f.half(data[e / 2], e % 2),
            .bf16 => @bitCast(if (e % 2 == 0) data[e / 2] << 16 else data[e / 2] & 0xffff0000),
            else => return error.UnsupportedQuant,
        };
    }
}

/// Fills native blocks with random payload bits and finite scales. Shared by the CPU and live GPU checks.
pub fn randomBlocks(ty: Type, r: std.Random, bytes: []u8) void {
    r.bytes(bytes);
    const Fix = struct {
        fn set(b: []u8, off: usize, v: f16) void {
            std.mem.writeInt(u16, b[off..][0..2], @bitCast(v), .little);
        }
    };
    const n: usize = @intCast(ty.blockLayout().?.bytes_per_block);
    for (0..bytes.len / n) |i| {
        const b = bytes[i * n ..][0..n];
        const v: f16 = @floatCast(0.001 + 0.01 * r.float(f32));
        switch (ty) {
            .f32 => std.mem.writeInt(u32, b[0..4], @bitCast(r.float(f32) - 0.5), .little),
            .bf16 => std.mem.writeInt(u16, b[0..2], @truncate(@as(u32, @bitCast(r.float(f32) - 0.5)) >> 16), .little),
            .f16 => Fix.set(b, 0, @floatCast(r.float(f32) - 0.5)),
            .q2_k => {
                Fix.set(b, 80, v);
                Fix.set(b, 82, v * 3);
            },
            .q3_k => Fix.set(b, 108, v),
            .q6_k => Fix.set(b, 208, v),
            .q4_k => {
                Fix.set(b, 0, v);
                Fix.set(b, 2, v * 3);
            },
            else => Fix.set(b, 0, v),
        }
    }
}

pub const all_types = [_]Type{ .q2_k, .q3_k, .q4_k, .iq3_s, .iq4_xs, .iq4_nl, .q6_k, .q8_0, .f32, .f16, .bf16 };

test "packing is lossless for every kernel type" {
    var prng = std.Random.DefaultPrng.init(11);
    const cols = 512;
    var raw: [cols * 4]u8 = undefined;
    var data: [cols]u32 = undefined;
    var head: [64]u32 = undefined;
    var a: [cols]f32 = undefined;
    var b: [cols]f32 = undefined;
    for (all_types) |ty| {
        const src = raw[0..nativeBytes(ty, cols)];
        randomBlocks(ty, prng.random(), src);
        const l = layout(ty).?;
        try packRow(ty, src, cols, data[0..l.dataWords(1, cols)], head[0..l.headWords(1, cols)]);
        try quant.dequantRow(ty, src, &a);
        try unpackRow(ty, cols, &data, &head, &b);
        for (a, b) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-6 * @max(1, @abs(x)));
    }
}
