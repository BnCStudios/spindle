//! Matrix products for large token batches with cooperative matrices, over the `quant_pack` layouts.
//!
//! One workgroup, which is one subgroup, multiplies 64 matrix rows by up to 64 or 128 tokens. For 32 columns at a time,
//! each of its 64 lanes decodes one row and fetches one or two tokens, both as 16-bit floats in shared memory. The
//! subgroup then multiplies 16x16 tiles, adding up in FP32. (Loading tiles directly from a buffer is slower, because it
//! only starts after the previous product.)
//!
//! Modes and push constants are those of `packed_matmul`, but there are no `single` groups, and `low` below completes `stream_down`.
const std = @import("std");
const sl = @import("../vk/sl.zig");
const mm = @import("packed_matmul.zig");

pub const ROWS = 64;
/// Tokens per workgroup of an expert, few of which have more, and of a product that all tokens take part in. Decoding the
/// rows takes most of the time, so there it pays to use them for as many tokens as fit into registers.
pub const TOKENS = 64;
const DENSE_TOKENS = 128;

pub const Options = struct {
    ty: @FieldType(mm.Options, "ty"),
    mode: mm.Mode = .plain,
    cols: u32 = 2048,
    group: mm.Group = .dense,
    /// See `packed_matmul.Options.partial`.
    partial: bool = false,
};

pub fn defs(d: *mm.Defs, o: Options) void {
    d.add("SUBS", o.cols / 32);
    const tokens: u32 = if (o.group == .lists) TOKENS else DENSE_TOKENS;
    d.add("TOKENS", tokens);
    // Tokens per lane, and tiles of tokens.
    d.add("EACH", tokens / 64);
    d.add("TILES", tokens / 16);
    d.add("MODE", @backingInt(o.mode));
    d.add("LISTS", @intFromBool(o.group == .lists));
    d.add("PARTIAL", @intFromBool(o.partial));
    d.add("DIRECT", @intFromBool(o.mode == .plain or o.mode == .expert_out));
    // Output values per workgroup and token, each made of `ROWS / SPAN` rows.
    d.add("SPAN", span(o.mode));
    const ty = mm.typeCode(o.ty);
    d.add("TY", ty);
    // Vectors of `q` and words of `h` per sub-block.
    d.add("NQ", switch (ty) {
        0...5, 10, 11 => 1,
        6 => 2,
        7 => 8,
        else => 4,
    });
    d.add("NH", switch (ty) {
        0...3, 10 => 2,
        11 => 3,
        4, 6 => 1,
        5 => 4,
        else => 0,
    });
    // Two-bit payloads: sub-blocks per vector of `q`, as a power of two.
    d.add("SHARE", @intFromBool(ty > 9));
    d.add("LUT", @intFromBool(o.ty == .iq4_xs or o.ty == .iq4_nl));
}

fn span(mode: mm.Mode) u32 {
    return switch (mode) {
        .plain, .expert_out => ROWS,
        .expert_in => ROWS / 2,
        .mix_streams => ROWS / 4,
        .stream_down => unreachable,
    };
}

/// Workgroups of a product without lists. Those that multiply other tokens with the same rows start next to each other.
pub fn groups(mode: mm.Mode, rows: u32, n_tok: u32, z: u32) [3]u32 {
    return .{ std.math.divCeil(u32, n_tok, DENSE_TOKENS) catch unreachable, rowGroups(mode, rows), z };
}

/// Workgroups for the rows of a matrix.
pub fn rowGroups(mode: mm.Mode, rows: u32) u32 {
    return std.math.divCeil(u32, rows, span(mode)) catch unreachable;
}

/// Result of the `stream_down` mode from the four products, 260 values each. One workgroup per token.
pub const low =
    \\local 64;
    \\buffer(0) readonly vec4 part[];
    \\buffer(1) vec4 x[];
    \\vec4 mean(uint at) { return 0.25 * (part[at] + part[at + 65] + part[at + 130] + part[at + 195]); }
    \\void main() {
    \\  const vec4 v = mean(wid.x * 260 + lidx);
    \\  x[wid.x * 65 + lidx] = v / (vec4(1.0) + exp(-v));
    \\  if (lidx == 0) { x[wid.x * 65 + 64] = mean(wid.x * 260 + 64); }
    \\}
;

pub const source =
    \\local 64;
    \\push { uint n_tok, rows, row0, x_stride, x_off, y_stride, y_off, z_rows, z_x, z_y, aux; };
    \\buffer(0) readonly uvec4 q[];
    \\buffer(1) readonly uint h[];
    \\buffer(2) readonly vec4 x[];
    \\buffer(3) float y[];
    \\#if MODE == 3
    \\buffer(4) readonly float xn[];
    \\#endif
    \\#if LISTS
    \\buffer(4) readonly uint grp[];
    \\buffer(5) readonly uint list[];
    \\#endif
    // 32 columns of the rows and of the tokens. (All lanes belong to one subgroup, and wider barriers wait for loads too.)
    \\shared hvec4 w[512];
    \\shared hvec4 xs[EACH * 512];
    \\shared float c[1024];
    \\#if LUT
    \\shared float lut[16];
    \\#endif
    // Word `k` of what sub-block `sb` needs of `h`.
    \\uint place(uint sb, uint k) {
    \\#if TY < 4
    \\  return (sb >> 3) * 5 + (k == 0 ? 0 : 1 + ((sb & 7) >> 1));
    \\#endif
    \\#if TY == 10
    \\  return (sb >> 3) * 5 + (k == 0 ? 0 : 1 + ((sb & 7) >> 1));
    \\#endif
    \\#if TY == 11
    \\  return (sb >> 3) * 13 + (k == 0 ? 0 : (k == 1 ? 1 + ((sb & 7) >> 1) : 5 + (sb & 7)));
    \\#endif
    \\#if TY == 5
    \\  return (sb >> 3) * 21 + (k == 0 ? 0 : (k == 1 ? 1 + ((sb & 7) >> 1) : 3 + k + (sb & 7) * 2));
    \\#endif
    \\  return sb >> 1;
    \\}
    \\vec4 bytes(uint v) { return vec4(float(v & 255), float((v >> 8) & 255), float((v >> 16) & 255), float(v >> 24)); }
    \\void main() {
    \\#if LUT
    \\  if (sg_lid < 16) {
    \\    const uint lw = sg_lid < 8 ? (sg_lid < 4 ? 0x3e2c1700 : 0x75695c4e) : (sg_lid < 12 ? 0xa5988c80 : 0xf0d8c4b4);
    \\    lut[sg_lid] = float((lw >> (8 * (sg_lid & 3))) & 255) - 127.0;
    \\  }
    \\  subgroupBarrier();
    \\#endif
    \\  const uint r = sg_lid;
    \\#if LISTS
    \\  const uint wr = wid.x;
    \\  const uint g = grp[8 + wid.y];
    \\  const uint count = g >> 24;
    \\  const uint t0 = (g & 255) * aux + ((g >> 8) & 0xffff) * TOKENS;
    \\#if PARTIAL
    \\  if ((g & 255) - row0 >= z_rows) { return; }
    \\  const uint first = ((g & 255) - row0) * (rows * (64 / SPAN));
    \\#else
    \\  const uint first = (g & 255) * (rows * (64 / SPAN));
    \\#endif
    \\#rep u EACH
    \\#if MODE == 1
    \\  const uint from$u = list[t0 + min(r + $u * 64, count - 1)] >> 3;
    \\#else
    \\  const uint from$u = list[t0 + min(r + $u * 64, count - 1)];
    \\#endif
    \\#end
    \\#else
    \\  const uint wr = wid.y;
    \\  const uint t0 = wid.x * TOKENS;
    \\  const uint count = min(TOKENS, n_tok - t0);
    \\  const uint first = row0 + wid.z * z_rows;
    \\#rep u EACH
    \\  const uint from$u = t0 + min(r + $u * 64, count - 1);
    \\#end
    \\#endif
    \\  const uint row = first + (r / SPAN) * rows + min(wr * SPAN + r % SPAN, rows - 1);
    \\#rep u EACH
    \\  const uint xb$u = from$u * x_stride + x_off + wid.z * z_x;
    \\#end
    \\  const uint tiles = (count + 15) / 16;
    \\#rep i 4
    \\#rep j TILES
    \\  mat_c c$i_$j = matZero();
    \\#end
    \\#end
    // The next columns are loaded during the products of the present ones.
    \\#rep i NQ
    \\  uvec4 nq$i = q[(row * SUBS * NQ + $i) >> SHARE];
    \\#end
    \\#rep i NH
    \\  uint nh$i = h[place(row * SUBS, $i)];
    \\#end
    \\#rep u EACH
    \\#rep i 8
    \\  vec4 nx$u_$i = x[xb$u / 4 + $i];
    \\#end
    \\#end
    \\  const uint o = r * 8;
    \\  for (uint s = 0; s < SUBS; s++) {
    \\    const uint sb = row * SUBS + s;
    \\    const uint after = min(s + 1, SUBS - 1);
    \\#rep i NQ
    \\    const uvec4 q$i = nq$i;
    \\    nq$i = q[((row * SUBS + after) * NQ + $i) >> SHARE];
    \\#end
    \\#rep i NH
    \\    const uint h$i = nh$i;
    \\    nh$i = h[place(row * SUBS + after, $i)];
    \\#end
    \\#rep u EACH
    \\#rep i 8
    \\    const vec4 x$u_$i = nx$u_$i;
    \\    nx$u_$i = x[xb$u / 4 + after * 8 + $i];
    \\#end
    \\#end
    \\#if TY < 6
    \\    const uvec4 v = q0;
    \\#rep p 4
    \\    const uint lo$p = v[$p] & 0x0f0f0f0f;
    \\    const uint hi$p = (v[$p] >> 4) & 0x0f0f0f0f;
    \\#if LUT
    \\    vec4 e$p_0 = vec4(lut[lo$p & 15], lut[(lo$p >> 8) & 15], lut[(lo$p >> 16) & 15], lut[lo$p >> 24]);
    \\    vec4 e$p_1 = vec4(lut[hi$p & 15], lut[(hi$p >> 8) & 15], lut[(hi$p >> 16) & 15], lut[hi$p >> 24]);
    \\#endif
    \\#if TY < 3
    \\    vec4 e$p_0 = bytes(lo$p);
    \\    vec4 e$p_1 = bytes(hi$p);
    \\#endif
    \\#end
    \\#endif
    \\#if TY < 4
    \\    const vec2 hd = unpackHalf2x16(h0);
    \\    const uint hs = h1 >> (16 * (sb & 1));
    \\#endif
    \\#if TY == 1
    \\    const float A = hd.x * float(hs & 63);
    \\    const float B = hd.y * float((hs >> 8) & 63);
    \\#endif
    \\#if TY == 2
    \\    const float A = hd.x * float(2 + 4 * (hs & 15));
    \\    const float B = 7.5 * A;
    \\#endif
    \\#if TY == 3
    \\    const float A = hd.x * (float(hs & 63) - 32.0);
    \\    const float B = 0.0;
    \\#endif
    \\#if TY == 4
    \\    const float A = unpackHalf2x16(h0 >> (16 * (sb & 1))).x;
    \\    const float B = 0.0;
    \\#endif
    \\#if TY == 5
    \\    const float hd = unpackHalf2x16(h0).x;
    \\    const int hs = int(h1 >> (16 * (sb & 1)));
    \\    const float S0 = hd * float(bitfieldExtract(hs, 0, 8));
    \\    const float S1 = hd * float(bitfieldExtract(hs, 8, 8));
    \\#rep p 4
    \\    const uint hw$p = $p < 2 ? h2 : h3;
    \\    const float A$p = $p < 2 ? S0 : S1;
    \\    const vec4 f$p_0 = (bytes(lo$p | (((hw$p >> (4 * ($p & 1))) & 0x03030303) << 4)) - vec4(32.0)) * A$p;
    \\    const vec4 f$p_1 = (bytes(hi$p | (((hw$p >> (4 * ($p & 1) + 2)) & 0x03030303) << 4)) - vec4(32.0)) * A$p;
    \\#end
    \\#endif
    \\#if TY < 5
    \\#rep p 4
    \\#rep n 2
    \\    const vec4 f$p_$n = e$p_$n * A - vec4(B);
    \\#end
    \\#end
    \\#endif
    \\#if TY > 9
    \\    const uint t0 = (sb & 1) == 0 ? q0.x : q0.z;
    \\    const uint t1 = (sb & 1) == 0 ? q0.y : q0.w;
    \\    const vec2 hd = unpackHalf2x16(h0);
    \\#rep p 4
    \\    const uint tw$p = $p < 2 ? t0 : t1;
    \\#if TY == 10
    \\    const uint hs$p = h1 >> (16 * (sb & 1) + ($p < 2 ? 0 : 8));
    \\#rep n 2
    \\    const vec4 f$p_$n = bytes((tw$p >> (4 * ($p & 1) + 2 * $n)) & 0x03030303) * (hd.x * float(hs$p & 15)) - vec4(hd.y * float((hs$p >> 4) & 15));
    \\#end
    \\#else
    \\    const float A$p = hd.x * float(bitfieldExtract(int(h1 >> (16 * (sb & 1) + ($p < 2 ? 0 : 8))), 0, 8));
    \\#rep n 2
    \\    const vec4 f$p_$n = (bytes(((tw$p >> (4 * ($p & 1) + 2 * $n)) & 0x03030303) | (((h2 >> (2 * $p + $n)) & 0x01010101) << 2)) - vec4(4.0)) * A$p;
    \\#end
    \\#endif
    \\#end
    \\#endif
    \\#if TY == 6
    \\    const float A = unpackHalf2x16(h0 >> (16 * (sb & 1))).x;
    \\#rep p 2
    \\    const vec4 f$p_0 = (bytes(q0[2 * $p]) - vec4(128.0)) * A;
    \\    const vec4 f$p_1 = (bytes(q0[2 * $p + 1]) - vec4(128.0)) * A;
    \\#end
    \\    const vec4 f2_0 = (bytes(q1.x) - vec4(128.0)) * A;
    \\    const vec4 f2_1 = (bytes(q1.y) - vec4(128.0)) * A;
    \\    const vec4 f3_0 = (bytes(q1.z) - vec4(128.0)) * A;
    \\    const vec4 f3_1 = (bytes(q1.w) - vec4(128.0)) * A;
    \\#endif
    \\#if TY == 7
    \\    const vec4 f0_0 = uintBitsToFloat(q0);
    \\    const vec4 f0_1 = uintBitsToFloat(q1);
    \\    const vec4 f1_0 = uintBitsToFloat(q2);
    \\    const vec4 f1_1 = uintBitsToFloat(q3);
    \\    const vec4 f2_0 = uintBitsToFloat(q4);
    \\    const vec4 f2_1 = uintBitsToFloat(q5);
    \\    const vec4 f3_0 = uintBitsToFloat(q6);
    \\    const vec4 f3_1 = uintBitsToFloat(q7);
    \\#endif
    \\#if TY == 8
    \\#rep p 4
    \\    const uvec4 v$p = q$p;
    \\    const vec4 f$p_0 = vec4(unpackHalf2x16(v$p.x).x, unpackHalf2x16(v$p.x).y, unpackHalf2x16(v$p.y).x, unpackHalf2x16(v$p.y).y);
    \\    const vec4 f$p_1 = vec4(unpackHalf2x16(v$p.z).x, unpackHalf2x16(v$p.z).y, unpackHalf2x16(v$p.w).x, unpackHalf2x16(v$p.w).y);
    \\#end
    \\#endif
    \\#if TY == 9
    \\#rep p 4
    \\    const uvec4 v$p = q$p;
    \\    const vec4 f$p_0 = uintBitsToFloat(uvec4(v$p.x << 16, v$p.x & 0xffff0000, v$p.y << 16, v$p.y & 0xffff0000));
    \\    const vec4 f$p_1 = uintBitsToFloat(uvec4(v$p.z << 16, v$p.z & 0xffff0000, v$p.w << 16, v$p.w & 0xffff0000));
    \\#end
    \\#endif
    \\#rep p 4
    \\#rep n 2
    \\    w[o + $p * 2 + $n] = hvec4(f$p_$n);
    \\#end
    \\#end
    \\#rep u EACH
    \\#rep i 8
    \\    xs[o + $u * 512 + $i] = hvec4(clamp(x$u_$i, vec4(-65504.0), vec4(65504.0)));
    \\#end
    \\#end
    \\    subgroupBarrier();
    \\#rep k 2
    \\#rep i 4
    \\    const mat_a a$i_$k = loadA(w[$i * 128 + $k * 4], 8);
    \\#end
    \\#rep j TILES
    \\    if ($j < tiles) {
    \\      const mat_b b$j_$k = loadB(xs[$j * 128 + $k * 4], 8);
    \\#rep i 4
    \\      c$i_$j = matMulAdd(a$i_$k, b$j_$k, c$i_$j);
    \\#end
    \\    }
    \\#end
    \\#end
    \\    subgroupBarrier();
    \\  }
    \\  const uint i = r % SPAN;
    \\  const uint d = wr * SPAN + i;
    // Little shared memory lets several workgroups share a core, so results leave one tile of tokens at a time.
    \\#rep j TILES
    \\  if ($j < tiles) {
    \\    subgroupBarrier();
    \\#rep i 4
    \\    storeC(c[$i * 16], 64, c$i_$j);
    \\#end
    \\    subgroupBarrier();
    \\    if (d < rows) {
    \\      for (uint t = r / SPAN; t < min(16, count - $j * 16); t += 64 / SPAN) {
    \\#if LISTS
    \\        const uint o = list[t0 + $j * 16 + t];
    \\#else
    \\        const uint o = t0 + $j * 16 + t;
    \\#endif
    \\        const uint to = o * y_stride + y_off + wid.z * z_y + d;
    \\#if DIRECT
    \\        y[to] = c[t * 64 + r];
    \\#endif
    \\#if MODE == 1
    \\        const float g = c[t * 64 + i];
    \\        y[to] = g / (1.0 + exp(-g)) * c[t * 64 + 32 + i];
    \\#endif
    \\#if MODE == 3
    \\        float s = 0.0;
    \\#rep m 4
    \\        s += xn[(o * 4 + $m) * rows + d] / (1.0 + exp(-c[t * 64 + $m * 16 + i]));
    \\#end
    \\        y[to] = unpackHalf2x16(packHalf2x16(vec2(clamp(0.25 * s, -65504.0, 65504.0), 0.0))).x;
    \\#endif
    \\      }
    \\    }
    \\  }
    \\#end
    \\}
;

test "every tiled product compiles" {
    const gpa = std.testing.allocator;
    for (@import("../format/quant_pack.zig").all_types) |ty| for ([_]Options{ .{ .ty = ty }, .{ .ty = ty, .cols = 256 }, .{ .ty = ty, .mode = .expert_in }, .{ .ty = ty, .mode = .expert_in, .group = .lists }, .{ .ty = ty, .mode = .expert_out, .cols = 256, .group = .lists }, .{ .ty = ty, .mode = .expert_in, .group = .lists, .partial = true }, .{ .ty = ty, .mode = .mix_streams, .cols = 256 } }) |o| {
        var d = mm.Defs{};
        defs(&d, o);
        var s = try sl.compile(gpa, "tile_matmul", source, d.items());
        defer s.deinit(gpa);
        try std.testing.expectEqual(@as(u32, if (o.group == .lists) 6 else if (o.mode == .mix_streams) 5 else 4), s.bindings);
        try std.testing.expectEqual(@sizeOf(mm.Push), s.push_bytes);
    };
}
