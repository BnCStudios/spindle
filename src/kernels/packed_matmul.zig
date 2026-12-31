//! Matrix products over the `quant_pack` layouts: `y[t][r] = dot(W[r], x[t])` for a batch of tokens.
//!
//! One workgroup is one subgroup. Each lane owns 32-element sub-blocks of the input and keeps them in registers for up to
//! `K` tokens, so a weight is fetched and decoded once per `K` tokens. Rows are summed across lanes with one subgroup
//! reduction. `wide` rows have 2048 columns, `narrow` rows 256 (several rows then share a subgroup).
//!
//! Modes fuse the product with the operation around it:
//!   - `plain`: writes the products
//!   - `expert_in`: `silu(gate(x)) * up(x)` of the experts selected per token
//!   - `expert_out`: projection back to the embedding, one row per (token, expert) slot
//!   - `stream_down`: the mean of four products, one per residual stream, through `silu` except for the last four rows
//!   - `mix_streams`: gates four residual streams with `sigmoid(up(low))` and averages them
const std = @import("std");
const sl = @import("../vk/sl.zig");
const Type = @import("../format/gguf.zig").GgmlType;

pub const Mode = enum(u8) { plain = 0, expert_in = 1, expert_out = 2, mix_streams = 3, stream_down = 4 };

pub const Options = struct {
    ty: Type,
    mode: Mode = .plain,
    /// 2048 or 256.
    cols: u32 = 2048,
    /// Tokens per workgroup.
    k: u32 = 1,
    /// Rows per workgroup, a multiple of 8.
    rows_per_wg: u32 = 32,
    group: Group = .lists,
    /// `w` holds only some experts: `Push.row0` is the first one and `Push.z_rows` their number. Work for others is
    /// skipped, so that another dispatch can do it with the matrix that holds them.
    partial: bool = false,
};

/// How the expert modes find their (expert, token) pairs.
pub const Group = enum(u8) {
    /// Work items from `moe.plan`: up to `K` slots of one expert.
    lists = 0,
    /// Few tokens: slot `s` is expert `list[s]`, one slot per workgroup.
    single = 1,
    /// A single expert applied to every token (slot = token).
    dense = 2,
};

/// Push constants of every mode.
pub const Push = extern struct {
    n_tok: u32,
    rows: u32,
    /// First row, in rows.
    row0: u32 = 0,
    x_stride: u32 = 2048,
    x_off: u32 = 0,
    y_stride: u32 = 2048,
    y_off: u32 = 0,
    /// Added per workgroup z: rows, x floats, y floats.
    z_rows: u32 = 0,
    z_x: u32 = 0,
    z_y: u32 = 0,
    /// Expert modes: capacity of one expert's slot list.
    aux: u32 = 0,
};

pub fn bindings(mode: Mode) u32 {
    return switch (mode) {
        .plain, .stream_down => 4,
        .mix_streams => 5,
        .expert_in, .expert_out => 6,
    };
}

pub const Defs = struct {
    list: [24]sl.Def = undefined,
    n: usize = 0,
    text: [24][12]u8 = undefined,

    pub fn add(d: *Defs, name: []const u8, v: u32) void {
        d.list[d.n] = .{ name, std.fmt.bufPrint(&d.text[d.n], "{d}", .{v}) catch unreachable };
        d.n += 1;
    }
    pub fn items(d: *const Defs) []const sl.Def {
        return d.list[0..d.n];
    }
};

/// Defines shared by the fixed-shape batch kernels. `topk` is only smaller in tests.
pub const Shape = struct { subgroup: u32, k: u32 = 1, topk: u32 = 512, key_heads: u32 = 8, parts: u32 = 1 };

pub fn shapeDefs(d: *Defs, s: Shape) void {
    d.add("SG", s.subgroup);
    d.add("NV", 512 / s.subgroup);
    d.add("NE", 256 / s.subgroup);
    d.add("NVA", 64 / s.subgroup);
    d.add("HK", s.key_heads);
    d.add("TOPK", s.topk);
    d.add("NPOS", s.topk * 4 + 3);
    d.add("K", s.k);
    d.add("NVP", 512 / s.subgroup / s.parts);
    d.add("PARTS", s.parts);
    d.add("PPOS", (s.topk * 4 + 3 + 8 * s.parts - 1) / (8 * s.parts) * 8);
}

/// Switches of the fixed-shape kernels: each is defined as 1 if listed in `on`, else 0.
pub fn flagDefs(d: *Defs, on: []const []const u8) void {
    for ([_][]const u8{ "INIT", "COMBINE", "JOIN", "PEER", "PLAIN", "NORM", "LISTS", "HALF", "TRACK", "KEYS", "PROFILE", "GAINS" }) |f| {
        d.add(f, for (on) |x| {
            if (std.mem.eql(u8, x, f)) break 1;
        } else 0);
    }
}

/// `TY` in the shaders.
pub fn typeCode(ty: Type) u32 {
    return switch (ty) {
        .q4_k => 1,
        .iq3_s => 2,
        .iq4_xs => 3,
        .iq4_nl => 4,
        .q6_k => 5,
        .q8_0 => 6,
        .f32 => 7,
        .f16 => 8,
        .bf16 => 9,
        .q2_k => 10,
        .q3_k => 11,
        else => unreachable,
    };
}

pub fn defs(d: *Defs, o: Options, subgroup: u32) void {
    // Real adapters have 32 or 64 lanes. Software drivers, on which the checks can run too, have fewer.
    std.debug.assert(std.math.isPowerOfTwo(subgroup) and subgroup >= 4 and subgroup <= 64);
    const subs = o.cols / 32;
    const rp = if (subgroup > subs) subgroup / subs else 1;
    d.add("SG", subgroup);
    d.add("LOCAL", if (o.mode == .stream_down) 4 * subgroup else subgroup);
    d.add("SUBS", subs);
    d.add("RP", rp);
    d.add("NB", subs * rp / subgroup);
    d.add("K", o.k);
    d.add("RPW", o.rows_per_wg);
    d.add("MODE", @backingInt(o.mode));
    d.add("M", switch (o.mode) {
        .plain, .expert_out, .stream_down => 1,
        .expert_in => 2,
        .mix_streams => 4,
    });
    d.add("GROUPED", @intFromBool(o.mode == .expert_in or o.mode == .expert_out));
    d.add("GRP", @backingInt(o.group));
    d.add("PARTIAL", @intFromBool(o.partial));
    d.add("SWAP", @intFromBool(swapped(o)));
    d.add("TY", typeCode(o.ty));
    d.add("LUT", @intFromBool(o.ty == .iq4_xs or o.ty == .iq4_nl));
    d.add("FLOATS", @intFromBool(o.ty == .f32 or o.ty == .f16 or o.ty == .bf16));
}

pub const source =
    \\local LOCAL;
    \\push { uint n_tok, rows, row0, x_stride, x_off, y_stride, y_off, z_rows, z_x, z_y, aux; };
    \\buffer(0) readonly uvec4 q[];
    \\buffer(1) readonly uint h[];
    \\buffer(2) readonly vec4 x[];
    \\buffer(3) float y[];
    \\#if MODE == 3
    \\buffer(4) readonly float xn[];
    \\#endif
    \\#if GROUPED
    \\buffer(4) readonly uint grp[];
    \\buffer(5) readonly uint list[];
    \\#endif
    \\#if LUT
    \\shared float lut[16];
    \\#endif
    \\#if MODE == 4
    // Each subgroup multiplies one stream: `[stream][row][token]`.
    \\shared float acc[4 * RPW * K];
    \\#endif
    \\vec4 bytes(uint w) { return vec4(float(w & 255), float((w >> 8) & 255), float((w >> 16) & 255), float(w >> 24)); }
    \\float silu1(float v) { return v / (1.0 + exp(-v)); }
    \\float sigm(float v) { return 1.0 / (1.0 + exp(-v)); }
    \\void main() {
    \\#if SWAP
    \\  const uint wt = wid.x;
    \\  const uint wr = wid.y;
    \\#else
    \\  const uint wr = wid.x;
    \\  const uint wt = wid.y;
    \\#endif
    \\#if LUT
    // Bytes of the shared 16-entry codebook, biased by 127.
    \\  for (uint li = lidx; li < 16; li += LOCAL) {
    \\    const uint lw = li < 8 ? (li < 4 ? 0x3e2c1700 : 0x75695c4e) : (li < 12 ? 0xa5988c80 : 0xf0d8c4b4);
    \\    lut[li] = float((lw >> (8 * (li & 3))) & 255) - 127.0;
    \\  }
    \\  barrier();
    \\#endif
    \\#if RP == 1
    \\  const uint sub0 = sg_lid * NB;
    \\  const uint rsub = 0;
    \\#else
    \\  const uint sub0 = sg_lid % SUBS;
    \\  const uint rsub = sg_lid / SUBS;
    \\#endif
    \\#if MODE == 4
    \\  uint base = row0 + sg_id * z_rows;
    \\#else
    \\  uint base = row0 + wid.z * z_rows;
    \\#endif
    \\#if GROUPED
    \\#if GRP == 1
    \\  const uint e = list[wid.y];
    \\  const uint nv = 1;
    \\  const uint slot0 = wid.y;
    \\#endif
    \\#if GRP == 0
    \\  const uint g = grp[8 + wid.y];
    \\  const uint e = g & 255;
    \\  const uint nv = g >> 24;
    \\  const uint li = e * aux + ((g >> 8) & 0xffff) * K;
    \\#rep k K
    \\  const uint slot$k = list[li + min($k, nv - 1)];
    \\#end
    \\#endif
    \\#if GRP == 2
    \\  const uint e = 0;
    \\  const uint nv = min(K, n_tok - wt * K);
    \\#rep k K
    \\  const uint slot$k = wt * K + min($k, nv - 1);
    \\#end
    \\#endif
    \\#if PARTIAL
    \\  if (e - row0 >= z_rows) { return; }
    \\  base = (e - row0) * (rows * M);
    \\#else
    \\  base = e * (rows * M);
    \\#endif
    \\#endif
    \\#if GROUPED == 0
    \\  const uint nv = min(K, n_tok - wt * K);
    \\#endif
    \\#rep k K
    \\#if MODE == 1
    \\#if GRP == 2
    \\  const uint xb$k = (slot$k * x_stride + x_off) / 4 + sub0 * 8;
    \\#else
    \\  const uint xb$k = ((slot$k >> 3) * x_stride + x_off) / 4 + sub0 * 8;
    \\#endif
    \\#endif
    \\#if MODE == 2
    \\  const uint xb$k = (slot$k * x_stride + x_off) / 4 + sub0 * 8;
    \\#endif
    \\#if MODE == 0
    \\  const uint xb$k = (min(wt * K + $k, n_tok - 1) * x_stride + x_off + wid.z * z_x) / 4 + sub0 * 8;
    \\#endif
    \\#if MODE == 4
    \\  const uint xb$k = (min(wt * K + $k, n_tok - 1) * x_stride + x_off + sg_id * z_x) / 4 + sub0 * 8;
    \\#endif
    \\#if MODE == 3
    \\  const uint xb$k = (min(wt * K + $k, n_tok - 1) * x_stride + x_off) / 4 + sub0 * 8;
    \\#endif
    // Missing tokens are not loaded.
    \\#rep b NB
    \\#rep p 4
    \\#rep n 2
    \\  vec4 x$k_$b_$p_$n = vec4(0.0);
    \\#end
    \\#end
    \\#end
    \\  if ($k < nv) {
    \\#rep b NB
    \\#rep p 4
    \\#rep n 2
    \\  x$k_$b_$p_$n = x[xb$k + $b * 8 + $p * 2 + $n];
    \\#end
    \\#end
    \\#end
    \\  }
    \\#rep b NB
    \\  exact const vec4 ta$k_$b = x$k_$b_0_0 + x$k_$b_0_1 + x$k_$b_1_0 + x$k_$b_1_1;
    \\  exact const vec4 tb$k_$b = x$k_$b_2_0 + x$k_$b_2_1 + x$k_$b_3_0 + x$k_$b_3_1;
    \\  exact const float sa$k_$b = ta$k_$b.x + ta$k_$b.y + ta$k_$b.z + ta$k_$b.w;
    \\  exact const float sb$k_$b = tb$k_$b.x + tb$k_$b.y + tb$k_$b.z + tb$k_$b.w;
    \\#end
    \\#end
    \\  for (uint i = 0; i < RPW; i += RP) {
    \\    const uint r = wr * RPW + i + rsub;
    \\#rep m M
    // The last workgroup may have more places than there are rows left. Their results are dropped.
    \\    const uint row$m = base + min(r, rows - 1) + $m * rows;
    \\#rep k K
    \\    float a$k_$m = 0.0;
    \\#end
    \\#rep b NB
    \\    const uint s$m_$b = row$m * SUBS + sub0 + $b;
    \\#rep k K
    \\    float c$k_$m_$b = 0.0;
    \\    float d$k_$m_$b = 0.0;
    \\#end
    \\#if TY < 5
    \\    const uvec4 w$m_$b = q[s$m_$b];
    \\#rep p 4
    \\    const uint lo$m_$b_$p = w$m_$b[$p] & 0x0f0f0f0f;
    \\    const uint hi$m_$b_$p = (w$m_$b[$p] >> 4) & 0x0f0f0f0f;
    \\#if LUT
    \\    const vec4 v$m_$b_$p_0 = vec4(lut[lo$m_$b_$p & 15], lut[(lo$m_$b_$p >> 8) & 15], lut[(lo$m_$b_$p >> 16) & 15], lut[lo$m_$b_$p >> 24]);
    \\    const vec4 v$m_$b_$p_1 = vec4(lut[hi$m_$b_$p & 15], lut[(hi$m_$b_$p >> 8) & 15], lut[(hi$m_$b_$p >> 16) & 15], lut[hi$m_$b_$p >> 24]);
    \\#else
    \\    const vec4 v$m_$b_$p_0 = bytes(lo$m_$b_$p);
    \\    const vec4 v$m_$b_$p_1 = bytes(hi$m_$b_$p);
    \\#endif
    \\#end
    \\#endif
    \\#if TY == 5
    \\    const uvec4 w$m_$b = q[s$m_$b];
    \\    const uint hb$m_$b = (s$m_$b >> 3) * 21;
    \\    const uint j$m_$b = s$m_$b & 7;
    \\    const uint ha$m_$b_0 = h[hb$m_$b + 5 + j$m_$b * 2];
    \\    const uint ha$m_$b_1 = h[hb$m_$b + 6 + j$m_$b * 2];
    \\#rep p 4
    \\    const uint hw$m_$b_$p = $p < 2 ? ha$m_$b_0 : ha$m_$b_1;
    \\    const vec4 v$m_$b_$p_0 = bytes((w$m_$b[$p] & 0x0f0f0f0f) | (((hw$m_$b_$p >> (4 * ($p & 1))) & 0x03030303) << 4));
    \\    const vec4 v$m_$b_$p_1 = bytes(((w$m_$b[$p] >> 4) & 0x0f0f0f0f) | (((hw$m_$b_$p >> (4 * ($p & 1) + 2)) & 0x03030303) << 4));
    \\#end
    \\#endif
    \\#if TY == 6
    \\#rep p 2
    \\    const uvec4 w$m_$b_$p = q[s$m_$b * 2 + $p];
    \\#end
    \\    const vec4 v$m_$b_0_0 = bytes(w$m_$b_0.x);
    \\    const vec4 v$m_$b_0_1 = bytes(w$m_$b_0.y);
    \\    const vec4 v$m_$b_1_0 = bytes(w$m_$b_0.z);
    \\    const vec4 v$m_$b_1_1 = bytes(w$m_$b_0.w);
    \\    const vec4 v$m_$b_2_0 = bytes(w$m_$b_1.x);
    \\    const vec4 v$m_$b_2_1 = bytes(w$m_$b_1.y);
    \\    const vec4 v$m_$b_3_0 = bytes(w$m_$b_1.z);
    \\    const vec4 v$m_$b_3_1 = bytes(w$m_$b_1.w);
    \\#endif
    \\#if TY == 7
    \\#rep p 4
    \\    const vec4 v$m_$b_$p_0 = uintBitsToFloat(q[s$m_$b * 8 + $p * 2]);
    \\    const vec4 v$m_$b_$p_1 = uintBitsToFloat(q[s$m_$b * 8 + $p * 2 + 1]);
    \\#end
    \\#endif
    \\#if TY == 8
    \\#rep p 4
    \\    const uvec4 w$m_$b_$p = q[s$m_$b * 4 + $p];
    \\    const vec4 v$m_$b_$p_0 = vec4(unpackHalf2x16(w$m_$b_$p.x).x, unpackHalf2x16(w$m_$b_$p.x).y, unpackHalf2x16(w$m_$b_$p.y).x, unpackHalf2x16(w$m_$b_$p.y).y);
    \\    const vec4 v$m_$b_$p_1 = vec4(unpackHalf2x16(w$m_$b_$p.z).x, unpackHalf2x16(w$m_$b_$p.z).y, unpackHalf2x16(w$m_$b_$p.w).x, unpackHalf2x16(w$m_$b_$p.w).y);
    \\#end
    \\#endif
    \\#if TY == 9
    \\#rep p 4
    \\    const uvec4 w$m_$b_$p = q[s$m_$b * 4 + $p];
    \\    const vec4 v$m_$b_$p_0 = uintBitsToFloat(uvec4(w$m_$b_$p.x << 16, w$m_$b_$p.x & 0xffff0000, w$m_$b_$p.y << 16, w$m_$b_$p.y & 0xffff0000));
    \\    const vec4 v$m_$b_$p_1 = uintBitsToFloat(uvec4(w$m_$b_$p.z << 16, w$m_$b_$p.z & 0xffff0000, w$m_$b_$p.w << 16, w$m_$b_$p.w & 0xffff0000));
    \\#end
    \\#endif
    \\#if TY > 9
    // Two bits per element: a sub-block is half a vector.
    \\    const uvec4 w$m_$b = q[s$m_$b >> 1];
    \\    const uint t$m_$b_0 = (s$m_$b & 1) == 0 ? w$m_$b.x : w$m_$b.z;
    \\    const uint t$m_$b_1 = (s$m_$b & 1) == 0 ? w$m_$b.y : w$m_$b.w;
    \\#if TY == 11
    \\    const uint hb$m_$b = (s$m_$b >> 3) * 13;
    \\    const uint hu$m_$b = h[hb$m_$b + 5 + (s$m_$b & 7)];
    \\#endif
    \\#rep p 4
    \\    const uint tw$m_$b_$p = $p < 2 ? t$m_$b_0 : t$m_$b_1;
    \\#rep n 2
    \\#if TY == 10
    \\    const vec4 v$m_$b_$p_$n = bytes((tw$m_$b_$p >> (4 * ($p & 1) + 2 * $n)) & 0x03030303);
    \\#else
    \\    const vec4 v$m_$b_$p_$n = bytes(((tw$m_$b_$p >> (4 * ($p & 1) + 2 * $n)) & 0x03030303) | (((hu$m_$b >> (2 * $p + $n)) & 0x01010101) << 2));
    \\#endif
    \\#end
    \\#end
    \\#endif
    \\#rep k K
    \\#rep p 2
    \\#rep n 2
    \\    c$k_$m_$b += dot(v$m_$b_$p_$n, x$k_$b_$p_$n);
    \\#end
    \\#end
    \\    d$k_$m_$b += dot(v$m_$b_2_0, x$k_$b_2_0);
    \\    d$k_$m_$b += dot(v$m_$b_2_1, x$k_$b_2_1);
    \\    d$k_$m_$b += dot(v$m_$b_3_0, x$k_$b_3_0);
    \\    d$k_$m_$b += dot(v$m_$b_3_1, x$k_$b_3_1);
    \\#end
    // Scales: value = A * code - B. The two halves of 2, 3 and 6-bit sub-blocks have scales A and B of their own.
    \\#if TY < 4
    \\    const uint hb$m_$b = (s$m_$b >> 3) * 5;
    \\    const vec2 hd$m_$b = unpackHalf2x16(h[hb$m_$b]);
    \\    const uint hs$m_$b = h[hb$m_$b + 1 + ((s$m_$b & 7) >> 1)] >> (16 * (s$m_$b & 1));
    \\#endif
    \\#if TY == 1
    \\    const float A$m_$b = hd$m_$b.x * float(hs$m_$b & 63);
    \\    const float B$m_$b = hd$m_$b.y * float((hs$m_$b >> 8) & 63);
    \\#endif
    \\#if TY == 2
    \\    const float A$m_$b = hd$m_$b.x * float(2 + 4 * (hs$m_$b & 15));
    \\    const float B$m_$b = 7.5 * A$m_$b;
    \\#endif
    \\#if TY == 3
    \\    const float A$m_$b = hd$m_$b.x * (float(hs$m_$b & 63) - 32.0);
    \\#endif
    \\#if TY == 4
    \\    const float A$m_$b = unpackHalf2x16(h[s$m_$b >> 1] >> (16 * (s$m_$b & 1))).x;
    \\#endif
    \\#if TY == 6
    \\    const float A$m_$b = unpackHalf2x16(h[s$m_$b >> 1] >> (16 * (s$m_$b & 1))).x;
    \\    const float B$m_$b = 128.0 * A$m_$b;
    \\#endif
    \\#if TY == 5
    \\    const float hd$m_$b = unpackHalf2x16(h[hb$m_$b]).x;
    \\    const int hs$m_$b = int(h[hb$m_$b + 1 + (j$m_$b >> 1)] >> (16 * (j$m_$b & 1)));
    \\    const float A$m_$b = hd$m_$b * float(bitfieldExtract(hs$m_$b, 0, 8));
    \\    const float B$m_$b = hd$m_$b * float(bitfieldExtract(hs$m_$b, 8, 8));
    \\#endif
    \\#if TY == 10
    \\    const uint hb$m_$b = (s$m_$b >> 3) * 5;
    \\    const vec2 hd$m_$b = unpackHalf2x16(h[hb$m_$b]);
    \\    const uint hs$m_$b = h[hb$m_$b + 1 + ((s$m_$b & 7) >> 1)] >> (16 * (s$m_$b & 1));
    \\    const float A$m_$b = hd$m_$b.x * float(hs$m_$b & 15);
    \\    const float B$m_$b = hd$m_$b.x * float((hs$m_$b >> 8) & 15);
    \\    const float C$m_$b = hd$m_$b.y * float((hs$m_$b >> 4) & 15);
    \\    const float D$m_$b = hd$m_$b.y * float((hs$m_$b >> 12) & 15);
    \\#endif
    \\#if TY == 11
    \\    const float hd$m_$b = unpackHalf2x16(h[hb$m_$b]).x;
    \\    const int hs$m_$b = int(h[hb$m_$b + 1 + ((s$m_$b & 7) >> 1)] >> (16 * (s$m_$b & 1)));
    \\    const float A$m_$b = hd$m_$b * float(bitfieldExtract(hs$m_$b, 0, 8));
    \\    const float B$m_$b = hd$m_$b * float(bitfieldExtract(hs$m_$b, 8, 8));
    \\#endif
    // The results must not depend on the token's place `k`, so no choice between products to fuse is left to the compiler.
    \\#rep k K
    \\#if TY < 3
    \\    a$k_$m = fma(-B$m_$b, sa$k_$b + sb$k_$b, fma(A$m_$b, c$k_$m_$b + d$k_$m_$b, a$k_$m));
    \\#endif
    \\#if TY == 6
    \\    a$k_$m = fma(-B$m_$b, sa$k_$b + sb$k_$b, fma(A$m_$b, c$k_$m_$b + d$k_$m_$b, a$k_$m));
    \\#endif
    \\#if LUT
    \\    a$k_$m += A$m_$b * (c$k_$m_$b + d$k_$m_$b);
    \\#endif
    \\#if TY == 5
    \\    a$k_$m = fma(B$m_$b, fma(-32.0, sb$k_$b, d$k_$m_$b), fma(A$m_$b, fma(-32.0, sa$k_$b, c$k_$m_$b), a$k_$m));
    \\#endif
    \\#if TY == 10
    \\    a$k_$m = fma(-D$m_$b, sb$k_$b, fma(B$m_$b, d$k_$m_$b, fma(-C$m_$b, sa$k_$b, fma(A$m_$b, c$k_$m_$b, a$k_$m))));
    \\#endif
    \\#if TY == 11
    \\    a$k_$m = fma(B$m_$b, fma(-4.0, sb$k_$b, d$k_$m_$b), fma(A$m_$b, fma(-4.0, sa$k_$b, c$k_$m_$b), a$k_$m));
    \\#endif
    \\#if FLOATS
    \\    a$k_$m += c$k_$m_$b + d$k_$m_$b;
    \\#endif
    \\#end
    \\#end
    \\#rep k K
    \\#if RP == 1
    \\    const float o$k_$m = subgroupAdd(a$k_$m);
    \\#else
    \\    const float o$k_$m = subgroupClusteredAdd8(a$k_$m);
    \\#endif
    \\#end
    \\#end
    \\    if (sub0 == 0 && r < rows) {
    \\#rep k K
    \\#if MODE == 4
    \\      acc[(sg_id * RPW + i + rsub) * K + $k] = o$k_0;
    \\#endif
    \\#if MODE == 0
    \\      if (wt * K + $k < n_tok) { y[(wt * K + $k) * y_stride + y_off + wid.z * z_y + r] = o$k_0; }
    \\#endif
    \\#if MODE == 1
    \\      if ($k < nv) { y[slot$k * y_stride + y_off + r] = silu1(o$k_0) * o$k_1; }
    \\#endif
    \\#if MODE == 2
    \\      if ($k < nv) { y[slot$k * y_stride + y_off + r] = o$k_0; }
    \\#endif
    \\#if MODE == 3
    \\      const uint tk$k = wt * K + $k;
    \\      if (tk$k < n_tok) {
    \\        float mx$k = 0.0;
    \\        #rep m 4
    \\        mx$k += xn[tk$k * (4 * rows) + $m * rows + r] * sigm(o$k_$m);
    \\        #end
    \\        y[tk$k * y_stride + y_off + r] = 0.25 * mx$k;
    \\      }
    \\#endif
    \\#end
    \\    }
    \\  }
    \\#if MODE == 4
    \\  barrier();
    \\  for (uint j = lidx; j < RPW * K; j += LOCAL) {
    \\    const uint r = wr * RPW + j / K;
    \\    const uint t = wt * K + j % K;
    \\    if (r < rows && t < n_tok) {
    \\      const float m = 0.25 * (acc[j] + acc[RPW * K + j] + acc[2 * RPW * K + j] + acc[3 * RPW * K + j]);
    \\      y[t * y_stride + y_off + r] = r < 256 ? silu1(m) : m;
    \\    }
    \\  }
    \\#endif
    \\}
;

/// Workgroups for `rows` and `n_tok` tokens of a product without expert lists.
pub fn groups(o: Options, rows: u32, n_tok: u32, z: u32) [3]u32 {
    const r = std.math.divCeil(u32, rows, o.rows_per_wg) catch unreachable;
    const t = std.math.divCeil(u32, n_tok, o.k) catch unreachable;
    return if (swapped(o)) .{ t, r, z } else .{ r, t, z };
}

/// Workgroups that multiply other tokens with the same rows start next to each other.
fn swapped(o: Options) bool {
    return switch (o.mode) {
        .expert_in, .expert_out => o.group == .dense,
        else => true,
    };
}

test "every packed product compiles for both subgroup widths" {
    const gpa = std.testing.allocator;
    for (@import("../format/quant_pack.zig").all_types) |ty| for ([_]u32{ 32, 64 }) |sg| {
        for ([_]Options{ .{ .ty = ty }, .{ .ty = ty, .cols = 256, .k = 4 }, .{ .ty = ty, .mode = .expert_in, .k = 4 }, .{ .ty = ty, .mode = .expert_in, .k = 4, .group = .dense }, .{ .ty = ty, .mode = .expert_out, .cols = 256, .group = .single }, .{ .ty = ty, .mode = .expert_in, .k = 4, .partial = true }, .{ .ty = ty, .mode = .expert_out, .cols = 256, .group = .single, .partial = true }, .{ .ty = ty, .mode = .mix_streams, .cols = 256 }, .{ .ty = ty, .mode = .stream_down, .k = 4 } }) |o| {
            var d = Defs{};
            defs(&d, o, sg);
            var s = try sl.compile(gpa, "packed_matmul", source, d.items());
            defer s.deinit(gpa);
            try std.testing.expectEqual(bindings(o.mode), s.bindings);
            try std.testing.expectEqual(@sizeOf(Push), s.push_bytes);
        }
    };
}
