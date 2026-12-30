//! Attention over FP16 caches of 128-wide keys and values that are indexed by `position % slots`. If only the last `window`
//! positions are visible, a cache of `window + batch - 1` slots is enough, so it need not grow with the text.
//!
//! `attend` splits the positions of a token over `parts` workgroups, `join` adds these up and applies the gate. Up to 16
//! query heads that share a key head also share the loads of keys and values. Also here: the rotation of queries, the cache
//! writes, and the sum over the column panels of matrices wider than one packed product.
//!
//! Buffers: queries, gates and outputs `[token][head][32]`, keys and values `[token][key head][64]` pairs, caches
//! `[key head][slot][64]` packed pairs, `turn` `[token][64]` cosines and sines.
const std = @import("std");
const sl = @import("../vk/sl.zig");
const mm = @import("packed_matmul.zig");

pub const HEAD_DIM = 128;
/// Vectors of one head in the output of `attend`: the weighted values, then (largest score, sum of weights).
pub const PART_VECS = 33;
/// Positions that a workgroup takes at a time.
pub const CHUNK = 256;

pub const TurnPush = extern struct { heads: u32 };
pub const KeepPush = extern struct { slots: u32, rotate: u32 };
/// `per`: groups of query heads for each key head.
pub const AttendPush = extern struct { heads: u32, window: u32, slots: u32, per: u32, parts: u32 };
pub const JoinPush = extern struct { heads: u32, parts: u32 };
/// `cap` 0 means none.
pub const SumPush = extern struct { n_tok: u32, rows: u32, panels: u32, x_off: u32, y_stride: u32, y_off: u32, scale: f32 = 1, cap: f32 = 0 };

/// Query heads handled together, or null if `per_key` heads cannot be divided that way.
pub fn grouped(per_key: u32) ?u32 {
    if (per_key % 16 == 0) return if (per_key == 0) null else 16;
    return if (per_key < 16 and std.math.isPowerOfTwo(per_key)) per_key else null;
}

pub fn defs(d: *mm.Defs, group: u32, subgroup: u32) void {
    d.add("H", group);
    d.add("HL", (group + 3) / 4);
    d.add("SUBS", 64 / subgroup);
}

/// Workgroups (head, token).
pub const turn =
    \\local 64;
    \\push { uint heads; };
    \\buffer(0) vec2 q[];
    \\buffer(1) readonly vec2 turn[];
    \\void main() {
    \\  const uint i = (wid.y * heads + wid.x) * 64 + lidx;
    \\  const vec2 a = q[i];
    \\  const vec2 r = turn[wid.y * 64 + lidx];
    \\  q[i] = vec2(a.x * r.x - a.y * r.y, a.x * r.y + a.y * r.x);
    \\}
;

/// Workgroups (key head, token, 1). `HEADS` key heads per token.
pub const keep =
    \\local 64;
    \\push { uint slots, rotate; };
    \\buffer(0) readonly vec2 k[];
    \\buffer(1) readonly vec2 v[];
    \\buffer(2) readonly vec2 turn[];
    \\buffer(3) readonly uint pos[];
    \\buffer(4) uint keys[];
    \\buffer(5) uint values[];
    \\void main() {
    \\  const uint i = (wid.y * HEADS + wid.x) * 64 + lidx;
    \\  const uint to = (wid.x * slots + pos[wid.y] % slots) * 64 + lidx;
    \\  const vec2 a = k[i];
    \\  const vec2 r = rotate != 0 ? turn[wid.y * 64 + lidx] : vec2(1.0, 0.0);
    \\  keys[to] = packHalf2x16(vec2(a.x * r.x - a.y * r.y, a.x * r.y + a.y * r.x));
    \\  values[to] = packHalf2x16(clamp(v[i], vec2(-65504.0), vec2(65504.0)));
    \\}
;

/// Workgroups (part, token, group of query heads).
pub const attend =
    \\local 64;
    \\push { uint heads, window, slots, per, parts; };
    \\buffer(0) readonly vec4 q[];
    \\buffer(1) readonly uvec4 keys[];
    \\buffer(2) readonly uvec4 values[];
    \\buffer(3) readonly uint pos[];
    \\buffer(4) vec4 o[];
    \\shared vec4 qs[32 * H];
    \\shared float weight[256 * H];
    \\shared float most[SUBS * H];
    \\vec4 half4(uvec2 w) { return vec4(unpackHalf2x16(w.x).x, unpackHalf2x16(w.x).y, unpackHalf2x16(w.y).x, unpackHalf2x16(w.y).y); }
    \\void main() {
    \\  const uint count = min(pos[wid.y] + 1, window);
    \\  const uint first = pos[wid.y] + 1 - count;
    \\  const uint cache = wid.z / per * slots;
    \\  const uint from = (wid.y * heads + wid.z * H) * 32;
    \\  for (uint i = lidx; i < 32 * H; i += 64) { qs[i] = q[from + i]; }
    // Each lane sums 8 values of a quarter of the heads, and computes weights of head `own`.
    \\  const uint d = lidx & 15;
    \\  const uint own = lidx % H;
    \\  float own_top = -1e30;
    \\#rep i HL
    \\  const uint h$i = min((lidx >> 4) * HL + $i, H - 1);
    \\  float top$i = -1e30;
    \\  float sum$i = 0.0;
    \\  vec4 a$i = vec4(0.0);
    \\  vec4 b$i = vec4(0.0);
    \\#end
    \\  for (uint c = wid.x * 256; c < count; c += parts * 256) {
    \\    const uint n = min(256, count - c);
    \\    const uint start = (first + c) % slots;
    \\    barrier();
    \\#rep h H
    \\    float m$h = -1e30;
    \\#end
    \\    for (uint j = lidx; j < n; j += 64) {
    \\      const uint at = (cache + (start + j < slots ? start + j : start + j - slots)) * 16;
    \\#rep h H
    \\      float s$h = 0.0;
    \\#end
    \\#rep i 16
    \\      const uvec4 k$i = keys[at + $i];
    \\#end
    \\#rep i 16
    \\      const vec4 u$i = half4(k$i.xy);
    \\      const vec4 w$i = half4(k$i.zw);
    \\#rep h H
    \\      s$h += dot(u$i, qs[$h * 32 + 2 * $i]) + dot(w$i, qs[$h * 32 + 2 * $i + 1]);
    \\#end
    \\#end
    \\#rep h H
    \\      const float x$h = s$h * 0.08838834764831845;
    \\      weight[j * H + $h] = x$h;
    \\      m$h = max(m$h, x$h);
    \\#end
    \\    }
    \\#rep h H
    \\    m$h = subgroupMax(m$h);
    \\#end
    \\    if (sg_lid == 0) {
    \\#rep h H
    \\      most[sg_id * H + $h] = m$h;
    \\#end
    \\    }
    \\    barrier();
    // Weights are relative to the largest score so far. Sums are rescaled when that grows.
    \\#rep i HL
    \\    const float old$i = top$i;
    \\#end
    \\#rep g SUBS
    \\    own_top = max(own_top, most[$g * H + own]);
    \\#rep i HL
    \\    top$i = max(top$i, most[$g * H + h$i]);
    \\#end
    \\#end
    \\#rep i HL
    \\    const float f$i = exp(old$i - top$i);
    \\    sum$i = sum$i * f$i;
    \\    a$i = a$i * f$i;
    \\    b$i = b$i * f$i;
    \\#end
    \\    for (uint i = lidx; i < n * H; i += 64) { weight[i] = exp(weight[i] - own_top); }
    \\    barrier();
    \\    for (uint j = 0; j < n; j += 1) {
    \\      const uvec4 v = values[(cache + (start + j < slots ? start + j : start + j - slots)) * 16 + d];
    \\      const vec4 va = half4(v.xy);
    \\      const vec4 vb = half4(v.zw);
    \\#rep i HL
    \\      const float e$i = weight[j * H + h$i];
    \\      sum$i += e$i;
    \\      a$i += e$i * va;
    \\      b$i += e$i * vb;
    \\#end
    \\    }
    \\  }
    \\  const uint to = ((wid.y * (heads / H) + wid.z) * parts + wid.x) * (H * 33);
    \\#rep i HL
    \\  if ((lidx >> 4) * HL + $i < H) {
    \\    o[to + h$i * 33 + 2 * d] = a$i;
    \\    o[to + h$i * 33 + 2 * d + 1] = b$i;
    \\    if (d == 0) { o[to + h$i * 33 + 32] = vec4(top$i, sum$i, 0.0, 0.0); }
    \\  }
    \\#end
    \\}
;

/// Workgroups (group of query heads, token).
pub const join =
    \\local 64;
    \\push { uint heads, parts; };
    \\buffer(0) readonly vec4 part[];
    \\buffer(1) readonly vec4 gate[];
    \\buffer(2) vec4 o[];
    \\void main() {
    \\  const uint from = (wid.y * (heads / H) + wid.x) * parts * (H * 33);
    \\  const uint to = (wid.y * heads + wid.x * H) * 32;
    \\  for (uint i = lidx; i < 32 * H; i += 64) {
    \\    const uint at = from + i / 32 * 33;
    \\    float top = -1e30;
    \\    for (uint p = 0; p < parts; p += 1) { top = max(top, part[at + p * (H * 33) + 32].x); }
    \\    vec4 r = vec4(0.0);
    \\    float sum = 0.0;
    \\    for (uint p = 0; p < parts; p += 1) {
    \\      const vec4 m = part[at + p * (H * 33) + 32];
    \\      const float f = exp(m.x - top);
    \\      sum += f * m.y;
    \\      r += f * part[at + p * (H * 33) + i % 32];
    \\    }
    \\    o[to + i] = r / sum / (vec4(1.0) + exp(-gate[to + i]));
    \\  }
    \\}
;

/// Workgroups (64 rows, token): sums `[panel][token][row]`, scales and softly caps the result.
pub const sum_panels =
    \\local 64;
    \\push { uint n_tok, rows, panels, x_off, y_stride, y_off; float scale, cap; };
    \\buffer(0) readonly float x[];
    \\buffer(1) float y[];
    \\void main() {
    \\  const uint r = gid.x;
    \\  if (r < rows) {
    \\    float s = 0.0;
    \\    for (uint p = 0; p < panels; p += 1) { s += x[x_off + (p * n_tok + wid.y) * rows + r]; }
    \\    s = s * scale;
    \\    if (cap > 0.0) { s = cap * tanh(clamp(s / cap, -10.0, 10.0)); }
    \\    y[wid.y * y_stride + y_off + r] = s;
    \\  }
    \\}
;

test "windowed attention compiles for every head grouping and subgroup width" {
    const t = std.testing;
    for ([_]u32{ 4, 32, 64 }) |sg| for ([_]u32{ 1, 2, 4, 8, 16 }) |h| {
        var d = mm.Defs{};
        defs(&d, h, sg);
        d.add("HEADS", 2);
        inline for (.{ .{ turn, TurnPush, 2 }, .{ keep, KeepPush, 6 }, .{ attend, AttendPush, 5 }, .{ join, JoinPush, 3 }, .{ sum_panels, SumPush, 2 } }) |x| {
            var s = try sl.compile(t.allocator, "window_attn", x[0], d.items());
            defer s.deinit(t.allocator);
            try t.expectEqual(@as(u32, x[2]), s.bindings);
            try t.expectEqual(@as(u32, @sizeOf(x[1])), s.push_bytes);
        }
    };
    try t.expectEqual(16, grouped(16));
    try t.expectEqual(16, grouped(32));
    try t.expectEqual(2, grouped(2));
    try t.expectEqual(null, grouped(12));
    try t.expectEqual(null, grouped(0));
}
