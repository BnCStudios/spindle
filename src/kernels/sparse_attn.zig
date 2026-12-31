//! Gated full attention restricted to the blocks chosen by a key indexer, for one GPU's key/value head.
//!
//! Positions are grouped in blocks of 4. A complete block has one pooled index key; a query attends to its best `TOPK`
//! blocks and to the tail of up to 3 positions that do not form a block yet. Below `4 TOPK` positions this is ordinary
//! causal attention.
//!
//! Head width 256, 8 query heads per key/value head, index width 128 with 4 heads, rotary on the first 64 dimensions
//! (pairs `i`, `i+32`) with precomputed `[cos x32 | sin x32]` rows. `prm` (see `batch_rows`) holds the position of each
//! token and the first row of its sequence in the key, value and (divided by 4) pool caches.
pub const BLOCK = 4;
pub const PROJ = 4608; // 8 x (query 256 | gate 256), key 256, value 256
pub const INDEX = 640; // 4 x query 128, key 128
/// Positions whose raw index keys are kept. Taking back up to `TAIL - 3` tokens leaves an unfinished block intact.
pub const TAIL = 64;

pub const EpsPush = extern struct { eps: f32 };
pub const TokPush = extern struct { n_tok: u32 };
pub const SelectPush = extern struct { cap: u32 };

const rope =
    \\vec4 rot(vec4 v, vec4 o, vec4 c, vec4 s, bool first) { return first ? v * c - o * s : o * s + v * c; }
;

/// Workgroups (item, token): items 0..7 normalise and rotate a query head, item 8 writes the key and value cache rows.
/// With `KEYS` there is only item 8.
pub const prep = "local SG;\n" ++ rope ++
    \\
    \\push { float eps; };
    \\buffer(0) readonly vec4 a[];
    \\buffer(1) readonly vec4 wn[];
    \\buffer(2) readonly vec4 cs[];
    \\buffer(3) readonly uint prm[];
    \\buffer(4) vec4 q[];
    \\buffer(5) uvec2 kc[];
    \\buffer(6) uvec2 vc[];
    \\void main() {
    \\  const uint pos = prm[wid.y * 8];
    \\#if KEYS
    \\  const uint item = 8;
    \\#else
    \\  const uint item = wid.x;
    \\#endif
    \\  const bool key = item == 8;
    \\  const uint src = wid.y * 1152 + item * 128;
    \\  float e = 0.0;
    \\#rep i NVA
    \\  const uint j$i = sg_lid * NVA + $i;
    \\  const vec4 v$i = a[src + j$i];
    \\  e += dot(v$i, v$i);
    \\#end
    \\  const float k = inversesqrt(subgroupAdd(e) / 256.0 + eps);
    \\#rep i NVA
    \\  const uint nb$i = key ? 64 + j$i : j$i;
    \\  vec4 r$i = v$i * k * wn[nb$i];
    \\  if (j$i < 16) {
    \\    const uint o$i = j$i ^ 8;
    \\    const vec4 p$i = a[src + o$i] * k * wn[key ? 64 + o$i : o$i];
    \\    r$i = rot(r$i, p$i, cs[pos * 16 + (j$i & 7)], cs[pos * 16 + 8 + (j$i & 7)], j$i < 8);
    \\  }
    \\  if (key) {
    \\    kc[(prm[wid.y * 8 + 1] + pos) * 64 + j$i] = uvec2(packHalf2x16(r$i.xy), packHalf2x16(r$i.zw));
    \\    const vec4 u$i = a[wid.y * 1152 + 1088 + j$i];
    \\    vc[(prm[wid.y * 8 + 1] + pos) * 64 + j$i] = uvec2(packHalf2x16(u$i.xy), packHalf2x16(u$i.zw));
    \\  } else {
    \\    q[(wid.y * 8 + item) * 64 + j$i] = r$i;
    \\  }
    \\#end
    \\}
;

/// Workgroups (head, token): normalised and rotated index queries.
pub const index_query = "local 32;\n" ++ rope ++
    \\
    \\push { float eps; };
    \\buffer(0) readonly vec4 r[];
    \\buffer(1) readonly vec4 wn[];
    \\buffer(2) readonly vec4 cs[];
    \\buffer(3) readonly uint prm[];
    \\buffer(4) vec4 q[];
    \\void main() {
    \\  const uint pos = prm[wid.y * 8];
    \\  const uint src = wid.y * 160 + wid.x * 32;
    \\  const uint j = lidx;
    \\  const vec4 v = r[src + j];
    \\  const float k = inversesqrt(subgroupAdd(dot(v, v)) / 128.0 + eps);
    \\  vec4 o = v * k * wn[j];
    \\  if (j < 16) { o = rot(o, r[src + (j ^ 8)] * k * wn[j ^ 8], cs[pos * 16 + (j & 7)], cs[pos * 16 + 8 + (j & 7)], j < 8); }
    \\  q[(wid.y * 4 + wid.x) * 32 + j] = o;
    \\}
;

/// One workgroup per token. Those that complete a block do: mean of the raw keys, RMS norm, rotation to the first member.
/// `tail[p % TAIL]`, from the row of the sequence on, holds the raw keys of the last positions before the batch.
pub const index_pool = "local 32;\n" ++ rope ++
    \\
    \\push { float eps; };
    \\buffer(0) readonly vec4 r[];
    \\buffer(1) readonly vec4 wn[];
    \\buffer(2) readonly vec4 cs[];
    \\buffer(3) readonly uint prm[];
    \\buffer(4) readonly vec4 tail[];
    \\buffer(5) vec4 pool[];
    // The key `back` positions before that of token `t`.
    \\vec4 raw(uint t, uint back, uint j) {
    \\  if (t - prm[t * 8 + 4] < back) { return tail[(prm[t * 8 + 5] + ((prm[t * 8] - back) & 63)) * 32 + j]; }
    \\  return r[(t - back) * 160 + 128 + j];
    \\}
    \\vec4 mean(uint t, uint j) { return 0.25 * (raw(t, 3, j) + raw(t, 2, j) + raw(t, 1, j) + raw(t, 0, j)); }
    \\void main() {
    \\  const uint t = wid.x;
    \\  if ((prm[t * 8] & 3) != 3) { return; }
    \\  const uint b = prm[t * 8] / 4;
    \\  const uint j = lidx;
    \\  const vec4 v = mean(t, j);
    \\  const float k = inversesqrt(subgroupAdd(dot(v, v)) / 128.0 + eps);
    \\  vec4 o = v * k * wn[32 + j];
    \\  if (j < 16) { o = rot(o, mean(t, j ^ 8) * k * wn[32 + (j ^ 8)], cs[b * 64 + (j & 7)], cs[b * 64 + 8 + (j & 7)], j < 8); }
    \\  pool[(prm[t * 8 + 1] / 4 + b) * 32 + j] = o;
    \\}
;

/// Saves the raw keys of the batch's last tokens. Must run after `index_pool`.
pub const index_tail =
    \\local 32;
    \\push { uint n_tok; };
    \\buffer(0) readonly vec4 r[];
    \\buffer(1) readonly uint prm[];
    \\buffer(2) vec4 tail[];
    \\void main() {
    \\  for (uint i = n_tok > 64 ? n_tok - 64 : 0; i < n_tok; i++) {
    \\    tail[(prm[i * 8 + 5] + (prm[i * 8] & 63)) * 32 + lidx] = r[i * 160 + 128 + lidx];
    \\  }
    \\}
;

/// Blocks scored by one workgroup.
pub const PART = 128;

/// Workgroups (part, token): scores `PART` blocks each, those that are visible. Does nothing while all of them fit.
pub const score =
    \\local SG;
    \\push { uint cap; };
    \\buffer(0) readonly vec4 q[];
    \\buffer(1) readonly vec4 pool[];
    \\buffer(2) readonly uint prm[];
    \\buffer(3) uint sc[];
    \\shared vec4 qs[128];
    \\void main() {
    \\  const uint t = wid.y;
    \\  const uint nb = (prm[t * 8] + 1) / 4;
    \\  const uint b0 = wid.x * 128;
    \\  if (nb <= TOPK || b0 >= nb) { return; }
    \\  const uint first = prm[t * 8 + 1] / 4;
    \\  for (uint i = sg_lid; i < 128; i += SG) { qs[i] = q[t * 128 + i]; }
    \\  barrier();
    \\  for (uint b = b0 + sg_lid; b < min(nb, b0 + 128); b += SG) {
    \\    float h0 = 0.0;
    \\    float h1 = 0.0;
    \\    float h2 = 0.0;
    \\    float h3 = 0.0;
    \\#rep i 32
    \\    const vec4 p$i = pool[(first + b) * 32 + $i];
    \\    h0 += dot(p$i, qs[$i]);
    \\    h1 += dot(p$i, qs[32 + $i]);
    \\    h2 += dot(p$i, qs[64 + $i]);
    \\    h3 += dot(p$i, qs[96 + $i]);
    \\#end
    \\    sc[t * cap + b] = floatBitsToUint(max(h0, 0.0) + max(h1, 0.0) + max(h2, 0.0) + max(h3, 0.0));
    \\  }
    \\}
;

/// One workgroup per token: lists the `TOPK` blocks with the highest scores. Does nothing while all of them fit.
/// The threshold is found digit by digit on the float bits (scores are sums of rectified products, so never negative):
/// each pass counts the scores per value of the next digit in base `SG`.
pub const select =
    \\local SG;
    \\push { uint cap; };
    \\buffer(0) readonly uint prm[];
    \\buffer(1) readonly uint sc[];
    \\buffer(2) uint sel[];
    \\shared uint bins[SG];
    \\void main() {
    \\  const uint t = wid.x;
    \\  const uint nb = (prm[t * 8] + 1) / 4;
    \\  if (nb <= TOPK) { return; }
    \\  const uint row = t * cap;
    \\  uint least = 0xffffffff;
    \\  uint most = 0;
    // Eight blocks per iteration, here and below: their loads overlap instead of each one waiting for the last.
    \\  for (uint b = sg_lid; b < nb; b += 8 * SG) {
    \\#rep u 8
    \\    const uint s$u = sc[row + min(b + $u * SG, nb - 1)];
    \\#end
    \\#rep u 8
    \\    least = min(least, s$u);
    \\    most = max(most, s$u);
    \\#end
    \\  }
    // At least TOPK scores are >= lo, and `over` < TOPK are >= lo + (SG << shift).
    \\  uint lo = subgroupMin(least);
    \\  uint over = 0;
    \\  const uint digit = findMSB(SG);
    \\  uint shift = findMSB(max(subgroupMax(most) - lo, 1)) / digit * digit;
    \\  for (uint pass = 0; pass < 32; pass++) {
    \\    barrier();
    \\    bins[sg_lid] = 0;
    \\    barrier();
    \\    for (uint b = sg_lid; b < nb; b += 8 * SG) {
    \\#rep u 8
    \\      const uint s$u = sc[row + min(b + $u * SG, nb - 1)];
    \\#end
    \\#rep u 8
    \\      const uint k$u = (s$u - lo) >> shift;
    \\      if (b + $u * SG < nb && s$u >= lo && k$u < SG) { atomicAdd(bins[k$u], 1); }
    \\#end
    \\    }
    \\    barrier();
    \\    const uint c = bins[SG - 1 - sg_lid];
    \\    const uint before = over + subgroupExclusiveAdd(c);
    \\    const bool here = before < TOPK && before + c >= TOPK;
    \\    lo += subgroupMin(here ? SG - 1 - sg_lid : 0xffffffff) << shift;
    \\    over = subgroupMin(here ? before : 0xffffffff);
    \\    if (shift == 0) { break; }
    \\    shift -= digit;
    \\  }
    \\  uint above = 0;
    \\  uint ties = 0;
    \\  for (uint b = sg_lid; b < nb; b += 8 * SG) {
    \\#rep u 8
    \\    const uint s$u = sc[row + min(b + $u * SG, nb - 1)];
    \\#end
    \\#rep u 8
    \\    if (b + $u * SG < nb) { above += uint(s$u > lo); ties += uint(s$u == lo); }
    \\#end
    \\  }
    \\  uint at = subgroupExclusiveAdd(above);
    \\  uint tie = over + subgroupExclusiveAdd(ties);
    \\  for (uint b = sg_lid; b < nb; b += 8 * SG) {
    \\#rep u 8
    \\    const uint s$u = sc[row + min(b + $u * SG, nb - 1)];
    \\#end
    \\#rep u 8
    \\    if (b + $u * SG < nb) {
    \\      if (s$u > lo) { sel[t * TOPK + at] = b + $u * SG; at += 1; }
    \\      if (s$u == lo) { if (tie < TOPK) { sel[t * TOPK + tie] = b + $u * SG; } tie += 1; }
    \\    }
    \\#end
    \\  }
    \\}
;

/// Workgroups (head, token): attention over the selected positions, gated per value by `sigmoid(gate)`.
/// With `PARTS` > 1 there are that many workgroups per head. Each writes a partial sum for `attend_join`: 64 vectors, then
/// the highest score, which its weights are relative to, and the sum of the weights.
pub const attend =
    \\local SG;
    \\buffer(0) readonly vec4 q[];
    \\buffer(1) readonly uvec4 kc[];
    \\buffer(2) readonly uvec2 vc[];
    \\buffer(3) readonly uint sel[];
    \\buffer(4) readonly uint prm[];
    \\#if PARTS > 1
    \\buffer(5) vec4 o[];
    \\#else
    \\buffer(5) readonly vec4 a[];
    \\buffer(6) vec4 o[];
    \\#endif
    \\shared vec4 qs[64];
    \\shared float p[PPOS + 8];
    \\shared uint ps[PPOS + 8];
    \\vec4 half4(uvec2 w) { return vec4(unpackHalf2x16(w.x).x, unpackHalf2x16(w.x).y, unpackHalf2x16(w.y).x, unpackHalf2x16(w.y).y); }
    \\void main() {
    \\  const uint t = wid.y;
    \\  const uint seen = prm[t * 8] + 1;
    \\  const uint nb = seen / 4;
    \\  const uint used = min(nb, TOPK);
    \\  const uint all = used * 4 + (seen & 3);
    \\  const uint head = wid.x / PARTS;
    \\  const uint size = (all + 8 * PARTS - 1) / (8 * PARTS) * 8;
    \\  const uint i0 = min(wid.x % PARTS * size, all);
    \\  const uint n = min(size, all - i0);
    \\  for (uint i = sg_lid; i < 64; i += SG) { qs[i] = q[(t * 8 + head) * 64 + i]; }
    \\  barrier();
    \\  float top = -1e30;
    \\  for (uint c = sg_lid; c < n; c += SG) {
    \\    const uint i = i0 + c;
    \\    uint pos = i;
    \\    if (nb > TOPK) { if (i < used * 4) { pos = sel[t * TOPK + i / 4] * 4 + (i & 3); } else { pos = nb * 4 + i - used * 4; } }
    \\    pos += prm[t * 8 + 1];
    \\    float s = 0.0;
    \\#rep j 32
    \\    const uvec4 k$j = kc[pos * 32 + $j];
    \\    s += dot(half4(k$j.xy), qs[2 * $j]) + dot(half4(k$j.zw), qs[2 * $j + 1]);
    \\#end
    \\    s = s * 0.0625;
    \\    p[c] = s;
    \\    ps[c] = pos;
    \\    top = max(top, s);
    \\  }
    \\  top = subgroupMax(top);
    \\  float sum = 0.0;
    \\  for (uint i = sg_lid; i < n; i += SG) { const float w = exp(p[i] - top); p[i] = w; sum += w; }
    // Padding for the unrolled loop below.
    \\  if (sg_lid < 8) { p[n + sg_lid] = 0.0; ps[n + sg_lid] = 0; }
    \\  sum = subgroupAdd(sum);
    \\  barrier();
    \\#rep i NVA
    \\  vec4 r$i = vec4(0.0);
    \\#end
    \\  const uint d = sg_lid * NVA;
    // Eight positions per iteration: their loads overlap instead of each one waiting for the last.
    \\  for (uint i = 0; i < n; i += 8) {
    \\#rep u 8
    \\#rep i NVA
    \\    const uvec2 v$u_$i = vc[ps[i + $u] * 64 + d + $i];
    \\#end
    \\#end
    \\#rep u 8
    \\#rep i NVA
    \\    r$i += p[i + $u] * half4(v$u_$i);
    \\#end
    \\#end
    \\  }
    \\#if PARTS > 1
    \\  const uint to = ((t * 8 + head) * PARTS + wid.x % PARTS) * 65;
    \\#rep i NVA
    \\  o[to + d + $i] = r$i;
    \\#end
    \\  if (sg_lid == 0) { o[to + 64] = vec4(top, sum, 0.0, 0.0); }
    \\#else
    \\  const float inv = 1.0 / sum;
    \\#rep i NVA
    \\  const vec4 g$i = a[t * 1152 + head * 128 + 64 + d + $i];
    \\  o[(t * 8 + head) * 64 + d + $i] = r$i * inv / (vec4(1.0) + exp(-g$i));
    \\#end
    \\#endif
    \\}
;

/// Workgroups (head, token): completes the partial sums of `attend`, 65 vectors each.
pub const attend_join =
    \\local SG;
    \\buffer(0) readonly vec4 part[];
    \\buffer(1) readonly vec4 a[];
    \\buffer(2) vec4 o[];
    \\void main() {
    \\  const uint from = (wid.y * 8 + wid.x) * PARTS * 65;
    \\  const uint d = sg_lid * NVA;
    \\  float top = -1e30;
    \\  float sum = 0.0;
    \\#rep i NVA
    \\  vec4 r$i = vec4(0.0);
    \\#end
    \\#rep p PARTS
    \\  const vec4 m$p = part[from + $p * 65 + 64];
    \\#rep i NVA
    \\  const vec4 v$p_$i = part[from + $p * 65 + d + $i];
    \\#end
    \\#end
    \\#rep p PARTS
    \\  top = max(top, m$p.x);
    \\#end
    \\#rep p PARTS
    \\  const float f$p = exp(m$p.x - top);
    \\  sum += f$p * m$p.y;
    \\#rep i NVA
    \\  r$i += f$p * v$p_$i;
    \\#end
    \\#end
    \\#rep i NVA
    \\  const vec4 g$i = a[wid.y * 1152 + wid.x * 128 + 64 + d + $i];
    \\  o[(wid.y * 8 + wid.x) * 64 + d + $i] = r$i / sum / (vec4(1.0) + exp(-g$i));
    \\#end
    \\}
;

/// `attend` with one workgroup per token, whose query heads share the loads of keys and values: slower for few tokens,
/// faster for many. Positions are taken in chunks, whose weights are relative to the largest score so
/// far; sums are rescaled when that grows.
pub const attend_batch =
    \\local SG;
    \\buffer(0) readonly vec4 q[];
    \\buffer(1) readonly uvec4 kc[];
    \\buffer(2) readonly uvec2 vc[];
    \\buffer(3) readonly uint sel[];
    \\buffer(4) readonly uint prm[];
    \\buffer(5) readonly vec4 a[];
    \\buffer(6) vec4 o[];
    \\shared vec4 qs[512];
    \\shared float p[2048];
    \\shared uint ps[256];
    \\vec4 half4(uvec2 w) { return vec4(unpackHalf2x16(w.x).x, unpackHalf2x16(w.x).y, unpackHalf2x16(w.y).x, unpackHalf2x16(w.y).y); }
    \\void main() {
    \\  const uint t = wid.x;
    \\  const uint seen = prm[t * 8] + 1;
    \\  const uint nb = seen / 4;
    \\  const uint used = min(nb, TOPK);
    \\  const uint n = used * 4 + (seen & 3);
    \\  for (uint i = sg_lid; i < 512; i += SG) { qs[i] = q[t * 512 + i]; }
    \\  const uint d = sg_lid * NVA;
    \\#rep h 8
    \\  float top$h = -1e30;
    \\  float sum$h = 0.0;
    \\#rep i NVA
    \\  vec4 r$h_$i = vec4(0.0);
    \\#end
    \\#end
    \\  for (uint i0 = 0; i0 < n; i0 += 256) {
    \\    const uint m = min(256, n - i0);
    \\    barrier();
    \\#rep h 8
    \\    float max$h = top$h;
    \\#end
    \\    for (uint c = sg_lid; c < 256; c += SG) {
    \\      const uint i = i0 + c;
    \\      uint pos = i;
    \\      if (c < m) {
    \\        if (nb > TOPK) { if (i < used * 4) { pos = sel[t * TOPK + i / 4] * 4 + (i & 3); } else { pos = nb * 4 + i - used * 4; } }
    \\        pos += prm[t * 8 + 1];
    \\#rep h 8
    \\        float s$h = 0.0;
    \\#end
    \\#rep j 32
    \\        const uvec4 k$j = kc[pos * 32 + $j];
    \\#end
    \\#rep j 32
    \\        const vec4 u$j = half4(k$j.xy);
    \\        const vec4 v$j = half4(k$j.zw);
    \\#rep h 8
    \\        s$h += dot(u$j, qs[$h * 64 + 2 * $j]) + dot(v$j, qs[$h * 64 + 2 * $j + 1]);
    \\#end
    \\#end
    \\        ps[c] = pos;
    \\#rep h 8
    \\        p[c * 8 + $h] = s$h * 0.0625;
    \\        max$h = max(max$h, s$h * 0.0625);
    \\#end
    \\      } else {
    // Padding of the last chunk.
    \\        ps[c] = prm[t * 8 + 1];
    \\#rep h 8
    \\        p[c * 8 + $h] = -1e30;
    \\#end
    \\      }
    \\    }
    \\#rep h 8
    \\    max$h = subgroupMax(max$h);
    \\    const float f$h = exp(top$h - max$h);
    \\    top$h = max$h;
    \\    sum$h = sum$h * f$h;
    \\#rep i NVA
    \\    r$h_$i = r$h_$i * f$h;
    \\#end
    \\#end
    \\    for (uint c = sg_lid; c < 256; c += SG) {
    \\#rep h 8
    \\      const float w$h = exp(p[c * 8 + $h] - top$h);
    \\      p[c * 8 + $h] = w$h;
    \\      sum$h += w$h;
    \\#end
    \\    }
    \\    barrier();
    // Eight positions per iteration: their loads overlap instead of each one waiting for the last.
    \\    for (uint i = 0; i < m; i += 8) {
    \\#rep u 8
    \\#rep i NVA
    \\      const uvec2 z$u_$i = vc[ps[i + $u] * 64 + d + $i];
    \\#end
    \\#end
    \\#rep u 8
    \\#rep i NVA
    \\      const vec4 y$u_$i = half4(z$u_$i);
    \\#rep h 8
    \\      r$h_$i += p[(i + $u) * 8 + $h] * y$u_$i;
    \\#end
    \\#end
    \\#end
    \\    }
    \\  }
    \\#rep h 8
    \\  const float inv$h = 1.0 / subgroupAdd(sum$h);
    \\#rep i NVA
    \\  const vec4 g$h_$i = a[t * 1152 + $h * 128 + 64 + d + $i];
    \\  o[(t * 8 + $h) * 64 + d + $i] = r$h_$i * inv$h / (vec4(1.0) + exp(-g$h_$i));
    \\#end
    \\#end
    \\}
;
