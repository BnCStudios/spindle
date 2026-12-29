//! Gated full attention restricted to the blocks chosen by a key indexer, for one GPU's key/value head.
//!
//! Positions are grouped in blocks of 4. A complete block has one pooled index key; a query attends to its best `TOPK`
//! blocks and to the tail of up to 3 positions that do not form a block yet. Below `4 TOPK` positions this is ordinary
//! causal attention.
//!
//! Head width 256, 8 query heads per key/value head, index width 128 with 4 heads, rotary on the first 64 dimensions
//! (pairs `i`, `i+32`) with precomputed `[cos x32 | sin x32]` rows. `prm[0]` is the position of the batch's first token,
//! `prm[2]` the first row of its sequence in the key, value and (divided by 4) pool caches.
pub const BLOCK = 4;
pub const PROJ = 4608; // 8 x (query 256 | gate 256), key 256, value 256
pub const INDEX = 640; // 4 x query 128, key 128
/// Positions whose raw index keys are kept. Taking back up to `TAIL - 3` tokens leaves an unfinished block intact.
pub const TAIL = 16;

pub const EpsPush = extern struct { eps: f32 };
pub const PoolPush = extern struct { n_tok: u32, eps: f32 };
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
    \\  const uint pos = prm[0] + wid.y;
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
    \\    kc[(prm[2] + pos) * 64 + j$i] = uvec2(packHalf2x16(r$i.xy), packHalf2x16(r$i.zw));
    \\    const vec4 u$i = a[wid.y * 1152 + 1088 + j$i];
    \\    vc[(prm[2] + pos) * 64 + j$i] = uvec2(packHalf2x16(u$i.xy), packHalf2x16(u$i.zw));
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
    \\  const uint pos = prm[0] + wid.y;
    \\  const uint src = wid.y * 160 + wid.x * 32;
    \\  const uint j = lidx;
    \\  const vec4 v = r[src + j];
    \\  const float k = inversesqrt(subgroupAdd(dot(v, v)) / 128.0 + eps);
    \\  vec4 o = v * k * wn[j];
    \\  if (j < 16) { o = rot(o, r[src + (j ^ 8)] * k * wn[j ^ 8], cs[pos * 16 + (j & 7)], cs[pos * 16 + 8 + (j & 7)], j < 8); }
    \\  q[(wid.y * 4 + wid.x) * 32 + j] = o;
    \\}
;

/// One workgroup per block the batch may complete: mean of the raw keys, RMS norm, rotation to the first member.
/// `tail[p % TAIL]` holds the raw keys of the last positions before the batch.
pub const index_pool = "local 32;\n" ++ rope ++
    \\
    \\push { uint n_tok; float eps; };
    \\buffer(0) readonly vec4 r[];
    \\buffer(1) readonly vec4 wn[];
    \\buffer(2) readonly vec4 cs[];
    \\buffer(3) readonly uint prm[];
    \\buffer(4) readonly vec4 tail[];
    \\buffer(5) vec4 pool[];
    \\vec4 raw(uint p, uint j) {
    \\  const uint p0 = prm[0];
    \\  if (p < p0) { return tail[(p & 15) * 32 + j]; }
    \\  return r[(p - p0) * 160 + 128 + j];
    \\}
    \\vec4 mean(uint b, uint j) { return 0.25 * (raw(b * 4, j) + raw(b * 4 + 1, j) + raw(b * 4 + 2, j) + raw(b * 4 + 3, j)); }
    \\void main() {
    \\  const uint b = prm[0] / 4 + wid.x;
    \\  if (b * 4 + 3 >= prm[0] + n_tok) { return; }
    \\  const uint j = lidx;
    \\  const vec4 v = mean(b, j);
    \\  const float k = inversesqrt(subgroupAdd(dot(v, v)) / 128.0 + eps);
    \\  vec4 o = v * k * wn[32 + j];
    \\  if (j < 16) { o = rot(o, mean(b, j ^ 8) * k * wn[32 + (j ^ 8)], cs[b * 64 + (j & 7)], cs[b * 64 + 8 + (j & 7)], j < 8); }
    \\  pool[(prm[2] / 4 + b) * 32 + j] = o;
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
    \\  for (uint i = n_tok > 16 ? n_tok - 16 : 0; i < n_tok; i++) {
    \\    tail[((prm[0] + i) & 15) * 32 + lidx] = r[i * 160 + 128 + lidx];
    \\  }
    \\}
;

/// One workgroup per token: scores all visible blocks and lists the best `TOPK`. Does nothing while all of them fit.
/// The threshold is found by bisection on the float bits (scores are sums of rectified products, so never negative).
pub const select =
    \\local SG;
    \\push { uint cap; };
    \\buffer(0) readonly vec4 q[];
    \\buffer(1) readonly vec4 pool[];
    \\buffer(2) readonly uint prm[];
    \\buffer(3) uint sc[];
    \\buffer(4) uint sel[];
    \\shared vec4 qs[128];
    \\void main() {
    \\  const uint t = wid.x;
    \\  const uint nb = (prm[0] + t + 1) / 4;
    \\  if (nb <= TOPK) { return; }
    \\  const uint first = prm[2] / 4;
    \\  for (uint i = sg_lid; i < 128; i += SG) { qs[i] = q[t * 128 + i]; }
    \\  barrier();
    \\  uint hi = 0;
    \\  for (uint b = sg_lid; b < nb; b += SG) {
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
    \\    const uint s = floatBitsToUint(max(h0, 0.0) + max(h1, 0.0) + max(h2, 0.0) + max(h3, 0.0));
    \\    sc[t * cap + b] = s;
    \\    hi = max(hi, s);
    \\  }
    \\  memoryBarrierBuffer();
    \\  barrier();
    // Largest `lo` with at least TOPK scores >= lo.
    \\  uint lo = 0;
    \\  hi = subgroupMax(hi) + 1;
    \\  while (hi - lo > 1) {
    \\    const uint mid = lo + (hi - lo) / 2;
    \\    uint n = 0;
    \\    for (uint b = sg_lid; b < nb; b += SG) { n += uint(sc[t * cap + b] >= mid); }
    \\    if (subgroupAdd(n) >= TOPK) { lo = mid; } else { hi = mid; }
    \\  }
    \\  uint above = 0;
    \\  for (uint b = sg_lid; b < nb; b += SG) { above += uint(sc[t * cap + b] > lo); }
    \\  uint at = subgroupExclusiveAdd(above);
    \\  const uint total = subgroupAdd(above);
    \\  uint ties = 0;
    \\  for (uint b = sg_lid; b < nb; b += SG) {
    \\    const uint s = sc[t * cap + b];
    \\    if (s > lo) { sel[t * TOPK + at] = b; at += 1; }
    \\    ties += uint(s == lo);
    \\  }
    \\  at = total + subgroupExclusiveAdd(ties);
    \\  for (uint b = sg_lid; b < nb; b += SG) {
    \\    if (sc[t * cap + b] == lo) { if (at < TOPK) { sel[t * TOPK + at] = b; } at += 1; }
    \\  }
    \\}
;

/// Workgroups (head, token): attention over the selected positions, gated per value by `sigmoid(gate)`.
pub const attend =
    \\local SG;
    \\buffer(0) readonly vec4 q[];
    \\buffer(1) readonly uvec4 kc[];
    \\buffer(2) readonly uvec2 vc[];
    \\buffer(3) readonly uint sel[];
    \\buffer(4) readonly uint prm[];
    \\buffer(5) readonly vec4 a[];
    \\buffer(6) vec4 o[];
    \\shared vec4 qs[64];
    \\shared float p[NPOS + 8];
    \\shared uint ps[NPOS + 8];
    \\vec4 half4(uvec2 w) { return vec4(unpackHalf2x16(w.x).x, unpackHalf2x16(w.x).y, unpackHalf2x16(w.y).x, unpackHalf2x16(w.y).y); }
    \\void main() {
    \\  const uint t = wid.y;
    \\  const uint seen = prm[0] + t + 1;
    \\  const uint nb = seen / 4;
    \\  const uint used = min(nb, TOPK);
    \\  const uint n = used * 4 + (seen & 3);
    \\  for (uint i = sg_lid; i < 64; i += SG) { qs[i] = q[(t * 8 + wid.x) * 64 + i]; }
    \\  barrier();
    \\  float top = -1e30;
    \\  for (uint i = sg_lid; i < n; i += SG) {
    \\    uint pos = i;
    \\    if (nb > TOPK) { if (i < used * 4) { pos = sel[t * TOPK + i / 4] * 4 + (i & 3); } else { pos = nb * 4 + i - used * 4; } }
    \\    pos += prm[2];
    \\    float s = 0.0;
    \\#rep j 32
    \\    const uvec4 k$j = kc[pos * 32 + $j];
    \\    s += dot(half4(k$j.xy), qs[2 * $j]) + dot(half4(k$j.zw), qs[2 * $j + 1]);
    \\#end
    \\    s = s * 0.0625;
    \\    p[i] = s;
    \\    ps[i] = pos;
    \\    top = max(top, s);
    \\  }
    \\  top = subgroupMax(top);
    \\  float sum = 0.0;
    \\  for (uint i = sg_lid; i < n; i += SG) { const float w = exp(p[i] - top); p[i] = w; sum += w; }
    // Padding for the unrolled loop below.
    \\  if (sg_lid < 8) { p[n + sg_lid] = 0.0; ps[n + sg_lid] = 0; }
    \\  const float inv = 1.0 / subgroupAdd(sum);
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
    \\#rep i NVA
    \\  const vec4 g$i = a[t * 1152 + wid.x * 128 + 64 + d + $i];
    \\  o[(t * 8 + wid.x) * 64 + d + $i] = r$i * inv / (vec4(1.0) + exp(-g$i));
    \\#end
    \\}
;
