//! Gated DeltaNet over a batch of consecutive tokens, for one GPU's share of the heads.
//!
//! The share is `HK` key heads and `2 HK` value heads of 128 dimensions; value head `h` uses key head `h % HK`.
//! `proj` holds `[q | k | v | z]` per token.
//!
//! State and history exist in several versions, `stride` vectors apart. `prm` (see `batch_rows`) tells which one a run of
//! tokens starts from. With `TRACK` a batch may have several runs and keeps the state after each token, so that the last
//! tokens of a run can be taken back; otherwise it keeps only the final state.
pub const ConvPush = extern struct { n_tok: u32, stride: u32 };
pub const StatePush = extern struct { n_tok: u32, eps: f32, stride: u32 };
pub const GatePush = extern struct { eps: f32 };

/// Depthwise causal convolution (4 taps) and SiLU. A lane owns four channels and walks the whole batch, so the three
/// history rows can be replaced in the same dispatch. `w` is `[channel/4][tap]`.
pub const conv =
    \\local SG;
    \\push { uint n_tok, stride; };
    \\buffer(0) readonly vec4 a[];
    \\buffer(1) readonly vec4 w[];
    \\buffer(2) vec4 hist[];
    \\buffer(3) vec4 o[];
    \\buffer(4) readonly uint prm[];
    \\void main() {
    \\  const uint c = wid.x * SG + lidx;
    \\  const vec4 w0 = w[c * 4];
    \\  const vec4 w1 = w[c * 4 + 1];
    \\  const vec4 w2 = w[c * 4 + 2];
    \\  const vec4 w3 = w[c * 4 + 3];
    \\  const uint from = prm[2] * stride + c;
    \\  vec4 p0 = hist[from];
    \\  vec4 p1 = hist[HK * 128 + from];
    \\  vec4 p2 = hist[HK * 256 + from];
    \\  for (uint t = 0; t < n_tok; t++) {
    \\#if TRACK
    \\    const uint load = prm[t * 8 + 2];
    \\    if (t > 0 && load != 0xffffffff) {
    \\      p0 = hist[load * stride + c];
    \\      p1 = hist[load * stride + HK * 128 + c];
    \\      p2 = hist[load * stride + HK * 256 + c];
    \\    }
    \\#endif
    \\    const vec4 x = a[t * (HK * 192) + c];
    \\    const vec4 y = w0 * p0 + w1 * p1 + w2 * p2 + w3 * x;
    \\    o[t * (HK * 128) + c] = y / (vec4(1.0) + exp(-y));
    \\    p0 = p1;
    \\    p1 = p2;
    \\    p2 = x;
    \\#if TRACK
    \\    const uint to = prm[t * 8 + 3] * stride + c;
    \\    hist[to] = p0;
    \\    hist[to + HK * 128] = p1;
    \\    hist[to + HK * 256] = p2;
    \\#endif
    \\  }
    \\#if TRACK == 0
    \\  const uint to = prm[(n_tok - 1) * 8 + 3] * stride + c;
    \\  hist[to] = p0;
    \\  hist[to + HK * 128] = p1;
    \\  hist[to + HK * 256] = p2;
    \\#endif
    \\}
;

/// The recurrence. State rows are independent, so two lanes keep one row of 128 in registers for the whole batch.
/// `ba` is `[beta | alpha]` per token, `ad` is `[a | dt]`.
pub const state =
    \\local SG;
    \\push { uint n_tok; float eps; uint stride; };
    \\buffer(0) vec4 st[];
    \\buffer(1) readonly vec4 c[];
    \\buffer(2) readonly float cv[];
    \\buffer(3) readonly float ba[];
    \\buffer(4) readonly float ad[];
    \\buffer(5) float o[];
    \\buffer(6) readonly uint prm[];
    \\void main() {
    \\  const uint row = wid.x * (SG / 2) + sg_lid / 2;
    \\  const uint side = (sg_lid & 1) * 16;
    \\  const uint head = row / 128;
    \\  const uint kh = head % HK;
    \\  const float a = ad[head];
    \\  const float dt = ad[HK * 2 + head];
    \\  const uint from = prm[2] * stride + row * 32 + side;
    \\#rep i 16
    \\  vec4 s$i = st[from + $i];
    \\#end
    \\  for (uint t = 0; t < n_tok; t++) {
    \\#if TRACK
    \\    const uint load = prm[t * 8 + 2];
    \\    if (t > 0 && load != 0xffffffff) {
    \\#rep i 16
    \\      s$i = st[load * stride + row * 32 + side + $i];
    \\#end
    \\    }
    \\#endif
    \\    const float beta = 1.0 / (1.0 + exp(-ba[t * (HK * 4) + head]));
    \\    const float al = ba[t * (HK * 4) + HK * 2 + head] + dt;
    \\    const float decay = exp(a * (al > 20.0 ? al : log(1.0 + exp(al))));
    \\    const uint qi = t * (HK * 128) + kh * 32 + side;
    \\    const uint ki = qi + HK * 32;
    \\    float sk = 0.0;
    \\    float kk = 0.0;
    \\    float qq = 0.0;
    \\#rep i 16
    \\    const vec4 k$i = c[ki + $i];
    \\    const vec4 q$i = c[qi + $i];
    \\#end
    \\#rep i 16
    \\    s$i = s$i * decay;
    \\    sk += dot(s$i, k$i);
    \\    kk += dot(k$i, k$i);
    \\    qq += dot(q$i, q$i);
    \\#end
    \\    const vec3 e = subgroupClusteredAdd2(vec3(sk, kk, qq));
    \\    const float v = cv[t * (HK * 512) + HK * 256 + row];
    \\    const float ik = inversesqrt(e.y + eps);
    \\    const float d = (v - e.x * ik) * beta * ik;
    \\    float sq = 0.0;
    \\#rep i 16
    \\    s$i = s$i + d * k$i;
    \\    sq += dot(s$i, q$i);
    \\#end
    \\    sq = subgroupClusteredAdd2(sq);
    \\    if (side == 0) { o[t * (HK * 256) + row] = sq * inversesqrt(e.z + eps) * 0.08838834764831845; }
    \\#if TRACK
    \\#rep i 16
    \\    st[prm[t * 8 + 3] * stride + row * 32 + side + $i] = s$i;
    \\#end
    \\#endif
    \\  }
    \\#if TRACK == 0
    \\#rep i 16
    \\  st[prm[(n_tok - 1) * 8 + 3] * stride + row * 32 + side + $i] = s$i;
    \\#end
    \\#endif
    \\}
;

/// RMS norm per value head, gated by `sigmoid(z)`. Workgroups: (head, token).
pub const gate =
    \\local 32;
    \\push { float eps; };
    \\buffer(0) readonly vec4 x[];
    \\buffer(1) readonly vec4 w[];
    \\buffer(2) readonly vec4 a[];
    \\buffer(3) vec4 y[];
    \\void main() {
    \\  const uint at = wid.x * 32 + lidx;
    \\  const vec4 v = x[wid.y * (HK * 64) + at];
    \\  const float k = inversesqrt(subgroupAdd(dot(v, v)) / 128.0 + eps);
    \\  const vec4 z = a[wid.y * (HK * 192) + HK * 128 + at];
    \\  y[wid.y * (HK * 64) + at] = v * k * w[lidx] / (vec4(1.0) + exp(-z));
    \\}
;
