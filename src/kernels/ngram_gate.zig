//! Injection of hashed n-gram embeddings into four residual streams of 2048 values: a per-stream gate from the match
//! between key and residual, then a causal depthwise convolution (4 taps, dilation 3) of the gated value.
pub const GatePush = extern struct { eps: f32 };
/// `stride`, `prm` and `TRACK` select history versions as in `deltanet_batch`.
pub const ConvPush = extern struct { n_tok: u32, stride: u32 };
/// Tokens of convolution history.
pub const HISTORY = 9;

/// One workgroup per token. `nw` holds the gammas `[key | query | conv]`, each `[4][2048]`.
pub const gate =
    \\local SG;
    \\push { float eps; };
    \\buffer(0) readonly vec4 key[];
    \\buffer(1) readonly vec4 val[];
    \\buffer(2) readonly vec4 res[];
    \\buffer(3) readonly vec4 nw[];
    \\buffer(4) float g[];
    \\buffer(5) vec4 pn[];
    \\void main() {
    \\  const uint t = wid.x;
    \\  const uint at = sg_lid;
    \\  float vv = 0.0;
    \\#rep i NV
    \\  const vec4 v$i = val[t * 512 + at + $i * SG];
    \\  vv += dot(v$i, v$i);
    \\#end
    \\  vv = subgroupAdd(vv) / 2048.0;
    \\  for (uint s = 0; s < 4; s++) {
    \\    const uint b = (t * 4 + s) * 512 + at;
    \\    const uint w = s * 512 + at;
    \\    float kk = 0.0;
    \\    float rr = 0.0;
    \\    float kr = 0.0;
    \\#rep i NV
    \\    const vec4 k$i = key[b + $i * SG];
    \\    const vec4 r$i = res[b + $i * SG];
    \\    kk += dot(k$i, k$i);
    \\    rr += dot(r$i, r$i);
    \\    kr += dot(k$i * nw[w + $i * SG], r$i * nw[2048 + w + $i * SG]);
    \\#end
    \\    const vec3 e = subgroupAdd(vec3(kk, rr, kr));
    \\    const float m = e.z * inversesqrt(e.x / 2048.0 + eps) * inversesqrt(e.y / 2048.0 + eps) * 0.022097086912079608;
    \\    const float gt = 1.0 / (1.0 + exp(-sign(m) * sqrt(max(abs(m), 0.000001))));
    \\    const float n = gt * inversesqrt(gt * gt * vv + eps);
    \\    if (sg_lid == 0) { g[t * 4 + s] = gt; }
    \\#rep i NV
    \\    pn[b + $i * SG] = v$i * n * nw[4096 + w + $i * SG];
    \\#end
    \\  }
    \\}
;

/// Adds `gate * value + silu(conv(normalised))` to the residual. A lane owns four channels and walks the batch, then
/// replaces the history. `w` is `[channel/4][tap]`.
pub const conv =
    \\local 64;
    \\push { uint n_tok, stride; };
    \\buffer(0) vec4 res[];
    \\buffer(1) readonly vec4 val[];
    \\buffer(2) readonly float g[];
    \\buffer(3) readonly vec4 pn[];
    \\buffer(4) readonly vec4 w[];
    \\buffer(5) vec4 hist[];
    \\buffer(6) readonly uint prm[];
    \\void main() {
    \\  const uint c = gid.x;
    \\#rep i 9
    \\  vec4 p$i = hist[prm[2] * stride + $i * 2048 + c];
    \\#end
    \\  const vec4 w0 = w[c * 4];
    \\  const vec4 w1 = w[c * 4 + 1];
    \\  const vec4 w2 = w[c * 4 + 2];
    \\  const vec4 w3 = w[c * 4 + 3];
    \\  for (uint t = 0; t < n_tok; t++) {
    \\#if TRACK
    \\    const uint load = prm[t * 8 + 2];
    \\    if (t > 0 && load != 0xffffffff) {
    \\#rep i 9
    \\      p$i = hist[load * stride + $i * 2048 + c];
    \\#end
    \\    }
    \\#endif
    \\    const vec4 x = pn[t * 2048 + c];
    \\    const vec4 y = w0 * p0 + w1 * p3 + w2 * p6 + w3 * x;
    \\    res[t * 2048 + c] = res[t * 2048 + c] + val[t * 512 + (c & 511)] * g[t * 4 + c / 512] + y / (vec4(1.0) + exp(-y));
    \\    p0 = p1;
    \\    p1 = p2;
    \\    p2 = p3;
    \\    p3 = p4;
    \\    p4 = p5;
    \\    p5 = p6;
    \\    p6 = p7;
    \\    p7 = p8;
    \\    p8 = x;
    \\#if TRACK
    \\#rep i 9
    \\    hist[prm[t * 8 + 3] * stride + $i * 2048 + c] = p$i;
    \\#end
    \\#endif
    \\  }
    \\#if TRACK == 0
    \\#rep i 9
    \\  hist[prm[(n_tok - 1) * 8 + 3] * stride + $i * 2048 + c] = p$i;
    \\#end
    \\#endif
    \\}
;
