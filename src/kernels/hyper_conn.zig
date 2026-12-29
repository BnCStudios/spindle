//! Residual update of low-rank hyper-connections with four parallel streams of 2048 values.
//!
//! `combine`: `res[s] += out * 2 sigmoid(inject[s])`, where `inject` is the tail of the four partial `down` products.
//! `norm`: RMS norm per stream times the per-stream gamma, the input of the next `down`/`mix_streams` pair.
pub const STREAMS = 4;
/// Row stride of one partial `down` product: 256 low-rank values and four injection logits.
pub const LOW = 260;

pub const Push = extern struct { n_tok: u32, t0: u32 = 0, eps: f32 = 0 };

/// Defines: `SG`, `INIT` (streams start as copies of `mine`), `COMBINE`, `PEER` (add the other GPU's partial), `HALF` (the
/// peer's partial is packed FP16; the own one is rounded the same way so that both GPUs compute equal sums), `JOIN` (adds
/// `mine` to every stream), `NORM`.
pub const source =
    \\local SG;
    \\push { uint n_tok, t0; float eps; };
    \\buffer(0) vec4 res[];
    \\buffer(1) readonly vec4 mine[];
    \\#if HALF
    \\buffer(2) readonly uvec2 peer[];
    \\#else
    \\buffer(2) readonly vec4 peer[];
    \\#endif
    \\buffer(3) readonly float part[];
    \\buffer(4) vec4 xn[];
    \\buffer(5) readonly vec4 gamma[];
    \\uvec2 pack4(vec4 v) { return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw)); }
    \\vec4 half4(uvec2 w) { return vec4(unpackHalf2x16(w.x).x, unpackHalf2x16(w.x).y, unpackHalf2x16(w.y).x, unpackHalf2x16(w.y).y); }
    \\void main() {
    \\  const uint t = t0 + wid.x;
    // Consecutive lanes read consecutive vectors, so one load instruction touches few cache lines.
    \\  const uint at = sg_lid;
    \\#if INIT
    \\#rep i NV
    \\  const vec4 o$i = mine[t * 512 + at + $i * SG];
    \\#end
    \\#endif
    \\#if COMBINE
    \\#rep i NV
    \\#if PEER
    \\#if HALF
    \\  const vec4 o$i = half4(pack4(clamp(mine[t * 512 + at + $i * SG], vec4(-65504.0), vec4(65504.0)))) + half4(peer[t * 512 + at + $i * SG]);
    \\#else
    \\  const vec4 o$i = mine[t * 512 + at + $i * SG] + peer[t * 512 + at + $i * SG];
    \\#endif
    \\#else
    \\  const vec4 o$i = mine[t * 512 + at + $i * SG];
    \\#endif
    \\#end
    \\#endif
    \\#rep s 4
    \\  const uint b$s = (t * 4 + $s) * 512 + at;
    \\#if COMBINE
    \\  const uint p$s = t * 1040 + 256 + $s;
    \\  const float w$s = 2.0 / (1.0 + exp(-0.25 * (part[p$s] + part[p$s + 260] + part[p$s + 520] + part[p$s + 780])));
    \\#endif
    \\#rep i NV
    \\#if INIT
    \\  const vec4 r$s_$i = o$i;
    \\  res[b$s + $i * SG] = r$s_$i;
    \\#endif
    \\#if COMBINE
    \\  const vec4 r$s_$i = res[b$s + $i * SG] + o$i * w$s;
    \\  res[b$s + $i * SG] = r$s_$i;
    \\#endif
    \\#if JOIN
    \\  const vec4 r$s_$i = res[b$s + $i * SG] + mine[t * 512 + at + $i * SG];
    \\  res[b$s + $i * SG] = r$s_$i;
    \\#endif
    \\#if PLAIN
    \\  const vec4 r$s_$i = res[b$s + $i * SG];
    \\#endif
    \\#end
    \\#if NORM
    \\  float e$s = 0.0;
    \\#rep i NV
    \\  e$s += dot(r$s_$i, r$s_$i);
    \\#end
    \\  const float k$s = inversesqrt(subgroupAdd(e$s) / 2048.0 + eps);
    \\#rep i NV
    \\  xn[(wid.x * 4 + $s) * 512 + at + $i * SG] = r$s_$i * k$s * gamma[$s * 512 + at + $i * SG];
    \\#end
    \\#endif
    \\#end
    \\}
;
