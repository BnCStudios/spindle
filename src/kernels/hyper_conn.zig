//! Residual update of low-rank hyper-connections with four parallel streams of 2048 values.
//!
//! `combine`: `res[s] += out * 2 sigmoid(inject[s])`, where `inject` is the tail of the four partial `down` products.
//! `norm`: RMS norm per stream times the per-stream gamma, the input of the next `down`/`mix_streams` pair.
pub const STREAMS = 4;
/// Row stride of one partial `down` product: 256 low-rank values and four injection logits.
pub const LOW = 260;

pub const Push = extern struct { n_tok: u32, t0: u32 = 0, eps: f32 = 0 };

/// Defines: `SG`, `INIT` (streams start as copies of `mine`), `COMBINE`, `PEER` (add the other GPU's partial), `NORM`.
pub const source =
    \\local SG;
    \\push { uint n_tok, t0; float eps; };
    \\buffer(0) vec4 res[];
    \\buffer(1) readonly vec4 mine[];
    \\buffer(2) readonly vec4 peer[];
    \\buffer(3) readonly float part[];
    \\buffer(4) vec4 xn[];
    \\buffer(5) readonly vec4 gamma[];
    \\void main() {
    \\  const uint t = t0 + wid.x;
    \\  const uint at = sg_lid * NV;
    \\#if INIT
    \\#rep i NV
    \\  const vec4 o$i = mine[t * 512 + at + $i];
    \\#end
    \\#endif
    \\#if COMBINE
    \\#rep i NV
    \\#if PEER
    \\  const vec4 o$i = mine[t * 512 + at + $i] + peer[t * 512 + at + $i];
    \\#else
    \\  const vec4 o$i = mine[t * 512 + at + $i];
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
    \\  res[b$s + $i] = r$s_$i;
    \\#endif
    \\#if COMBINE
    \\  const vec4 r$s_$i = res[b$s + $i] + o$i * w$s;
    \\  res[b$s + $i] = r$s_$i;
    \\#endif
    \\#if PLAIN
    \\  const vec4 r$s_$i = res[b$s + $i];
    \\#endif
    \\#end
    \\#if NORM
    \\  float e$s = 0.0;
    \\#rep i NV
    \\  e$s += dot(r$s_$i, r$s_$i);
    \\#end
    \\  const float k$s = inversesqrt(subgroupAdd(e$s) / 2048.0 + eps);
    \\#rep i NV
    \\  xn[(wid.x * 4 + $s) * 512 + at + $i] = r$s_$i * k$s * gamma[$s * 512 + at + $i];
    \\#end
    \\#endif
    \\#end
    \\}
;
