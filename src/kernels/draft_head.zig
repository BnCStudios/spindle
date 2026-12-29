//! Ends of a next-token draft block: its input from the previous token's residual streams and the current token's
//! embedding, and the most likely token of its output.
pub const InputPush = extern struct { eps: f32, t0: u32 = 0 };
pub const PickPush = extern struct { rows: u32 };
pub const PICK = 16;

/// One workgroup per token `t`, from `t0` on. RMS-normalises the embedding (2048 values) and the residual of the token before (all
/// 8192 values together). That residual is `res[t-1]`, at the start of a run the row of `hid` that `prm` names (see
/// `batch_rows`).
/// `nw` holds the gammas `[embedding | residual]`.
pub const input =
    \\local SG;
    \\push { float eps; uint t0; };
    \\buffer(0) readonly vec4 emb[];
    \\buffer(1) readonly vec4 hid[];
    \\buffer(2) readonly vec4 res[];
    \\buffer(3) readonly vec4 nw[];
    \\buffer(4) readonly uint prm[];
    \\buffer(5) vec4 en[];
    \\buffer(6) vec4 hn[];
    \\void main() {
    \\  const uint t = t0 + wid.x;
    \\  const uint at = sg_lid;
    \\  float ee = 0.0;
    \\#rep i NV
    \\  const vec4 e$i = emb[t * 512 + at + $i * SG];
    \\  ee += dot(e$i, e$i);
    \\#end
    \\  ee = inversesqrt(subgroupAdd(ee) / 2048.0 + eps);
    \\#rep i NV
    \\  en[t * 512 + at + $i * SG] = e$i * ee * nw[at + $i * SG];
    \\#end
    \\  float hh = 0.0;
    \\#rep s 4
    \\#rep i NV
    \\  const uint a$s_$i = $s * 512 + at + $i * SG;
    \\  vec4 h$s_$i = vec4(0.0);
    \\#end
    \\#end
    \\  const uint before = prm[t * 8 + 6];
    \\  if (before != 0xffffffff) {
    \\#rep s 4
    \\#rep i NV
    \\    h$s_$i = hid[before * 2048 + a$s_$i];
    \\#end
    \\#end
    \\  } else {
    \\#rep s 4
    \\#rep i NV
    \\    h$s_$i = res[(t - 1) * 2048 + a$s_$i];
    \\#end
    \\#end
    \\  }
    \\#rep s 4
    \\#rep i NV
    \\  hh += dot(h$s_$i, h$s_$i);
    \\#end
    \\#end
    \\  hh = inversesqrt(subgroupAdd(hh) / 8192.0 + eps);
    \\#rep s 4
    \\#rep i NV
    \\  hn[t * 2048 + a$s_$i] = h$s_$i * hh * nw[512 + a$s_$i];
    \\#end
    \\#end
    \\}
;

/// `o = [highest logit, its row, sum of exp(logit - highest)]` over the `rows` rows (a multiple of 256) of each token, whose
/// results are `PICK` words apart. One workgroup per token.
pub const pick =
    \\local SG;
    \\push { uint rows; };
    \\buffer(0) readonly vec4 v[];
    \\buffer(1) uint o[];
    \\void main() {
    \\  const uint from = wid.x * (rows / 4);
    \\  float top = -1e30;
    \\  uint row = 0xffffffff;
    \\  for (uint i = sg_lid; i < rows / 4; i += SG) {
    \\    const vec4 x = v[from + i];
    \\#rep j 4
    \\    if (x[$j] > top) { top = x[$j]; row = i * 4 + $j; }
    \\#end
    \\  }
    \\  const float best = subgroupMax(top);
    \\  row = subgroupMin(top == best ? row : 0xffffffff);
    \\  float sum = 0.0;
    \\  for (uint i = sg_lid; i < rows / 4; i += SG) { sum += dot(exp(v[from + i] - vec4(best)), vec4(1.0)); }
    \\  sum = subgroupAdd(sum);
    \\  if (sg_lid == 0) {
    \\    o[wid.x * 16] = floatBitsToUint(best);
    \\    o[wid.x * 16 + 1] = row;
    \\    o[wid.x * 16 + 2] = floatBitsToUint(sum);
    \\  }
    \\}
;
