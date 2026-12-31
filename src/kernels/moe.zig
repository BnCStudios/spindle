//! Expert routing: top-8 selection, grouping of a token batch by expert, and the weighted sum of expert outputs.
pub const EXPERTS = 256;
pub const USED = 8;
/// Row stride of the router product: 256 expert logits, then the shared expert's gate logit.
pub const LOGITS = 260;
/// Words before the work items in the plan buffer: two indirect dispatches of four words.
pub const PLAN_HEAD = 8;

pub const TopKPush = extern struct { cap: u32 };
pub const PlanPush = extern struct { in_groups: u32, out_groups: u32 };

/// One workgroup per token. Weights are the softmax probabilities renormalised over the selection. With `LISTS`, slot
/// `8t+rank` is appended to its expert's list; the order inside a list does not affect any result. Without, slot
/// `8t+rank` of `list` names the expert. With `PROFILE`, that is the place of the expert's weights (`slot`) instead of the
/// expert itself, and `uses` counts how often each expert is selected. Selection, ranks and weights do not depend on places.
pub const topk =
    \\local SG;
    \\push { uint cap; };
    \\buffer(0) readonly float logit[];
    \\buffer(1) uint list[];
    \\buffer(2) float wt[];
    \\buffer(3) uint count[];
    \\#if PROFILE
    \\buffer(4) readonly uint slot[];
    \\buffer(5) uint uses[];
    \\#endif
    \\void main() {
    \\  const uint t = wid.x;
    \\#rep i NE
    \\  const uint e$i = sg_lid * NE + $i;
    \\  float v$i = logit[t * 260 + e$i];
    \\#end
    \\#rep r 8
    \\  float b$r = -1e30;
    \\  uint q$r = 65535;
    \\#rep i NE
    \\  if (v$i > b$r) { b$r = v$i; q$r = e$i; }
    \\#end
    \\  const float m$r = subgroupMax(b$r);
    \\  const uint x$r = subgroupMin(b$r == m$r ? q$r : 65535);
    \\#rep i NE
    \\  if (e$i == x$r) { v$i = -1e30; }
    \\#end
    \\#end
    \\  if (sg_lid == 0) {
    \\    float sum = 0.0;
    \\#rep r 8
    \\    const float p$r = exp(m$r - m0);
    \\    sum += p$r;
    \\#end
    \\#rep r 8
    \\    wt[t * 8 + $r] = p$r / sum;
    \\#if PROFILE
    \\    const uint used$r = atomicAdd(uses[x$r], 1);
    \\    const uint s$r = slot[x$r];
    \\#else
    \\    const uint s$r = x$r;
    \\#endif
    \\#if LISTS
    \\    const uint at$r = atomicAdd(count[s$r], 1);
    \\    list[s$r * cap + at$r] = t * 8 + $r;
    \\#else
    \\    list[t * 8 + $r] = s$r;
    \\#endif
    \\#end
    \\  }
    \\}
;

/// Turns the per-expert counts into work items `expert | first_group << 8 | tokens << 24` and clears the counts.
pub const plan =
    \\local SG;
    \\push { uint in_groups, out_groups; };
    \\buffer(0) uint count[];
    \\buffer(1) uint grp[];
    \\void main() {
    \\  uint mine = 0;
    \\#rep i NE
    \\  const uint e$i = sg_lid * NE + $i;
    \\  const uint n$i = count[e$i];
    \\  mine += (n$i + K - 1) / K;
    \\  count[e$i] = 0;
    \\#end
    \\  const uint total = subgroupAdd(mine);
    \\  uint at = 8 + subgroupExclusiveAdd(mine);
    \\#rep i NE
    \\  for (uint j$i = 0; j$i * K < n$i; j$i++) {
    \\    grp[at] = e$i | (j$i << 8) | (min(K, n$i - j$i * K) << 24);
    \\    at += 1;
    \\  }
    \\#end
    \\  if (sg_lid == 0) {
    \\    grp[0] = in_groups; grp[1] = total; grp[2] = 1;
    \\    grp[4] = out_groups; grp[5] = total; grp[6] = 1;
    \\  }
    \\}
;

/// `y[t] = sum_r wt[t,r] * expert_out[t,r] + sigmoid(shared_logit[t]) * shared_out[t]`, `PARTS` workgroups per token.
pub const mix =
    \\local SG;
    \\buffer(0) readonly float logit[];
    \\buffer(1) readonly float wt[];
    \\buffer(2) readonly vec4 o[];
    \\buffer(3) readonly vec4 sh[];
    \\buffer(4) vec4 y[];
    \\void main() {
    \\  const uint t = wid.x;
    \\  const float g = 1.0 / (1.0 + exp(-logit[t * 260 + 256]));
    \\#rep r 8
    \\  const float w$r = wt[t * 8 + $r];
    \\#end
    \\#rep i NVP
    \\  const uint d$i = sg_lid + ($i + wid.y * NVP) * SG;
    \\  vec4 a$i = g * sh[t * 512 + d$i];
    \\#rep r 8
    \\  a$i += w$r * o[(t * 8 + $r) * 512 + d$i];
    \\#end
    \\  y[t * 512 + d$i] = a$i;
    \\#end
    \\}
;
