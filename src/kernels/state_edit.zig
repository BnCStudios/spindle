//! Adds a learned edit to one version of the recurrent state (see `models/state_adapter.zig`), for one share of the heads.
//!
//! `at` has the first vector of each edited block's matrices in `st`. `d` is laid out like those matrices,
//! `[value head][value][key]`, and `g` is `[value head][key]`. Workgroups: (columns, layer).
pub const Push = extern struct {
    /// Strength times the adapter's scale.
    s: f32,
};

/// Heads of 128 keys in vectors of 4, and 64 of these per workgroup.
pub fn groups(key_heads: u32) u32 {
    return key_heads * 2 * 32 / 64;
}

/// A lane owns four keys of a head. Without gains the sum is rounded like that of a CPU.
pub const source =
    \\local 64;
    \\push { float s; };
    \\buffer(0) vec4 st[];
    \\buffer(1) readonly uint at[];
    \\buffer(2) readonly vec4 d[];
    \\#if GAINS
    \\buffer(3) readonly vec4 g[];
    \\#endif
    \\void main() {
    \\  const uint c = gid.x;
    \\  const uint column = c / 32 * 4096 + c % 32;
    \\  const uint to = at[wid.y] + column;
    \\  const uint from = wid.y * (HK * 8192) + column;
    \\#if GAINS
    \\  vec4 sum = vec4(0.0);
    \\  for (uint v = 0; v < 128; v++) {
    \\    const vec4 x = st[to + v * 32];
    \\    sum += x * x;
    \\  }
    \\  const vec4 f = g[wid.y * (HK * 64) + c] / sqrt(sum / 128.0 + vec4(1e-12));
    \\#endif
    \\  for (uint v = 0; v < 128; v++) {
    \\    const vec4 x = st[to + v * 32];
    \\#if GAINS
    \\    st[to + v * 32] = x + s * (d[from + v * 32] + f * x);
    \\#else
    \\    exact st[to + v * 32] = x + s * d[from + v * 32];
    \\#endif
    \\  }
    \\}
;
