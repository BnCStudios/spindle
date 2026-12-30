//! What each token of a batch belongs to. A batch consists of runs of consecutive tokens, each run from one sequence, so
//! that several sequences can share the weights that a batch loads.
//!
//! Shaders read this table as `prm`, eight words per token.
const std = @import("std");

pub const NONE = std.math.maxInt(u32);

pub const Row = extern struct {
    /// Position in its sequence.
    pos: u32,
    /// Row of the attention caches where its sequence begins, a multiple of 4.
    cache: u32 = 0,
    /// Version of the recurrent state to go on from, at the start of a run. `NONE`: that of the token before.
    load: u32 = NONE,
    /// Version that receives the state after this token. Batches that do not keep every state use only that of the last one.
    store: u32 = 0,
    /// Index in the batch of the first token of its run.
    first: u32 = 0,
    /// Row of the raw index keys where those of its sequence begin.
    tail: u32 = 0,
    /// Row of the saved residual streams that belong to the token before, at the start of a run.
    before: u32 = NONE,
    unused: u32 = 0,
};

/// A single run from position `pos` on that keeps all its state in version 0.
pub fn run(rows: []Row, pos: usize) void {
    for (rows, 0..) |*r, i| r.* = .{ .pos = @intCast(pos + i) };
    rows[0].load = 0;
    rows[0].before = 0;
}

test "the shaders' layout" {
    try std.testing.expectEqual(32, @sizeOf(Row));
    var rows: [3]Row = undefined;
    run(&rows, 5);
    try std.testing.expectEqual(Row{ .pos = 7 }, rows[2]);
    try std.testing.expectEqual(Row{ .pos = 5, .load = 0, .before = 0 }, rows[0]);
}

/// Copies the residual streams of tokens `t0..` to the rows that `Row.store` names. Workgroups: (part, token).
pub const keep =
    \\local 64;
    \\push { uint t0; };
    \\buffer(0) readonly vec4 res[];
    \\buffer(1) vec4 kept[];
    \\buffer(2) readonly uint prm[];
    \\void main() {
    \\  const uint t = t0 + wid.y;
    \\  const uint to = prm[t * 8 + 3] * 2048;
    \\#rep i 4
    \\  const uint a$i = (wid.x * 4 + $i) * 64 + lidx;
    \\  kept[to + a$i] = res[t * 2048 + a$i];
    \\#end
    \\}
;
pub const KEEP_GROUPS = 8;

pub const EmitPush = extern struct { t0: u32, half: u32, lead: u32, me: u32 };

/// Writes one GPU's `half` logits of tokens `t0..` to the rows that `Row.store` names. The first `lead` of them precede
/// all the others of both GPUs. Workgroups: (part, token).
pub const emit =
    \\local 64;
    \\push { uint t0, half_, lead, me; };
    \\buffer(0) readonly vec4 v[];
    \\buffer(1) vec4 o[];
    \\buffer(2) readonly uint prm[];
    \\void main() {
    \\  const uint i = gid.x;
    \\  const uint n = half_ / 4;
    \\  if (i < n) {
    \\    const uint to = prm[(t0 + wid.y) * 8 + 3] * (2 * n) + i;
    \\    o[to + (i * 4 < lead ? me * lead / 4 : lead / 4 + me * (n - lead / 4))] = v[wid.y * n + i];
    \\  }
    \\}
;
