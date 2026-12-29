//! Bookkeeping for several token sequences and copies of recurrent state: which sequence and which saved state a new prompt
//! continues best. It moves no device memory; the caller carries out the returned plan.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Sequence = struct {
    /// Everything evaluated so far; its length is the next position.
    tokens: std.ArrayList(u32) = .empty,
    clock: u64 = 0,
    /// Being continued. Others may only copy what it holds.
    busy: bool = false,
};

/// A copy of the recurrent state after the first `len` tokens of a sequence, and maybe of the prediction there.
pub const Saved = struct { seq: usize, len: usize, clock: u64, logits: bool };

pub const Plan = struct {
    /// Tokens of the prompt that need no evaluation.
    len: usize,
    seq: usize,
    /// Copy the attention caches of this sequence to `seq` first.
    fork: ?usize = null,
    /// State to restore. Null if `len` is 0: start from an empty one.
    saved: ?usize = null,
};

pub const Cache = struct {
    sequences: []Sequence,
    saved: []?Saved,
    clock: u64 = 0,

    pub fn init(gpa: Allocator, sequences: usize, saved: usize) !Cache {
        const list = try gpa.alloc(Sequence, sequences);
        errdefer gpa.free(list);
        @memset(list, .{});
        const s = try gpa.alloc(?Saved, saved);
        @memset(s, null);
        return .{ .sequences = list, .saved = s };
    }

    pub fn deinit(c: *Cache, gpa: Allocator) void {
        for (c.sequences) |*s| s.tokens.deinit(gpa);
        gpa.free(c.sequences);
        gpa.free(c.saved);
        c.* = undefined;
    }

    fn tick(c: *Cache) u64 {
        c.clock += 1;
        return c.clock;
    }

    /// Forgets everything. No sequence may be busy.
    pub fn clear(c: *Cache) void {
        for (c.sequences) |*s| {
            s.tokens.clearRetainingCapacity();
            s.clock = 0;
        }
        @memset(c.saved, null);
    }

    /// The best start for `want`, leaving at least one token to evaluate unless the prediction after the last one is saved.
    /// A sequence that is busy, or would lose more than it shares while there is another, is left alone: `Plan.seq` is never
    /// busy. There must be such a sequence.
    pub fn find(c: *const Cache, want: []const u32) Plan {
        var best = Plan{ .len = 0, .seq = c.oldest(null).? };
        for (c.sequences, 0..) |q, i| {
            const have = q.tokens.items;
            const common = std.mem.findDiff(u32, have, want) orelse have.len;
            const other: ?usize = if (q.busy or have.len - common > common) c.oldest(i) else null;
            for (c.saved, 0..) |entry, j| if (entry) |s| {
                if (s.seq != i or s.len > @min(common, if (s.logits) want.len else want.len -| 1)) continue;
                // Among equals, continuing one in place saves a copy.
                if (s.len < best.len or (s.len == best.len and (best.fork == null or other != null))) continue;
                best = .{ .len = s.len, .seq = other orelse i, .fork = if (other != null) i else null, .saved = j };
            };
        }
        return best;
    }

    /// Makes the bookkeeping match an executed plan. Its sequence is busy from then on.
    pub fn apply(c: *Cache, gpa: Allocator, plan: Plan, want: []const u32) !void {
        const s = &c.sequences[plan.seq];
        if (plan.fork != null) {
            s.tokens.clearRetainingCapacity();
            try s.tokens.appendSlice(gpa, want[0..plan.len]);
        } else s.tokens.shrinkRetainingCapacity(plan.len);
        s.clock = c.tick();
        s.busy = true;
        if (plan.saved) |i| c.saved[i].?.clock = c.tick();
        for (c.saved) |*x| if (x.*) |v| if (v.seq == plan.seq and (plan.fork != null or v.len > plan.len)) {
            x.* = null;
        };
    }

    /// Where to save the state at the end of sequence `seq`. Null if there is nothing to do.
    pub fn slotToSave(c: *Cache, seq: usize) ?usize {
        const len = c.sequences[seq].tokens.items.len;
        if (c.saved.len == 0 or len == 0) return null;
        for (c.saved) |*entry| if (entry.*) |*s| if (s.seq == seq and s.len == len) {
            s.clock = c.tick();
            return null;
        };
        // Replace the state that saves the least: the tokens since the state before it in the same sequence, discounted
        // by the time since its last use.
        var pick: usize = 0;
        var least = std.math.inf(f64);
        for (c.saved, 0..) |entry, i| {
            const s = entry orelse return i;
            var before: usize = 0;
            for (c.saved) |other| if (other) |o| {
                if (o.seq == s.seq and o.len < s.len) before = @max(before, o.len);
            };
            const age: f64 = @floatFromInt(c.clock - s.clock);
            const worth = @as(f64, @floatFromInt(s.len - before)) / age; // infinite for the one just used
            if (worth < least) {
                least = worth;
                pick = i;
            }
        }
        return pick;
    }

    /// Empties a sequence.
    pub fn restart(c: *Cache, seq: usize) void {
        c.sequences[seq].tokens.clearRetainingCapacity();
        for (c.saved) |*x| if (x.*) |v| if (v.seq == seq) {
            x.* = null;
        };
    }

    pub fn noteSaved(c: *Cache, i: usize, seq: usize, logits: bool) void {
        c.saved[i] = .{ .seq = seq, .len = c.sequences[seq].tokens.items.len, .clock = c.tick(), .logits = logits };
    }

    /// The sequence that was started least recently, of those that are not busy.
    fn oldest(c: *const Cache, except: ?usize) ?usize {
        var pick: ?usize = null;
        for (c.sequences, 0..) |s, i| {
            if (i == except or s.busy) continue;
            if (pick == null or s.clock < c.sequences[pick.?].clock) pick = i;
        }
        return pick;
    }
};

/// Prompts that are evaluated up to each of some marks, where the state is saved.
const Sim = struct {
    c: Cache,
    fn begin(s: *Sim, want: []const u32, marks: []const usize) !Plan {
        const gpa = std.testing.allocator;
        const plan = s.c.find(want);
        try std.testing.expect(!s.c.sequences[plan.seq].busy);
        try s.c.apply(gpa, plan, want);
        const list = &s.c.sequences[plan.seq].tokens;
        for (marks) |m| if (m > list.items.len) {
            try list.appendSlice(gpa, want[list.items.len..m]);
            if (s.c.slotToSave(plan.seq)) |i| s.c.noteSaved(i, plan.seq, false);
        };
        return plan;
    }
    fn run(s: *Sim, want: []const u32, marks: []const usize) !Plan {
        const plan = try s.begin(want, marks);
        s.c.sequences[plan.seq].busy = false;
        return plan;
    }
};

test "alternating conversations keep their prefixes" {
    const t = std.testing;
    var s = Sim{ .c = try .init(t.allocator, 2, 4) };
    defer s.c.deinit(t.allocator);
    const a = [_]u32{ 1, 1, 1, 1, 2, 2, 2, 2, 3, 3 };
    const b = [_]u32{ 7, 7, 7, 7, 8, 8, 8, 8, 9, 9 };
    const first = try s.run(a[0..8], &.{ 4, 8 });
    try t.expectEqual(0, first.len);
    const second = try s.run(b[0..8], &.{ 4, 8 });
    try t.expectEqual(0, second.len);
    try t.expect(second.seq != first.seq);
    const again = try s.run(&a, &.{10});
    try t.expectEqual(8, again.len);
    try t.expectEqual(first.seq, again.seq);
    try t.expect(again.fork == null and again.saved != null);
    // The end is saved, but the same prompt again leaves a token to evaluate.
    const more = a ++ [_]u32{4};
    try t.expectEqual(10, s.c.find(&more).len);
    try t.expect(s.c.find(&a).len < a.len);
    // The other conversation is still there.
    try t.expect(s.c.find(&b).len >= 4);
}

test "a short shared prefix is forked" {
    const t = std.testing;
    var s = Sim{ .c = try .init(t.allocator, 3, 6) };
    defer s.c.deinit(t.allocator);
    const a = [_]u32{ 1, 1, 5, 5, 5, 5, 5, 5 };
    const b = [_]u32{ 1, 1, 6, 6, 6, 6, 6, 6 };
    const from = (try s.run(&a, &.{ 2, 8 })).seq;
    const p = try s.run(&b, &.{8});
    try t.expectEqual(2, p.len);
    try t.expectEqual(from, p.fork.?);
    try t.expect(p.seq != from);
    try t.expectEqualSlices(u32, &b, s.c.sequences[p.seq].tokens.items);
    try t.expectEqualSlices(u32, &a, s.c.sequences[from].tokens.items);
    // Most of the sequence is kept: continue in place.
    const c = [_]u32{ 1, 1, 6, 6, 6, 6, 6, 6, 9, 9 };
    try t.expectEqual(null, (try s.run(&c, &.{10})).fork);
}

test "busy sequences are copied, never continued or replaced" {
    const t = std.testing;
    var s = Sim{ .c = try .init(t.allocator, 3, 8) };
    defer s.c.deinit(t.allocator);
    const a = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const first = try s.begin(&a, &.{ 4, 6 });
    const same = try s.begin(&(a ++ .{7}), &.{7});
    try t.expectEqual(first.seq, same.fork.?);
    try t.expectEqual(6, same.len);
    // Only one is left, however long ago the others started.
    const third = try s.run(&.{ 8, 8 }, &.{2});
    const fourth = try s.run(&.{ 9, 9 }, &.{2});
    try t.expectEqual(third.seq, fourth.seq);
    try t.expect(third.seq != first.seq and third.seq != same.seq);
    try t.expectEqualSlices(u32, &a, s.c.sequences[first.seq].tokens.items);
    // Once it is no longer busy, the longest match is continued in place, even if another one is as long.
    s.c.sequences[same.seq].busy = false;
    const next = try s.run(&(a ++ .{ 7, 8 }), &.{8});
    try t.expectEqual(same.seq, next.seq);
    try t.expectEqual(null, next.fork);
}

test "a saved prediction completes a prompt" {
    const t = std.testing;
    var s = Sim{ .c = try .init(t.allocator, 2, 4) };
    defer s.c.deinit(t.allocator);
    const a = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const q = (try s.run(&a, &.{ 2, 4 })).seq;
    try s.c.sequences[q].tokens.appendSlice(t.allocator, a[4..]);
    s.c.noteSaved(s.c.slotToSave(q).?, q, true);
    // Both at the end of the sequence and after more tokens.
    for (0..2) |_| {
        const p = s.c.find(&a);
        try t.expectEqual(a.len, p.len);
        try t.expect(s.c.saved[p.saved.?].?.logits);
        try s.c.sequences[q].tokens.append(t.allocator, 9);
    }
    // The state at 4 has no prediction.
    try t.expectEqual(2, s.c.find(a[0..4]).len);
}

test "saving replaces the least useful state" {
    const t = std.testing;
    const gpa = t.allocator;
    var s = Sim{ .c = try .init(gpa, 2, 3) };
    defer s.c.deinit(gpa);
    var a: [200]u32 = @splat(1);
    var b: [200]u32 = @splat(2);
    a[198] = 3;
    // The state at 110 is close to the one at 100, so it goes before older ones.
    _ = try s.run(&a, &.{ 100, 110 });
    _ = try s.run(&b, &.{ 90, 180 });
    try t.expectEqual(100, s.c.find(&a).len);
    try t.expectEqual(90, s.c.find(b[0..150]).len);
    s.c.clear();
    try t.expectEqual(0, s.c.find(&a).len);
}
