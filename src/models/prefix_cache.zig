//! Bookkeeping for several token sequences that share one live recurrent state: which sequence and which saved state a
//! new prompt continues best. It moves no device memory; the caller carries out the returned plan.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Sequence = struct {
    /// Everything evaluated so far; its length is the next position.
    tokens: std.ArrayList(u32) = .empty,
    clock: u64 = 0,
};

/// A copy of the recurrent state after the first `len` tokens of a sequence, and maybe of the prediction there.
pub const Saved = struct { seq: usize, len: usize, clock: u64, logits: bool };

pub const Plan = struct {
    /// Tokens of the prompt that need no evaluation.
    len: usize,
    seq: usize,
    /// Copy the attention caches of this sequence to `seq` first.
    fork: ?usize = null,
    /// State to restore; null keeps the live state, or clears it if `len` is 0.
    saved: ?usize = null,
};

pub const Cache = struct {
    sequences: []Sequence,
    saved: []?Saved,
    current: usize = 0,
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

    pub fn tokens(c: *const Cache) *std.ArrayList(u32) {
        return &c.sequences[c.current].tokens;
    }

    fn tick(c: *Cache) u64 {
        c.clock += 1;
        return c.clock;
    }

    /// Forgets everything.
    pub fn clear(c: *Cache) void {
        for (c.sequences) |*s| {
            s.tokens.clearRetainingCapacity();
            s.clock = 0;
        }
        @memset(c.saved, null);
    }

    /// The best start for `want`, leaving at least one token to evaluate unless the prediction after the last one is saved.
    /// `live`: the live state belongs to the end of the current sequence. A sequence that would lose more than it shares is left alone if there is another.
    pub fn find(c: *const Cache, want: []const u32, live: bool) Plan {
        var best = Plan{ .len = 0, .seq = c.oldest(null) };
        var shared: usize = 0;
        for (0..c.sequences.len) |k| {
            const i = (c.current + k) % c.sequences.len; // the current sequence wins ties
            const have = c.sequences[i].tokens.items;
            const common = std.mem.findDiff(u32, have, want) orelse have.len;
            if (live and i == c.current and common == have.len and common < want.len and common > best.len) {
                best = .{ .len = common, .seq = i };
                shared = common;
                continue;
            }
            for (c.saved, 0..) |entry, j| if (entry) |s| {
                if (s.seq == i and s.len > best.len and s.len <= @min(common, if (s.logits) want.len else want.len -| 1)) {
                    best = .{ .len = s.len, .seq = i, .saved = j };
                    shared = common;
                }
            };
        }
        if (best.len > 0 and c.sequences.len > 1 and c.sequences[best.seq].tokens.items.len - shared > shared) {
            best.fork = best.seq;
            best.seq = c.oldest(best.seq);
        }
        return best;
    }

    /// Makes the bookkeeping match an executed plan.
    pub fn apply(c: *Cache, gpa: Allocator, plan: Plan, want: []const u32) !void {
        const s = &c.sequences[plan.seq];
        if (plan.fork != null) {
            s.tokens.clearRetainingCapacity();
            try s.tokens.appendSlice(gpa, want[0..plan.len]);
        } else s.tokens.shrinkRetainingCapacity(plan.len);
        s.clock = c.tick();
        if (plan.saved) |i| c.saved[i].?.clock = c.tick();
        c.current = plan.seq;
        for (c.saved) |*x| if (x.*) |v| if (v.seq == plan.seq and (plan.fork != null or v.len > plan.len)) {
            x.* = null;
        };
    }

    /// Where to save the state at the end of the current sequence. Null if there is nothing to do.
    pub fn slotToSave(c: *Cache) ?usize {
        const len = c.tokens().items.len;
        if (c.saved.len == 0 or len == 0) return null;
        for (c.saved) |*entry| if (entry.*) |*s| if (s.seq == c.current and s.len == len) {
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

    /// Protects a saved state from the next save.
    pub fn touch(c: *Cache, i: usize) void {
        c.saved[i].?.clock = c.tick();
    }

    pub fn noteSaved(c: *Cache, i: usize, logits: bool) void {
        c.saved[i] = .{ .seq = c.current, .len = c.tokens().items.len, .clock = c.tick(), .logits = logits };
    }

    fn oldest(c: *const Cache, except: ?usize) usize {
        var pick: ?usize = null;
        for (c.sequences, 0..) |s, i| {
            if (i == except) continue;
            if (pick == null or s.clock < c.sequences[pick.?].clock) pick = i;
        }
        return pick.?;
    }
};

const Sim = struct {
    c: Cache,
    fn run(s: *Sim, want: []const u32, marks: []const usize) !Plan {
        const gpa = std.testing.allocator;
        const plan = s.c.find(want, true);
        try s.c.apply(gpa, plan, want);
        for (marks) |m| if (m > s.c.tokens().items.len) {
            try s.c.tokens().appendSlice(gpa, want[s.c.tokens().items.len..m]);
            if (s.c.slotToSave()) |i| s.c.noteSaved(i, false);
        };
        return plan;
    }
};

test "alternating conversations keep their prefixes" {
    const t = std.testing;
    var s = Sim{ .c = try .init(t.allocator, 2, 4) };
    defer s.c.deinit(t.allocator);
    const a = [_]u32{ 1, 1, 1, 1, 2, 2, 2, 2, 3, 3 };
    const b = [_]u32{ 7, 7, 7, 7, 8, 8, 8, 8, 9, 9 };
    try t.expectEqual(0, (try s.run(a[0..8], &.{ 4, 8 })).len);
    const first = s.c.current;
    try t.expectEqual(0, (try s.run(b[0..8], &.{ 4, 8 })).len);
    try t.expect(s.c.current != first);
    const again = try s.run(&a, &.{10});
    try t.expectEqual(8, again.len);
    try t.expectEqual(first, again.seq);
    try t.expect(again.fork == null and again.saved != null);
    // The live state continues without a restore.
    const more = a ++ [_]u32{4};
    try t.expectEqual(Plan{ .len = 10, .seq = first }, s.c.find(&more, true));
    try t.expect(s.c.find(&more, false).saved != null);
    // The same prompt again leaves a token to evaluate.
    try t.expect(s.c.find(&a, true).len < a.len);
    // The other conversation is still there.
    try t.expect(s.c.find(&b, true).len >= 4);
}

test "a short shared prefix is forked" {
    const t = std.testing;
    var s = Sim{ .c = try .init(t.allocator, 3, 6) };
    defer s.c.deinit(t.allocator);
    const a = [_]u32{ 1, 1, 5, 5, 5, 5, 5, 5 };
    const b = [_]u32{ 1, 1, 6, 6, 6, 6, 6, 6 };
    _ = try s.run(&a, &.{ 2, 8 });
    const from = s.c.current;
    const p = try s.run(&b, &.{8});
    try t.expectEqual(2, p.len);
    try t.expectEqual(from, p.fork.?);
    try t.expect(p.seq != from);
    try t.expectEqualSlices(u32, &b, s.c.tokens().items);
    try t.expectEqualSlices(u32, &a, s.c.sequences[from].tokens.items);
    // Most of the sequence is kept: continue in place.
    const c = [_]u32{ 1, 1, 6, 6, 6, 6, 6, 6, 9, 9 };
    try t.expectEqual(null, (try s.run(&c, &.{10})).fork);
}

test "a saved prediction completes a prompt" {
    const t = std.testing;
    var s = Sim{ .c = try .init(t.allocator, 2, 4) };
    defer s.c.deinit(t.allocator);
    const a = [_]u32{ 1, 2, 3, 4, 5, 6 };
    _ = try s.run(&a, &.{ 2, 4 });
    try s.c.tokens().appendSlice(t.allocator, a[4..]);
    s.c.noteSaved(s.c.slotToSave().?, true);
    // Both while the live state is there and after more tokens.
    for (0..2) |_| {
        const p = s.c.find(&a, true);
        try t.expectEqual(a.len, p.len);
        try t.expect(s.c.saved[p.saved.?].?.logits);
        try s.c.tokens().append(t.allocator, 9);
    }
    // The state at 4 has no prediction.
    try t.expectEqual(2, s.c.find(a[0..4], true).len);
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
    try t.expectEqual(100, s.c.find(&a, true).len);
    try t.expectEqual(90, s.c.find(b[0..150], true).len);
    s.c.clear();
    try t.expectEqual(0, s.c.find(&a, true).len);
}
