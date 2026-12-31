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
    /// An edit of the state after some of the tokens went into everything since, which only this text may use.
    edited: bool = false,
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
            s.edited = false;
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
        s.edited = false;
        if (plan.saved) |i| c.saved[i].?.clock = c.tick();
        for (c.saved) |*x| if (x.*) |v| if (v.seq == plan.seq and (plan.fork != null or v.len > plan.len)) {
            x.* = null;
        };
    }

    /// Where to save the state at the end of sequence `seq`. Null if there is nothing to do.
    pub fn slotToSave(c: *Cache, seq: usize) ?usize {
        const len = c.sequences[seq].tokens.items.len;
        if (c.saved.len == 0 or len == 0 or c.sequences[seq].edited) return null;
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
        c.sequences[seq].edited = false;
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

/// Evaluation of one prompt, in batches with fixed ends, and the places where its state is saved on the way. Prompts that
/// arrive meanwhile and begin the same way can ask for one more, and go on from there instead of evaluating it again.
pub const Prefill = struct {
    want: []const u32 = &.{},
    /// Start of the first batch.
    from: usize = 0,
    /// Tokens evaluated once the present batch has finished.
    at: usize = 0,
    batch: usize = 1,
    /// Batches end here and the state is saved, in ascending order. The last one is the end of the prompt.
    stops: [4]usize = undefined,
    n: usize = 0,
    /// Batches are divided here for others.
    cuts: [CUTS]usize = @splat(0),

    pub const CUTS = 4;
    /// A shorter shared prefix is cheaper to evaluate again than to split off.
    pub const LEAST = 64;
    /// Both parts of a divided batch have at least this many tokens. All batches from this size on use the same kernels, so
    /// asking for a state does not change the result of the prompt that supplies it.
    pub const ALIKE = 96;

    /// `at` tokens need no evaluation. `marks` are positions, ascending, where other prompts are likely to go on differently.
    pub fn init(want: []const u32, at: usize, marks: []const usize, batch: usize) Prefill {
        var p = Prefill{ .want = want, .from = at, .at = at, .batch = batch };
        var last = at;
        for (marks[0..@min(marks.len, 2)]) |m| if (m > last + LEAST and m + LEAST < want.len) {
            p.stop(m);
            last = m;
        };
        // Another prompt may differ near its end only, and batches end here anyway.
        const whole = (want.len - last -| 1) / batch * batch;
        if (whole > 0) p.stop(last + whole);
        if (want.len > last) p.stop(want.len);
        return p;
    }

    fn stop(p: *Prefill, at: usize) void {
        p.stops[p.n] = at;
        p.n += 1;
    }

    /// Where the batch that starts at `at` ends.
    pub fn end(p: *const Prefill, at: usize) usize {
        var base = p.from;
        var to = p.want.len;
        for (p.stops[0..p.n]) |s| if (s <= at) {
            base = s;
        } else {
            to = s;
            break;
        };
        to = @min(to, base + ((at - base) / p.batch + 1) * p.batch);
        for (p.cuts) |c| if (c > at) {
            to = @min(to, c);
        };
        return to;
    }

    /// Whether the state after `at` tokens has to be saved.
    pub fn saves(p: *const Prefill, at: usize) bool {
        return std.mem.indexOfScalar(usize, p.stops[0..p.n], at) != null or p.asked(at);
    }

    /// Whether another prompt asked for that state.
    pub fn asked(p: *const Prefill, at: usize) bool {
        return at > 0 and std.mem.indexOfScalar(usize, &p.cuts, at) != null;
    }

    /// The longest beginning of `other` whose state is still to come. Null if there is none.
    pub fn offer(p: *const Prefill, other: []const u32) ?usize {
        if (p.n == 0) return null;
        const common = std.mem.findDiff(u32, p.want, other) orelse other.len;
        // Only the end of the same prompt comes with a prediction, so otherwise a token must be left.
        const most = if (common == p.want.len and common == other.len) common else @min(common, other.len -| 1);
        if (most < p.at) return null;
        var a = p.at;
        while (a < most) {
            const b = p.end(a);
            if (b > most) return if (most >= a + ALIKE and b >= a + 2 * ALIKE) @min(most, b - ALIKE) else a;
            a = b;
        }
        return a;
    }

    /// Asks for the state after `at` tokens, a result of `offer`. False if too many others were asked for.
    pub fn ask(p: *Prefill, at: usize) bool {
        if (p.saves(at)) return true;
        for (&p.cuts) |*c| if (c.* < p.at or c.* == 0) {
            c.* = at;
            return true;
        };
        return false;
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
        // As the engine does: the copy keeps its own state.
        if (plan.fork != null) if (s.c.slotToSave(plan.seq)) |i| s.c.noteSaved(i, plan.seq, false);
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

test "states after an edit are never saved or reused" {
    const t = std.testing;
    var s = Sim{ .c = try .init(t.allocator, 2, 6) };
    defer s.c.deinit(t.allocator);
    const a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const p = try s.begin(a[0..4], &.{4});
    const q = &s.c.sequences[p.seq];
    q.edited = true;
    try t.expectEqual(null, s.c.slotToSave(p.seq));
    try q.tokens.appendSlice(t.allocator, a[4..7]);
    try t.expectEqual(null, s.c.slotToSave(p.seq));
    q.busy = false;
    // The text goes on with what the edited state produced, but only the prompt can be reused.
    const next = try s.run(&a, &.{8});
    try t.expectEqual(4, next.len);
    try t.expectEqual(p.seq, next.seq);
    try t.expect(!q.edited);
    try t.expectEqual(8, s.c.find(&(a ++ .{9})).len);
}

test "forks of one prefix are separate" {
    const t = std.testing;
    const gpa = t.allocator;
    var s = Sim{ .c = try .init(gpa, 4, 12) };
    defer s.c.deinit(gpa);
    const prefix: [40]u32 = @splat(5);
    var plans: [4]Plan = undefined;
    var wants: [4][42]u32 = undefined;
    for (&plans, &wants, 0..) |*p, *w, i| {
        w.* = prefix ++ [_]u32{ @intCast(i), @intCast(i) };
        p.* = try s.begin(w, &.{ 40, 42 });
        for (plans[0..i]) |o| try t.expect(o.seq != p.seq);
        try t.expectEqual(if (i == 0) 0 else prefix.len, p.len);
        try t.expectEqual(i > 0, p.fork != null);
    }
    // An edit of one does not reach the others, nor does its text.
    s.c.sequences[plans[1].seq].edited = true;
    try s.c.sequences[plans[1].seq].tokens.append(gpa, 77);
    for ([_]usize{ 0, 2, 3 }) |i| {
        try t.expect(!s.c.sequences[plans[i].seq].edited);
        try t.expectEqualSlices(u32, &wants[i], s.c.sequences[plans[i].seq].tokens.items);
    }
    // Restarting the source leaves the forks their states.
    s.c.restart(plans[0].seq);
    for (s.c.sequences) |*q| q.busy = false;
    try t.expectEqual(prefix.len, s.c.find(&(prefix ++ [_]u32{99})).len);
    for (1..4) |i| try t.expectEqual(plans[i].seq, s.c.find(&(wants[i] ++ .{1})).seq);
}

test "batches of a prompt end at its marks and are counted from there" {
    const t = std.testing;
    const want: [3000]u32 = @splat(1);
    const p = Prefill.init(&want, 10, &.{ 500, 520 }, 1024);
    var at: usize = 10;
    for ([_]usize{ 500, 1524, 2548, 3000 }, [_]bool{ true, false, true, true }) |e, save| {
        at = p.end(at);
        try t.expectEqual(e, at);
        try t.expectEqual(save, p.saves(at));
    }
    // Marks close to the start, to each other or to the end are not worth it.
    try t.expectEqual(1, Prefill.init(want[0..300], 0, &.{ 60, 250 }, 1024).n);
    // A prompt that is there already.
    const done = Prefill.init(&want, want.len, &.{ 0, 0 }, 1024);
    try t.expectEqual(0, done.n);
}

test "a prompt that is being evaluated offers states to others" {
    const t = std.testing;
    var a: [3000]u32 = @splat(1);
    var b = a;
    b[1500] = 2;
    var p = Prefill.init(&a, 0, &.{}, 1024);
    p.at = p.end(0);
    try t.expectEqual(1024, p.at);
    // In the middle of the second batch, which gets divided.
    try t.expectEqual(1500, p.offer(&b).?);
    try t.expect(p.ask(1500));
    try t.expectEqual(1500, p.end(1024));
    try t.expect(p.saves(1500));
    // The other batches stay as they were, and so does the offer.
    try t.expectEqual(2048, p.end(1500));
    try t.expectEqual(3000, p.end(2048));
    try t.expectEqual(1500, p.offer(&b).?);
    p.at = 1500;
    try t.expectEqual(1500, p.offer(&b).?);
    p.at = 2048;
    try t.expectEqual(null, p.offer(&b));
    // The same prompt waits for the end, a shorter one leaves a token to evaluate and a longer one goes on.
    try t.expectEqual(3000, p.offer(&a).?);
    try t.expectEqual(2499, p.offer(a[0..2500]).?);
    try t.expectEqual(3000, p.offer(&(a ++ .{1})).?);
    // Too close to the start or the end of a batch.
    b[1500] = 1;
    b[2048 + 50] = 2;
    try t.expectEqual(2048, p.offer(&b).?);
    b[2048 + 50] = 1;
    b[2990] = 2;
    try t.expectEqual(3000 - Prefill.ALIKE, p.offer(&b).?);
    try t.expectEqual(null, (Prefill{}).offer(&b));
}

test "no division leaves a small batch, and every offer is kept" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    const a: [5000]u32 = @splat(1);
    for (0..500) |_| {
        const len = r.intRangeAtMost(usize, 1, a.len);
        const marks = [_]usize{ r.uintAtMost(usize, len), len };
        const plain = Prefill.init(a[0..len], 0, &marks, 1024);
        var p = plain;
        p.at = p.end(0);
        var wanted: [3]usize = @splat(0);
        for (&wanted) |*w| {
            var b = a;
            b[r.uintLessThan(usize, len)] = 2;
            const q = p.offer(&b) orelse continue;
            try t.expect(q >= p.at and p.ask(q));
            try t.expectEqual(q, p.offer(&b).?);
            w.* = q;
        }
        var at = p.at;
        var ends = plain.end(0);
        while (true) {
            for (&wanted) |*w| if (w.* == at) {
                try t.expect(p.saves(at));
                w.* = 0;
            };
            if (at == len) break;
            const next = p.end(at);
            // Every batch of the plain evaluation ends here too.
            if (at == ends) ends = plain.end(at);
            try t.expect(next > at and next <= ends);
            if (next < ends or p.asked(at)) try t.expect(next - at >= @min(Prefill.ALIKE, ends - at));
            at = next;
        }
        try t.expectEqual([3]usize{ 0, 0, 0 }, wanted);
    }
}
