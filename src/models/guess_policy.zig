//! Decides how many guessed tokens are worth evaluating together with the next certain one.
//!
//! A batch of `n` tokens takes `batch[n]` milliseconds and another step of the draft block `draft`, both measured on the
//! machine. Time spent on a guess is lost to the tokens it could have produced otherwise, so a guess is worth its place
//! if its chance of being right exceeds its time multiplied by the present rate of tokens. How often guesses are right is
//! learned while decoding. Whatever is decided here changes the speed only, never the tokens.
const std = @import("std");

/// `MAX` is the largest batch, including the certain token.
pub fn Policy(comptime MAX: usize) type {
    return struct {
        /// Milliseconds of a batch of `n` tokens (index 0 is unused).
        batch: [MAX + 1]f32,
        draft: f32,
        /// Discounted tokens and milliseconds of the last batches.
        tokens: f32,
        ms: f32,
        /// By stated probability: discounted guesses of the draft block, and those that were right.
        made: [BINS]f32 = @splat(PRIOR),
        right: [BINS]f32 = blk: {
            var x: [BINS]f32 = undefined;
            // The middle of each bin.
            for (&x, 0..) |*r, i| r.* = (1 - 0.75 / @as(f32, 1 << i)) * PRIOR;
            break :blk x;
        },
        /// Usual chance that the draft block's next guess is right if those before it are.
        next: f32 = 0.85,
        /// The same for tokens taken from repeated text.
        repeated: f32 = 0.9,

        const Self = @This();
        const BINS = 8;
        /// Guesses that the draft block's own probabilities count for.
        const PRIOR = 16;

        pub fn init(batch: [MAX + 1]f32, draft: f32) Self {
            return .{ .batch = batch, .draft = draft, .tokens = 64, .ms = 32 * batch[2] };
        }

        /// Each bin covers half of the remaining doubt: up to 1/2, 3/4, 7/8 and so on.
        fn bin(p: f32) usize {
            var i: usize = 0;
            var doubt = 1 - p;
            while (i < BINS - 1 and doubt <= 0.5) : (i += 1) doubt *= 2;
            return i;
        }

        /// Tokens that would be produced in the time that guess `n` (from 1) adds to the batch.
        fn price(s: *const Self, n: usize) f32 {
            return s.tokens / s.ms * (s.batch[n + 1] - s.batch[n]);
        }

        /// Chance that a guess with this stated probability is right.
        pub fn chance(s: *Self, p: f32) f32 {
            const c = s.right[bin(p)] / s.made[bin(p)];
            s.next += (c - s.next) / 32;
            return c;
        }

        /// Whether to ask the draft block for another guess after `n`, which are all right with probability `sure`.
        pub fn goOn(s: *const Self, n: usize, sure: f32) bool {
            return s.prospect(n, sure) > 0;
        }

        /// Whether guess `n` (from 1), already made and right with probability `sure`, belongs in the batch.
        pub fn keep(s: *const Self, n: usize, sure: f32) bool {
            return sure - s.price(n) + s.prospect(n, sure) > 0;
        }

        /// Expected gain in tokens of the best number of further draft steps.
        fn prospect(s: *const Self, n: usize, sure: f32) f32 {
            var best: f32 = 0;
            var gain: f32 = 0;
            var p = sure;
            for (n + 1..MAX) |i| {
                p *= s.next;
                gain += p - s.price(i) - s.tokens / s.ms * s.draft;
                best = @max(best, gain);
            }
            return best;
        }

        /// How many of `found` tokens from repeated text to try.
        pub fn repeat(s: *const Self, found: usize) usize {
            var best: f32 = 0;
            var n: usize = 0;
            var gain: f32 = 0;
            var p: f32 = 1;
            const most: usize = @min(found, MAX - 1);
            for (1..most + 1) |i| {
                p *= s.repeated;
                gain += p - s.price(i);
                if (gain > best) {
                    best = gain;
                    n = i;
                }
            }
            return n;
        }

        fn note(s: *Self, produced: usize, ms: f32) void {
            const w = 1.0 - 1.0 / 64.0;
            s.tokens = s.tokens * w + @as(f32, @floatFromInt(produced));
            s.ms = s.ms * w + ms;
        }

        /// The first `right` guesses of the draft block, with these stated probabilities, were right and the next one,
        /// if any, was wrong. The block took `steps` steps.
        pub fn learnDraft(s: *Self, stated: []const f32, right: usize, steps: usize) void {
            s.note(1 + right, s.batch[1 + stated.len] + @as(f32, @floatFromInt(steps)) * s.draft);
            for (stated[0..@min(stated.len, right + 1)], 0..) |p, i| {
                const b = bin(p);
                s.made[b] += 1;
                if (i < right) s.right[b] += 1;
                if (s.made[b] > 4 * PRIOR) {
                    s.made[b] /= 2;
                    s.right[b] /= 2;
                }
            }
        }

        /// The same for `n` tokens from repeated text.
        pub fn learnRepeat(s: *Self, n: usize, right: usize) void {
            s.note(1 + right, s.batch[1 + n]);
            for (0..@min(n, right + 1)) |i| s.repeated += (@as(f32, if (i < right) 1 else 0) - s.repeated) / 16;
        }
    };
}

test "guesses have to pay for their time" {
    const t = std.testing;
    // Each token adds a tenth of the time of the first, but the fifth as much as three others.
    var p = Policy(8).init(.{ 0, 10, 11, 12, 13, 17, 18, 19, 20 }, 1);
    try t.expect(p.goOn(0, 1) and p.keep(1, 0.6) and !p.keep(1, 0.05) and !p.goOn(1, 0.1));
    // Whether the step to a fifth token pays depends on the chances of those after it.
    try t.expect(p.keep(4, 0.95) and !p.keep(4, 0.4) and p.keep(5, 0.4));
    try t.expectEqual(7, p.repeat(7));
    try t.expectEqual(3, p.repeat(3));
    try t.expectEqual(0, p.repeat(0));
    // On a machine where every token takes as long as the first, unlikely guesses do not pay.
    var slow = Policy(8).init(.{ 0, 10, 20, 30, 40, 50, 60, 70, 80 }, 1);
    try t.expect(!slow.goOn(0, 0.9));
    try t.expect(!slow.keep(1, 0.5));
}

test "chances are learned from results" {
    const t = std.testing;
    var p = Policy(8).init(.{ 0, 10, 11, 12, 13, 17, 18, 19, 20 }, 1);
    try t.expectApproxEqAbs(0.25, p.chance(0.3), 1e-6);
    try t.expectApproxEqAbs(0.625, p.chance(0.5), 1e-6);
    try t.expect(p.chance(0.95) < p.chance(0.99) and p.chance(0.999) == p.chance(1));
    // These guesses are right much more often than stated, those much less.
    for (0..400) |_| p.learnDraft(&.{ 0.3, 0.8 }, 1, 2);
    try t.expect(p.chance(0.3) > 0.9 and p.chance(0.8) < 0.1 and p.chance(1) > 0.9);
    for (0..100) |_| p.learnRepeat(7, 0);
    try t.expectEqual(0, p.repeat(7));
    for (0..100) |_| p.learnRepeat(1, 1);
    try t.expectEqual(7, p.repeat(7));
    for ([_]f32{ -1, 0, 0.999, 1, 2 }) |x| try t.expect(std.math.isFinite(p.chance(x)));
}
