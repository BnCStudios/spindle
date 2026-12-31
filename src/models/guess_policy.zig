//! Decides how many guessed tokens are worth evaluating together with the next certain one.
//!
//! A batch of `n` tokens takes `batch[n]` milliseconds and another step of the draft block `draft`, both measured on the
//! machine. Time spent on a guess is lost to the tokens it could have produced otherwise, so a guess is worth its place
//! if its chance of being right exceeds its time multiplied by the present rate of tokens. How often guesses are right is
//! learned while decoding. Whatever is decided here changes the speed only, never the tokens.
//!
//! Several texts can share a batch and the steps of the draft block. The rate of tokens is then that of all of them.
const std = @import("std");

/// `MAX` is the largest batch, including the certain tokens, and `TEXTS` the most texts that share one.
pub fn Policy(comptime MAX: usize, comptime TEXTS: usize) type {
    return struct {
        /// Milliseconds of a batch of `n` tokens (index 0 is unused).
        batch: [MAX + 1]f32,
        /// Milliseconds of a step of the draft block for `n` texts (index 0 is unused).
        draft: [TEXTS + 1]f32,
        /// By number of texts: discounted tokens and milliseconds of the last batches.
        pace: [TEXTS + 1]Pace,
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
        const Pace = struct {
            tokens: f32,
            ms: f32,
            fn rate(p: Pace) f32 {
                return p.tokens / p.ms;
            }
        };
        const BINS = 8;
        /// Guesses that the draft block's own probabilities count for.
        const PRIOR = 16;

        pub fn init(batch: [MAX + 1]f32, draft: [TEXTS + 1]f32) Self {
            var s = Self{ .batch = batch, .draft = draft, .pace = undefined };
            // At first, assume one right guess per text and batch.
            for (&s.pace, 0..) |*p, texts| {
                const rows = @min(MAX, @max(@as(usize, 2), 2 * @as(usize, texts)));
                p.* = .{ .tokens = 64, .ms = 64 * batch[rows] / @as(f32, @floatFromInt(rows)) };
            }
            return s;
        }

        /// Each bin covers half of the remaining doubt: up to 1/2, 3/4, 7/8 and so on.
        fn bin(p: f32) usize {
            var i: usize = 0;
            var doubt = 1 - p;
            while (i < BINS - 1 and doubt <= 0.5) : (i += 1) doubt *= 2;
            return i;
        }

        /// Tokens that would be produced in the time that `more` tokens add to a batch of `n`.
        fn price(s: *const Self, texts: usize, n: usize, more: usize) f32 {
            return s.pace[texts].rate() * (s.batch[n + more] - s.batch[n]);
        }

        /// Chance that a guess with this stated probability is right.
        pub fn chance(s: *Self, p: f32) f32 {
            const c = s.right[bin(p)] / s.made[bin(p)];
            s.next += (c - s.next) / 32;
            return c;
        }

        /// Of the texts whose guesses so far are all right with the probabilities `sure`, in falling order: how many to ask the
        /// draft block for another guess for, and the expected gain in tokens. The batch has `n` tokens and takes `limit`.
        pub fn draftFor(s: *const Self, texts: usize, n: usize, limit: usize, sure: []const f32) struct { n: usize = 0, gain: f32 = 0 } {
            var best: @typeInfo(@TypeOf(draftFor)).@"fn".return_type.? = .{};
            var sum: f32 = 0;
            for (sure, 1..) |x, k| {
                sum += x;
                // With that many texts, some number of steps is best.
                var made: f32 = 0;
                var p = sum;
                var steps: usize = 1;
                while (n + k * steps <= limit) : (steps += 1) {
                    p *= s.next;
                    made += p;
                    const gain = made - s.price(texts, n, k * steps) - s.pace[texts].rate() * s.draft[k] * @as(f32, @floatFromInt(steps));
                    if (gain > best.gain) best = .{ .n = k, .gain = gain };
                }
            }
            return best;
        }

        /// How many of some guesses for different texts belong in the batch, if they are right with the probabilities `sure`, in
        /// falling order.
        pub fn keep(s: *const Self, texts: usize, n: usize, limit: usize, sure: []const f32) usize {
            var best: f32 = 0;
            var take: usize = 0;
            var sum: f32 = 0;
            for (sure[0..@min(sure.len, limit -| n)], 1..) |x, k| {
                sum += x;
                const gain = sum - s.price(texts, n, k) + s.draftFor(texts, n + k, limit, sure[0..k]).gain;
                if (gain > best) {
                    best = gain;
                    take = k;
                }
            }
            return take;
        }

        /// How many of `found` tokens from repeated text to add to a batch of `n`.
        pub fn repeat(s: *const Self, texts: usize, n: usize, limit: usize, found: usize) usize {
            var best: f32 = 0;
            var take: usize = 0;
            var sum: f32 = 0;
            var p: f32 = 1;
            for (1..@min(found, limit -| n) + 1) |k| {
                p *= s.repeated;
                sum += p;
                const gain = sum - s.price(texts, n, k);
                if (gain > best) {
                    best = gain;
                    take = k;
                }
            }
            return take;
        }

        /// One text got `produced` tokens from a batch that took `ms` for each of its texts.
        fn note(s: *Self, texts: usize, produced: usize, ms: f32) void {
            const w = 1.0 - 1.0 / 64.0;
            const p = &s.pace[texts];
            p.tokens = p.tokens * w + @as(f32, @floatFromInt(produced));
            p.ms = p.ms * w + ms;
        }

        /// What a batch of `n` tokens took for each of its texts, together with draft steps that took `drafts`.
        pub fn cost(s: *const Self, texts: usize, n: usize, drafts: f32) f32 {
            return (s.batch[n] + drafts) / @as(f32, @floatFromInt(texts));
        }

        /// The first `right` guesses of the draft block for one text, with these stated probabilities, were right and the
        /// next one, if any, was wrong. `ms` is this text's `cost`.
        pub fn learnDraft(s: *Self, texts: usize, ms: f32, stated: []const f32, right: usize) void {
            s.note(texts, 1 + right, ms);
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
        pub fn learnRepeat(s: *Self, texts: usize, ms: f32, n: usize, right: usize) void {
            s.note(texts, 1 + right, ms);
            for (0..@min(n, right + 1)) |i| s.repeated += (@as(f32, if (i < right) 1 else 0) - s.repeated) / 16;
        }
    };
}

/// Fills in the times of batch sizes between two measured ones, `ms[from]` and `ms[to]`.
pub fn interpolate(ms: []f32, from: usize, to: usize) void {
    for (from + 1..to) |n| {
        const part = @as(f32, @floatFromInt(n - from)) / @as(f32, @floatFromInt(to - from));
        ms[n] = ms[from] + part * (ms[to] - ms[from]);
    }
}

const Test = Policy(8, 4);
const GENTLE = [9]f32{ 0, 10, 11, 12, 13, 17, 18, 19, 20 };
const DRAFT = [5]f32{ 0, 1, 1.2, 1.4, 1.6 };

test "guesses have to pay for their time" {
    const t = std.testing;
    // Each token adds a tenth of the time of the first, but the fifth as much as three others.
    const p = Test.init(GENTLE, DRAFT);
    try t.expectEqual(1, p.draftFor(1, 1, 8, &.{1}).n);
    try t.expectEqual(0, p.draftFor(1, 2, 8, &.{0.1}).n);
    try t.expectEqual(1, p.keep(1, 1, 8, &.{0.6}));
    try t.expectEqual(0, p.keep(1, 1, 8, &.{0.05}));
    // Whether the step to a fifth token pays depends on the chances of those after it.
    try t.expectEqual(1, p.keep(1, 4, 8, &.{0.95}));
    try t.expectEqual(0, p.keep(1, 4, 8, &.{0.4}));
    try t.expectEqual(1, p.keep(1, 5, 8, &.{0.4}));
    try t.expectEqual(7, p.repeat(1, 1, 8, 7));
    try t.expectEqual(3, p.repeat(1, 1, 8, 3));
    try t.expectEqual(0, p.repeat(1, 1, 8, 0));
    // On a machine where every token takes as long as the first, unlikely guesses do not pay.
    const slow = Test.init(.{ 0, 10, 20, 30, 40, 50, 60, 70, 80 }, DRAFT);
    try t.expectEqual(0, slow.draftFor(1, 1, 8, &.{0.9}).n);
    try t.expectEqual(0, slow.keep(1, 1, 8, &.{0.5}));
}

test "texts share the time of a batch" {
    const t = std.testing;
    var p = Test.init(GENTLE, DRAFT);
    // One such guess is not worth the step to a fifth token, but four are.
    try t.expectEqual(0, p.keep(4, 4, 5, &.{0.9}));
    try t.expectEqual(4, p.keep(4, 4, 8, &.{ 0.9, 0.9, 0.9, 0.9 }));
    try t.expectEqual(3, p.keep(4, 4, 8, &.{ 0.9, 0.9, 0.9, 0.1 }));
    p.next = 0.95;
    try t.expectEqual(4, p.draftFor(4, 4, 8, &.{ 1, 1, 1, 1 }).n);
    try t.expectEqual(0, p.draftFor(4, 4, 8, &.{1}).n);
    // There is no room beyond the limit.
    try t.expectEqual(1, p.repeat(3, 3, 4, 7));
    try t.expectEqual(0, p.repeat(4, 4, 4, 7));
    try t.expectEqual(0, p.keep(1, 5, 5, &.{1}));
    try t.expectEqual(0, p.draftFor(1, 5, 5, &.{1}).n);
    try t.expectEqual(5, p.cost(4, 5, 3));
}

test "chances are learned from results" {
    const t = std.testing;
    var p = Test.init(GENTLE, DRAFT);
    try t.expectApproxEqAbs(0.25, p.chance(0.3), 1e-6);
    try t.expectApproxEqAbs(0.625, p.chance(0.5), 1e-6);
    try t.expect(p.chance(0.95) < p.chance(0.99) and p.chance(0.999) == p.chance(1));
    // These guesses are right much more often than stated, those much less.
    for (0..400) |_| p.learnDraft(1, p.cost(1, 3, 2), &.{ 0.3, 0.8 }, 1);
    try t.expect(p.chance(0.3) > 0.9 and p.chance(0.8) < 0.1 and p.chance(1) > 0.9);
    for (0..100) |_| p.learnRepeat(1, p.cost(1, 8, 0), 7, 0);
    try t.expectEqual(0, p.repeat(1, 1, 8, 7));
    for (0..100) |_| p.learnRepeat(1, p.cost(1, 2, 0), 1, 1);
    try t.expectEqual(7, p.repeat(1, 1, 8, 7));
    for ([_]f32{ -1, 0, 0.999, 1, 2 }) |x| try t.expect(std.math.isFinite(p.chance(x)));
}

test "long runs of repeated text fill wide batches only while they pay" {
    const t = std.testing;
    const Wide = Policy(32, 4);
    var batch: [33]f32 = undefined;
    batch[0] = 0;
    batch[1] = 10;
    batch[8] = 13.5;
    batch[32] = 25.5;
    interpolate(&batch, 1, 8);
    interpolate(&batch, 8, 32);
    try t.expectApproxEqAbs(12, batch[5], 1e-5);
    try t.expectApproxEqAbs(19.5, batch[20], 1e-5);
    var p = Wide.init(batch, DRAFT);
    // Text that has not proven to repeat is not worth the widest batch.
    const first = p.repeat(1, 1, 32, 31);
    try t.expect(first > 7 and first < 31);
    for (0..8) |_| p.learnRepeat(1, p.cost(1, 32, 0), 31, 31);
    try t.expectEqual(31, p.repeat(1, 1, 32, 31));
    // Matches and room bound it.
    try t.expectEqual(12, p.repeat(1, 1, 32, 12));
    try t.expectEqual(23, p.repeat(1, 1, 24, 31));
    try t.expectEqual(28, p.repeat(4, 4, 32, 31));
    // After wrong guesses, bursts get shorter.
    for (0..4) |_| p.learnRepeat(1, p.cost(1, 32, 0), 31, 0);
    try t.expect(p.repeat(1, 1, 32, 31) < 31);
    for (0..100) |_| p.learnRepeat(1, p.cost(1, 32, 0), 31, 0);
    try t.expectEqual(0, p.repeat(1, 1, 32, 31));
    // Where tokens beyond the eighth are expensive, for example because their experts come over PCIe, it stays at eight.
    var steep = batch;
    for (steep[9..], 1..) |*x, i| x.* = 40 + 10 * @as(f32, @floatFromInt(i));
    var q = Wide.init(steep, DRAFT);
    for (0..8) |_| q.learnRepeat(1, q.cost(1, 8, 0), 7, 7);
    try t.expectEqual(7, q.repeat(1, 1, 32, 31));
}
