//! Token selection from logits: top-k, top-p, min-p, then temperature, as in common inference servers.
const std = @import("std");

pub const Options = struct {
    /// 0 selects the most likely token.
    temperature: f32 = 1,
    top_k: u32 = 20,
    top_p: f32 = 0.95,
    min_p: f32 = 0,
    seed: ?u64 = null,
};

pub const Candidate = struct { id: u32, logit: f32, p: f32 = 0 };
pub const MAX_CANDIDATES = 256;

pub const Sampler = struct {
    o: Options,
    prng: std.Random.DefaultPrng,

    pub fn init(o: Options, entropy: u64) Sampler {
        return .{ .o = o, .prng = .init(o.seed orelse entropy) };
    }

    pub fn next(self: *Sampler, logits: []const f32) !u32 {
        if (self.o.temperature <= 0 or self.o.top_k == 1) return (try best(logits)).id;
        var buf: [MAX_CANDIDATES]Candidate = undefined;
        const k: usize = if (self.o.top_k == 0) MAX_CANDIDATES else @min(self.o.top_k, MAX_CANDIDATES);
        var c = top(logits, buf[0..k]);
        if (c.len == 0) return error.NonFiniteLogits;
        normalise(c, 1);
        var sum: f32 = 0;
        var keep: usize = 0;
        while (keep < c.len) {
            if (keep > 0 and (sum >= self.o.top_p or c[keep].p < self.o.min_p * c[0].p)) break;
            sum += c[keep].p;
            keep += 1;
        }
        c = c[0..keep];
        normalise(c, self.o.temperature);
        var u = self.prng.random().float(f32);
        for (c) |x| {
            u -= x.p;
            if (u < 0) return x.id;
        }
        return c[c.len - 1].id;
    }
};

/// Vocabularies are large and most values are far below the best ones, so whole runs are compared at once.
const RUN = 64;
const Run = @Vector(RUN, f32);

/// The highest logit, the first one of equals.
pub fn best(logits: []const f32) !Candidate {
    if (logits.len == 0) return error.NonFiniteLogits;
    var out: Candidate = .{ .id = 0, .logit = logits[0] };
    var at: usize = 0;
    while (at < logits.len) : (at += RUN) {
        const run = logits[at..@min(at + RUN, logits.len)];
        if (run.len == RUN) {
            const v: Run = run[0..RUN].*;
            // False for NaN too.
            if (@reduce(.And, v <= @as(Run, @splat(out.logit)))) continue;
        }
        for (run, at..) |v, i| {
            if (std.math.isNan(v)) return error.NonFiniteLogits;
            if (v > out.logit) out = .{ .id = @intCast(i), .logit = v };
        }
    }
    return out;
}

/// The highest logits in descending order (ties by ID), at most `buf.len`. NaN is never selected.
pub fn top(logits: []const f32, buf: []Candidate) []Candidate {
    var n: usize = 0;
    var floor = -std.math.inf(f32);
    var at: usize = 0;
    while (at < logits.len) : (at += RUN) {
        const run = logits[at..@min(at + RUN, logits.len)];
        if (run.len == RUN) {
            const v: Run = run[0..RUN].*;
            if (!@reduce(.Or, v > @as(Run, @splat(floor)))) continue;
        }
        for (run, at..) |v, i| {
            if (!(v > floor)) continue;
            var j = if (n < buf.len) n else n - 1;
            while (j > 0 and buf[j - 1].logit < v) : (j -= 1) buf[j] = buf[j - 1];
            buf[j] = .{ .id = @intCast(i), .logit = v };
            if (n < buf.len) n += 1;
            if (n == buf.len) floor = buf[n - 1].logit;
        }
    }
    return buf[0..n];
}

fn normalise(c: []Candidate, temperature: f32) void {
    var sum: f32 = 0;
    for (c) |*x| {
        x.p = @exp((x.logit - c[0].logit) / temperature);
        sum += x.p;
    }
    for (c) |*x| x.p /= sum;
}

/// Natural log probability of `id` under the full distribution.
pub fn logProb(logits: []const f32, id: u32) f32 {
    var hi = -std.math.inf(f32);
    for (logits) |v| hi = @max(hi, v);
    var sum: f64 = 0;
    for (logits) |v| sum += @exp(@as(f64, v - hi));
    return @floatCast(@as(f64, logits[id] - hi) - @log(sum));
}

test "sampler truncation and determinism" {
    const t = std.testing;
    const logits = [_]f32{ 0, 3, 1, 2.9, -5 };
    var buf: [3]Candidate = undefined;
    const c = top(&logits, &buf);
    try t.expectEqual(3, c.len);
    try t.expectEqual(1, c[0].id);
    try t.expectEqual(3, c[1].id);
    try t.expectEqual(2, c[2].id);
    var greedy = Sampler.init(.{ .temperature = 0 }, 1);
    try t.expectEqual(1, try greedy.next(&logits));
    var a = Sampler.init(.{ .top_p = 0.9, .seed = 7 }, 1);
    var b = Sampler.init(.{ .top_p = 0.9, .seed = 7 }, 2);
    var counts: [5]u32 = @splat(0);
    for (0..2000) |_| {
        const x = try a.next(&logits);
        try t.expectEqual(x, try b.next(&logits));
        counts[x] += 1;
    }
    try t.expectEqual(0, counts[0] + counts[2] + counts[4]);
    try t.expect(counts[1] > 950 and counts[1] < 1150);
    try t.expectApproxEqAbs(@as(f32, -0.75), logProb(&logits, 1), 0.02);
    try t.expectError(error.NonFiniteLogits, best(&.{ 1, std.math.nan(f32) }));
}

test "long runs of logits are searched like single ones" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(3);
    var logits: [5 * RUN + 7]f32 = undefined;
    for (0..200) |_| {
        // Few distinct values, so that there are ties.
        for (&logits) |*v| v.* = @floatFromInt(prng.random().uintLessThan(u32, 40));
        var first: usize = 0;
        for (logits, 0..) |v, i| if (v > logits[first]) {
            first = i;
        };
        try t.expectEqual(first, (try best(&logits)).id);
        var buf: [9]Candidate = undefined;
        for (top(&logits, &buf), 0..) |c, k| {
            var before: usize = 0;
            for (logits, 0..) |v, i| before += @intFromBool(v > c.logit or (v == c.logit and i < c.id));
            try t.expectEqual(k, before);
        }
        logits[prng.random().uintLessThan(usize, logits.len)] = std.math.nan(f32);
        try t.expectError(error.NonFiniteLogits, best(&logits));
    }
}
