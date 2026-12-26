const std = @import("std");

/// Compare finite vectors elementwise. Return the largest absolute error for diagnostics.
pub fn compare(actual: []const f32, expected: []const f32, atol: f32, rtol: f32) !f32 {
    if (actual.len == 0 or actual.len != expected.len) return error.InvalidLength;
    if (!std.math.isFinite(atol) or !std.math.isFinite(rtol) or atol < 0 or rtol < 0) return error.InvalidTolerance;
    var largest: f32 = 0;
    for (actual, expected) |a, e| {
        if (!std.math.isFinite(a) or !std.math.isFinite(e)) return error.NonFinite;
        const delta = @abs(a - e);
        if (!std.math.isFinite(delta) or delta > atol + rtol * @abs(e)) return error.Mismatch;
        if (delta > largest) largest = delta;
    }
    return largest;
}

/// Validate the entire distribution, including suppressed control tokens.
pub fn bestLogit(logits: []const f32, eligible: usize) !u32 {
    if (eligible == 0 or eligible > logits.len) return error.InvalidLength;
    var best: usize = 0;
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogit;
        if (i < eligible and v > logits[best]) best = i;
    }
    return @intCast(best);
}

test "comparison rejects invalid slices and non-finite values on either side" {
    try std.testing.expectError(error.InvalidLength, compare(&.{}, &.{}, 0, 0));
    try std.testing.expectError(error.InvalidLength, compare(&.{1}, &.{ 1, 2 }, 0, 0));
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        try std.testing.expectError(error.NonFinite, compare(&.{ 1, bad }, &.{ 1, 2 }, 1, 1));
        try std.testing.expectError(error.NonFinite, compare(&.{ 1, 2 }, &.{ 1, bad }, 1, 1));
    }
}

test "greedy selection checks even suppressed logits and accepts all finite negatives" {
    try std.testing.expectEqual(1, try bestLogit(&.{ -3e35, -2e35, 0 }, 2));
    try std.testing.expectError(error.NonFiniteLogit, bestLogit(&.{ 1, std.math.nan(f32) }, 2));
    try std.testing.expectError(error.NonFiniteLogit, bestLogit(&.{ 1, std.math.inf(f32) }, 1));
    try std.testing.expectError(error.Mismatch, compare(&.{1.5}, &.{1}, 0.1, 0.1));
    _ = try compare(&.{1.125}, &.{1}, 0, 0.125);
}
