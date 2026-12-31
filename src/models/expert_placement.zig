//! Bounded, allocation-free placement of uniformly sized routed experts.
//!
//! Counts rank experts globally by descending usage, then layer and expert index.
//! Device budgets must already exclude shared weights and runtime workspace.
//! Equal expert sizes let the planner minimize spill by filling whole slots.
//! Bandwidth weights divide resident experts proportionally, rounded toward the
//! preferred GPU and clamped to both capacities to avoid unnecessary spill. The
//! preferred GPU has higher bandwidth, then more whole slots, then lower ordinal.
//! It receives the hottest experts. The weights estimate relative bandwidth.
//! The caller handles memory transfers and routing based on the residency map.
const std = @import("std");

/// Bounds every full-table operation. Sort scratch holds u16 layer-major indexes,
/// at most 128 KiB, separate from the input counts and returned placement map.
pub const max_total_experts = 65_536;

pub const Placement = enum {
    gpu0,
    gpu1,
    host_pinned,
};

pub const DeviceBudget = struct {
    device_budget_bytes: u64,
    bandwidth_weight: u32 = 1,
};

pub const Config = struct {
    /// All routed experts covered by this plan have this resident byte size.
    expert_bytes: u64,
    gpu0: DeviceBudget,
    /// Null selects single-GPU partial-VRAM placement.
    gpu1: ?DeviceBudget = null,
};

pub const PlanError = error{ InvalidExpertSize, InvalidBandwidthWeight };
pub const HistogramError = error{ InvalidLayer, InvalidExpert, TooManyExpertIds, InvalidDecay, InvalidSnapshot };

fn checkDimensions(comptime layers: usize, comptime experts: usize) void {
    if (layers == 0 or experts == 0) @compileError("expert histogram dimensions must be positive");
    if (layers > max_total_experts or experts > max_total_experts / layers)
        @compileError("expert histogram exceeds max_total_experts");
}

pub fn Plan(comptime layers: usize, comptime experts: usize) type {
    comptime checkDimensions(layers, experts);
    return struct {
        placements: [layers][experts]Placement,
        device_experts: [2]usize = .{ 0, 0 },
        device_used_bytes: [2]u64 = .{ 0, 0 },
        host_experts: usize = 0,
    };
}

/// Produces a complete residency map without allocating. For a dual-GPU plan,
/// the preferred device receives ceil(resident * weight / total_weight) experts,
/// clamped to its capacity and the minimum needed to avoid spilling from the other
/// device. Hottest ranks go there first, then the other device, then host memory.
/// Caller input counts remain unchanged. Runtime is O(N log N), sort scratch is
/// exactly 2*N bytes, and N is bounded by max_total_experts at compile time.
pub fn plan(
    comptime layers: usize,
    comptime experts: usize,
    counts: *const [layers][experts]u64,
    config: Config,
) PlanError!Plan(layers, experts) {
    comptime checkDimensions(layers, experts);
    if (config.expert_bytes == 0) return error.InvalidExpertSize;
    if (config.gpu0.bandwidth_weight == 0) return error.InvalidBandwidthWeight;
    if (config.gpu1) |gpu1| {
        if (gpu1.bandwidth_weight == 0) return error.InvalidBandwidthWeight;
    }

    const total = layers * experts;
    const Ranking = struct {
        fn before(context: *const [layers][experts]u64, a: u16, b: u16) bool {
            const a_index: usize = a;
            const b_index: usize = b;
            const a_count = context[a_index / experts][a_index % experts];
            const b_count = context[b_index / experts][b_index % experts];
            return a_count > b_count or (a_count == b_count and a < b);
        }
    };
    var ranked: [total]u16 = undefined;
    for (&ranked, 0..) |*index, ordinal| index.* = @intCast(ordinal);
    std.sort.heap(u16, &ranked, counts, Ranking.before);

    const capacity: [2]u64 = .{
        config.gpu0.device_budget_bytes / config.expert_bytes,
        if (config.gpu1) |gpu1| gpu1.device_budget_bytes / config.expert_bytes else 0,
    };
    const slots: [2]usize = .{
        @intCast(@min(capacity[0], total)),
        @intCast(@min(capacity[1], total)),
    };
    var first: usize = 0;
    if (config.gpu1) |gpu1| {
        if (gpu1.bandwidth_weight > config.gpu0.bandwidth_weight or
            (gpu1.bandwidth_weight == config.gpu0.bandwidth_weight and capacity[1] > capacity[0]))
        {
            first = 1;
        }
    }
    const second = 1 - first;
    const resident = @min(total, slots[0] + slots[1]);
    const weights: [2]u64 = .{
        config.gpu0.bandwidth_weight,
        if (config.gpu1) |gpu1| gpu1.bandwidth_weight else 0,
    };
    // Widen before adding weights or multiplying by the bounded resident count.
    // The weighted product is below 2^48 and the weight sum is below 2^33.
    const total_weight = weights[0] + weights[1];
    const ideal_first: usize = @intCast((@as(u64, resident) * weights[first] + total_weight - 1) / total_weight);
    const first_limit = @min(slots[first], @max(ideal_first, resident -| slots[second]));
    var result: Plan(layers, experts) = .{ .placements = undefined, .host_experts = total - resident };
    result.device_experts[first] = first_limit;
    result.device_experts[second] = resident - first_limit;
    for (result.device_experts, 0..) |n, gpu| result.device_used_bytes[gpu] = n * config.expert_bytes;

    const devices = [2]Placement{ .gpu0, .gpu1 };
    for (ranked, 0..) |expert, rank| {
        const index: usize = expert;
        result.placements[index / experts][index % experts] = if (rank < first_limit)
            devices[first]
        else if (rank < resident)
            devices[second]
        else
            .host_pinned;
    }
    return result;
}

/// Storage is fixed at compile time. Callers must serialize concurrent updates.
pub fn Histogram(comptime layers: usize, comptime experts: usize) type {
    comptime checkDimensions(layers, experts);
    return struct {
        const Self = @This();
        const magic = "EXPHIST1";

        /// An 8-byte magic/version and two u32 dimensions (layers, experts)
        /// precede the layer-major u64 counts. All integers are little-endian.
        pub const snapshot_size = 16 + layers * experts * @sizeOf(u64);

        counts: [layers][experts]u64 = std.mem.zeroes([layers][experts]u64),

        /// A routed token can select at most `experts` IDs. Duplicate IDs count
        /// as separate activations. Validate the whole record before changing
        /// any counter. Saturation avoids wrapping hot experts back to zero.
        pub fn record(self: *Self, layer: usize, expert_ids: []const u32) HistogramError!void {
            if (layer >= layers) return error.InvalidLayer;
            if (expert_ids.len > experts) return error.TooManyExpertIds;
            for (expert_ids) |expert| {
                if (expert >= experts) return error.InvalidExpert;
            }
            for (expert_ids) |expert| self.counts[layer][expert] +|= 1;
        }

        pub fn reset(self: *Self) void {
            self.* = .{};
        }

        /// Integer discount with floor rounding, including zero to clear counts.
        /// A u128 intermediate avoids overflow even for saturated counters.
        pub fn decay(self: *Self, numerator: u32, denominator: u32) HistogramError!void {
            if (denominator == 0 or numerator > denominator) return error.InvalidDecay;
            for (&self.counts) |*layer| {
                for (layer) |*count| count.* = @intCast(@as(u128, count.*) * numerator / denominator);
            }
        }

        pub fn exportSnapshot(self: *const Self, out: *[snapshot_size]u8) void {
            @memcpy(out[0..8], magic);
            std.mem.writeInt(u32, out[8..12], @intCast(layers), .little);
            std.mem.writeInt(u32, out[12..16], @intCast(experts), .little);
            for (self.counts, 0..) |layer, layer_index| {
                for (layer, 0..) |count, expert| {
                    const offset = 16 + (layer_index * experts + expert) * @sizeOf(u64);
                    std.mem.writeInt(u64, out[offset..][0..8], count, .little);
                }
            }
        }

        /// Wrong length, version, or shape leaves the histogram unchanged.
        pub fn importSnapshot(self: *Self, bytes: []const u8) HistogramError!void {
            if (bytes.len != snapshot_size) return error.InvalidSnapshot;
            if (!std.mem.eql(u8, bytes[0..8], magic)) return error.InvalidSnapshot;
            if (std.mem.readInt(u32, bytes[8..12], .little) != layers or
                std.mem.readInt(u32, bytes[12..16], .little) != experts) return error.InvalidSnapshot;
            for (&self.counts, 0..) |*layer, layer_index| {
                for (layer, 0..) |*count, expert| {
                    const offset = 16 + (layer_index * experts + expert) * @sizeOf(u64);
                    count.* = std.mem.readInt(u64, bytes[offset..][0..8], .little);
                }
            }
        }

        pub fn placement(self: *const Self, config: Config) PlanError!Plan(layers, experts) {
            return plan(layers, experts, &self.counts, config);
        }
    };
}

test "all experts fit on a single GPU" {
    const counts = [2][3]u64{ .{ 2, 5, 1 }, .{ 9, 0, 3 } };
    const result = try plan(2, 3, &counts, .{ .expert_bytes = 10, .gpu0 = .{ .device_budget_bytes = 100 } });
    for (result.placements) |layer| for (layer) |placement| try std.testing.expectEqual(Placement.gpu0, placement);
    try std.testing.expectEqual([2]usize{ 6, 0 }, result.device_experts);
    try std.testing.expectEqual([2]u64{ 60, 0 }, result.device_used_bytes);
    try std.testing.expectEqual(@as(usize, 0), result.host_experts);
}

test "partial VRAM pins hottest experts across all layers" {
    const counts = [2][3]u64{ .{ 2, 50, 1 }, .{ 90, 0, 3 } };
    const result = try plan(2, 3, &counts, .{ .expert_bytes = 10, .gpu0 = .{ .device_budget_bytes = 29 } });
    try std.testing.expectEqual([2][3]Placement{ .{ .host_pinned, .gpu0, .host_pinned }, .{ .gpu0, .host_pinned, .host_pinned } }, result.placements);
    try std.testing.expectEqual(@as(usize, 4), result.host_experts);
    try std.testing.expectEqual(@as(u64, 20), result.device_used_bytes[0]);
}

test "asymmetric GPUs prioritize bandwidth and use both budgets" {
    const counts = [1][6]u64{.{ 5, 30, 10, 20, 40, 1 }};
    const result = try plan(1, 6, &counts, .{
        .expert_bytes = 10,
        .gpu0 = .{ .device_budget_bytes = 20, .bandwidth_weight = 16 },
        .gpu1 = .{ .device_budget_bytes = 30, .bandwidth_weight = 4 },
    });
    try std.testing.expectEqual([6]Placement{ .gpu1, .gpu0, .gpu1, .gpu1, .gpu0, .host_pinned }, result.placements[0]);
    try std.testing.expectEqual([2]usize{ 2, 3 }, result.device_experts);
    try std.testing.expectEqual(@as(usize, 1), result.host_experts);
}

test "gpu1 can be faster and equal bandwidth prefers roomier GPU" {
    const counts = [1][4]u64{.{ 40, 30, 20, 10 }};
    var config: Config = .{
        .expert_bytes = 10,
        .gpu0 = .{ .device_budget_bytes = 20, .bandwidth_weight = 4 },
        .gpu1 = .{ .device_budget_bytes = 10, .bandwidth_weight = 16 },
    };
    const faster = try plan(1, 4, &counts, config);
    try std.testing.expectEqual([4]Placement{ .gpu1, .gpu0, .gpu0, .host_pinned }, faster.placements[0]);
    config.gpu1 = .{ .device_budget_bytes = 30, .bandwidth_weight = 4 };
    const roomier = try plan(1, 4, &counts, config);
    try std.testing.expectEqual([4]Placement{ .gpu1, .gpu1, .gpu0, .gpu0 }, roomier.placements[0]);
}

test "bandwidth ratios change the split when both GPUs have spare capacity" {
    const counts = [1][10]u64{.{ 10, 9, 8, 7, 6, 5, 4, 3, 2, 1 }};
    var config: Config = .{
        .expert_bytes = 10,
        .gpu0 = .{ .device_budget_bytes = 100, .bandwidth_weight = 16 },
        .gpu1 = .{ .device_budget_bytes = 100, .bandwidth_weight = 4 },
    };
    const asymmetric = try plan(1, 10, &counts, config);
    try std.testing.expectEqual([2]usize{ 8, 2 }, asymmetric.device_experts);
    try std.testing.expectEqual([10]Placement{ .gpu0, .gpu0, .gpu0, .gpu0, .gpu0, .gpu0, .gpu0, .gpu0, .gpu1, .gpu1 }, asymmetric.placements[0]);
    config.gpu1.?.bandwidth_weight = 16;
    const equal = try plan(1, 10, &counts, config);
    try std.testing.expectEqual([2]usize{ 5, 5 }, equal.device_experts);
    try std.testing.expectEqual([10]Placement{ .gpu0, .gpu0, .gpu0, .gpu0, .gpu0, .gpu1, .gpu1, .gpu1, .gpu1, .gpu1 }, equal.placements[0]);
    config.gpu0.bandwidth_weight = 4;
    const reversed = try plan(1, 10, &counts, config);
    try std.testing.expectEqual([2]usize{ 2, 8 }, reversed.device_experts);
    try std.testing.expectEqual([10]Placement{ .gpu1, .gpu1, .gpu1, .gpu1, .gpu1, .gpu1, .gpu1, .gpu1, .gpu0, .gpu0 }, reversed.placements[0]);
}

test "proportional split rounds toward preferred GPU and respects capacity clamps" {
    const counts = [1][5]u64{.{ 5, 4, 3, 2, 1 }};
    var config: Config = .{
        .expert_bytes = 1,
        .gpu0 = .{ .device_budget_bytes = 5 },
        .gpu1 = .{ .device_budget_bytes = 5 },
    };
    const ordinal = try plan(1, 5, &counts, config);
    try std.testing.expectEqual([2]usize{ 3, 2 }, ordinal.device_experts);
    config.gpu1.?.device_budget_bytes = 6;
    const roomier = try plan(1, 5, &counts, config);
    try std.testing.expectEqual([2]usize{ 2, 3 }, roomier.device_experts);
    config.gpu0.device_budget_bytes = 4;
    const roomier_preferred = try plan(1, 5, &counts, config);
    try std.testing.expectEqual([2]usize{ 2, 3 }, roomier_preferred.device_experts);
    config.gpu0.bandwidth_weight = 16;
    config.gpu1.?.bandwidth_weight = 4;
    config.gpu0.device_budget_bytes = 1;
    const upper_clamp = try plan(1, 5, &counts, config);
    try std.testing.expectEqual([2]usize{ 1, 4 }, upper_clamp.device_experts);
    config.gpu0.device_budget_bytes = 5;
    config.gpu1.?.device_budget_bytes = 0;
    const lower_clamp = try plan(1, 5, &counts, config);
    try std.testing.expectEqual([2]usize{ 5, 0 }, lower_clamp.device_experts);
}

test "maximum bandwidth weights widen before summing and multiplying" {
    const counts = [1][10]u64{.{ 10, 9, 8, 7, 6, 5, 4, 3, 2, 1 }};
    var config: Config = .{
        .expert_bytes = 1,
        .gpu0 = .{ .device_budget_bytes = 10, .bandwidth_weight = std.math.maxInt(u32) },
        .gpu1 = .{ .device_budget_bytes = 10, .bandwidth_weight = std.math.maxInt(u32) },
    };
    const equal = try plan(1, 10, &counts, config);
    try std.testing.expectEqual([2]usize{ 5, 5 }, equal.device_experts);
    config.gpu1.?.bandwidth_weight -= 1;
    const unequal = try plan(1, 10, &counts, config);
    try std.testing.expectEqual([2]usize{ 6, 4 }, unequal.device_experts);
    config.gpu1.?.bandwidth_weight += 1;
    config.gpu0.bandwidth_weight -= 1;
    const reversed = try plan(1, 10, &counts, config);
    try std.testing.expectEqual([2]usize{ 4, 6 }, reversed.device_experts);
    try std.testing.expectEqual(Placement.gpu1, reversed.placements[0][0]);
}

test "maximum table size ranks the final u16 index correctly" {
    var histogram: Histogram(256, 256) = .{};
    histogram.counts[255][255] = 1;
    const result = try histogram.placement(.{ .expert_bytes = 1, .gpu0 = .{ .device_budget_bytes = 1 } });
    try std.testing.expectEqual(Placement.gpu0, result.placements[255][255]);
    try std.testing.expectEqual(Placement.host_pinned, result.placements[0][0]);
    try std.testing.expectEqual(@as(usize, max_total_experts - 1), result.host_experts);
    try std.testing.expectEqual([2]usize{ 1, 0 }, result.device_experts);
}

test "zero and uniform counts have stable index tie breaking" {
    const config: Config = .{
        .expert_bytes = 10,
        .gpu0 = .{ .device_budget_bytes = 20 },
        .gpu1 = .{ .device_budget_bytes = 20 },
    };
    const expected = [2][3]Placement{ .{ .gpu0, .gpu0, .gpu1 }, .{ .gpu1, .host_pinned, .host_pinned } };
    var histogram: Histogram(2, 3) = .{};
    const zero = try histogram.placement(config);
    try std.testing.expectEqual(expected, zero.placements);
    histogram.counts = .{ .{ 7, 7, 7 }, .{ 7, 7, 7 } };
    const uniform = try histogram.placement(config);
    try std.testing.expectEqual(expected, uniform.placements);
    const repeated = try histogram.placement(config);
    try std.testing.expectEqual(uniform, repeated);
}

test "sub-expert budgets spill and enormous budgets do not overflow" {
    const counts = [1][2]u64{.{ 5, 1 }};
    const spill = try plan(1, 2, &counts, .{
        .expert_bytes = 10,
        .gpu0 = .{ .device_budget_bytes = 9 },
        .gpu1 = .{ .device_budget_bytes = 9 },
    });
    try std.testing.expectEqual(@as(usize, 2), spill.host_experts);
    const large = try plan(1, 2, &counts, .{
        .expert_bytes = std.math.maxInt(u64),
        .gpu0 = .{ .device_budget_bytes = std.math.maxInt(u64) },
        .gpu1 = .{ .device_budget_bytes = std.math.maxInt(u64) },
    });
    try std.testing.expectEqual([2]usize{ 1, 1 }, large.device_experts);
    try std.testing.expectEqual([2]u64{ std.math.maxInt(u64), std.math.maxInt(u64) }, large.device_used_bytes);
}

test "planner validates byte sizes and bandwidth weights" {
    const counts = [1][1]u64{.{0}};
    try std.testing.expectError(error.InvalidExpertSize, plan(1, 1, &counts, .{ .expert_bytes = 0, .gpu0 = .{ .device_budget_bytes = 0 } }));
    try std.testing.expectError(error.InvalidBandwidthWeight, plan(1, 1, &counts, .{ .expert_bytes = 1, .gpu0 = .{ .device_budget_bytes = 1, .bandwidth_weight = 0 } }));
    try std.testing.expectError(error.InvalidBandwidthWeight, plan(1, 1, &counts, .{
        .expert_bytes = 1,
        .gpu0 = .{ .device_budget_bytes = 1 },
        .gpu1 = .{ .device_budget_bytes = 1, .bandwidth_weight = 0 },
    }));
}

test "histogram records duplicate IDs and saturates without wrapping" {
    var histogram: Histogram(2, 3) = .{};
    try histogram.record(0, &.{ 2, 0, 2 });
    try histogram.record(1, &.{1});
    try histogram.record(1, &.{});
    try std.testing.expectEqual([2][3]u64{ .{ 1, 0, 2 }, .{ 0, 1, 0 } }, histogram.counts);
    histogram.counts[0][2] = std.math.maxInt(u64) - 1;
    try histogram.record(0, &.{ 2, 2, 2 });
    try std.testing.expectEqual(std.math.maxInt(u64), histogram.counts[0][2]);
}

test "invalid histogram records are atomic" {
    var histogram: Histogram(1, 3) = .{};
    try histogram.record(0, &.{1});
    const before = histogram.counts;
    try std.testing.expectError(error.InvalidLayer, histogram.record(1, &.{0}));
    try std.testing.expectError(error.InvalidExpert, histogram.record(0, &.{ 0, 3 }));
    try std.testing.expectError(error.TooManyExpertIds, histogram.record(0, &.{ 0, 0, 0, 0 }));
    try std.testing.expectEqual(before, histogram.counts);
}

test "histogram decay rounds down and reset clears every layer" {
    var histogram: Histogram(2, 2) = .{ .counts = .{ .{ 9, 2 }, .{ std.math.maxInt(u64), 0 } } };
    try histogram.decay(1, 2);
    try std.testing.expectEqual([2][2]u64{ .{ 4, 1 }, .{ std.math.maxInt(u64) / 2, 0 } }, histogram.counts);
    const before = histogram.counts;
    try histogram.decay(std.math.maxInt(u32), std.math.maxInt(u32));
    try std.testing.expectError(error.InvalidDecay, histogram.decay(1, 0));
    try std.testing.expectError(error.InvalidDecay, histogram.decay(3, 2));
    try std.testing.expectEqual(before, histogram.counts);
    histogram.reset();
    try std.testing.expectEqual(std.mem.zeroes([2][2]u64), histogram.counts);
    histogram.counts[1][1] = 5;
    try histogram.decay(0, 1);
    try std.testing.expectEqual(std.mem.zeroes([2][2]u64), histogram.counts);
}

test "snapshot encoding is deterministic little endian and round trips" {
    const H = Histogram(2, 2);
    const histogram: H = .{ .counts = .{ .{ 0x0807060504030201, 0 }, .{ 99, std.math.maxInt(u64) } } };
    var bytes: [H.snapshot_size]u8 = undefined;
    histogram.exportSnapshot(&bytes);
    try std.testing.expectEqualSlices(u8, "EXPHIST1\x02\x00\x00\x00\x02\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08", bytes[0..24]);
    var restored: H = .{};
    try restored.importSnapshot(&bytes);
    try std.testing.expectEqual(histogram.counts, restored.counts);
    var exported: [H.snapshot_size]u8 = undefined;
    restored.exportSnapshot(&exported);
    try std.testing.expectEqualSlices(u8, &bytes, &exported);
}

test "snapshot rejects bad length version and dimensions without mutations" {
    const H = Histogram(1, 2);
    var histogram: H = .{ .counts = .{.{ 3, 4 }} };
    const before = histogram.counts;
    var bytes: [H.snapshot_size]u8 = undefined;
    histogram.exportSnapshot(&bytes);
    try std.testing.expectError(error.InvalidSnapshot, histogram.importSnapshot(bytes[0 .. bytes.len - 1]));
    var oversized: [H.snapshot_size + 1]u8 = undefined;
    @memcpy(oversized[0..H.snapshot_size], &bytes);
    oversized[H.snapshot_size] = 0;
    try std.testing.expectError(error.InvalidSnapshot, histogram.importSnapshot(&oversized));
    bytes[7] = '2';
    try std.testing.expectError(error.InvalidSnapshot, histogram.importSnapshot(&bytes));
    histogram.exportSnapshot(&bytes);
    bytes[8] = 2;
    try std.testing.expectError(error.InvalidSnapshot, histogram.importSnapshot(&bytes));
    histogram.exportSnapshot(&bytes);
    bytes[12] = 1;
    try std.testing.expectError(error.InvalidSnapshot, histogram.importSnapshot(&bytes));
    try std.testing.expectEqual(before, histogram.counts);
}

test "small budgets always minimize overflow and respect both capacities" {
    const counts = [1][5]u64{.{ 1, 2, 3, 4, 5 }};
    for (0..8) |gpu0_slots| {
        for (0..8) |gpu1_slots| {
            const result = try plan(1, 5, &counts, .{
                .expert_bytes = 10,
                .gpu0 = .{ .device_budget_bytes = gpu0_slots * 10 + 3, .bandwidth_weight = 4 },
                .gpu1 = .{ .device_budget_bytes = gpu1_slots * 10 + 9, .bandwidth_weight = 16 },
            });
            try std.testing.expectEqual(@as(usize, 5) - @min(@as(usize, 5), gpu0_slots + gpu1_slots), result.host_experts);
            try std.testing.expect(result.device_experts[0] <= gpu0_slots);
            try std.testing.expect(result.device_experts[1] <= gpu1_slots);
            try std.testing.expectEqual(@as(usize, 5), result.device_experts[0] + result.device_experts[1] + result.host_experts);
            for (counts[0], result.placements[0]) |count, placement| {
                if (placement == .host_pinned) try std.testing.expect(count <= result.host_experts);
                if (placement == .gpu1) try std.testing.expect(count > 5 - result.device_experts[1]);
            }
        }
    }
}
