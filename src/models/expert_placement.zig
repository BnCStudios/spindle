//! Divides the routed experts of a model between one or two GPUs and pinned host memory that a GPU reads itself.
//!
//! A `Histogram` of how often each expert was used in earlier runs decides which ones are pinned: the most used experts
//! of the whole model come first, so the least data is read from host memory. Experts with equal counts go to the layer
//! with the most bytes in host memory, then the lower layer and index. Without a histogram all counts are equal, so
//! every layer pins its first experts and all layers give up about equally many bytes.
//!
//! Two GPUs share the pinned experts in proportion to their bandwidths, as far as both have room. The hottest ones go to
//! the faster GPU. (`deltanet_moe` divides each expert between two GPUs instead, and uses this with one.)
//!
//! Memory is allocated once, by the `init` functions, for at most `MAX_EXPERTS` experts. Placing and snapshots allocate
//! nothing, and equal inputs give equal results.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Most experts in all layers together.
pub const MAX_EXPERTS = 65_536;

pub const Home = enum { gpu0, gpu1, host };

/// Device memory of one GPU.
pub const Budget = struct {
    /// What may be allocated in total.
    limit: u64,
    /// Attention, recurrent blocks, shared experts, router, output rows, caches and scratch buffers.
    fixed: u64,

    /// What is left for routed experts.
    pub fn room(b: Budget) error{InsufficientDeviceMemory}!u64 {
        return std.math.sub(u64, b.limit, b.fixed) catch error.InsufficientDeviceMemory;
    }
};

pub const Gpu = struct {
    /// Bytes for routed experts.
    room: u64,
    /// Memory bandwidth relative to the other GPU.
    bandwidth: u32 = 1,
};

/// Experts in one place, and how often the histogram says they were used.
pub const Held = struct { experts: u64 = 0, bytes: u64 = 0, uses: u64 = 0 };
pub const Totals = std.EnumArray(Home, Held);

pub const DimensionError = error{InvalidDimensions};
pub const PlaceError = error{ InvalidGpuCount, InvalidExpertSize, InvalidBandwidth, ProfileMismatch };

fn checkDimensions(layers: usize, experts: u32) DimensionError!usize {
    if (layers == 0 or experts == 0 or experts > MAX_EXPERTS or layers > MAX_EXPERTS / experts) return error.InvalidDimensions;
    return layers * experts;
}

pub const Placement = struct {
    /// Experts of each layer.
    experts: u32,
    /// Bytes of one expert of each layer.
    bytes: []const u64,
    /// Where each expert is, one layer after the other.
    homes: []Home,
    /// Each layer's experts, the most used first.
    ranked: []u16,
    /// How many of those are on a GPU.
    pinned: []u32,

    /// `bytes` has to stay valid. Everything is in host memory until `place`.
    pub fn init(gpa: Allocator, bytes: []const u64, experts: u32) (DimensionError || Allocator.Error)!Placement {
        const total = try checkDimensions(bytes.len, experts);
        const homes = try gpa.alloc(Home, total);
        errdefer gpa.free(homes);
        const ranked = try gpa.alloc(u16, total);
        errdefer gpa.free(ranked);
        const pinned = try gpa.alloc(u32, bytes.len);
        @memset(homes, .host);
        @memset(pinned, 0);
        return .{ .experts = experts, .bytes = bytes, .homes = homes, .ranked = ranked, .pinned = pinned };
    }

    pub fn deinit(p: *Placement, gpa: Allocator) void {
        gpa.free(p.homes);
        gpa.free(p.ranked);
        gpa.free(p.pinned);
        p.* = undefined;
    }

    pub fn layer(p: *const Placement, i: usize) []const Home {
        return p.homes[i * p.experts ..][0..p.experts];
    }

    /// Pins as many experts as fit on one or two GPUs, replacing any earlier placement. The histogram may have more layers.
    pub fn place(p: *Placement, gpus: []const Gpu, profile: ?*const Histogram) PlaceError!Totals {
        if (gpus.len != 1 and gpus.len != 2) return error.InvalidGpuCount;
        for (gpus) |g| if (g.bandwidth == 0) return error.InvalidBandwidth;
        if (profile) |h| if (h.experts != p.experts or h.layers() < p.bytes.len) return error.ProfileMismatch;
        var largest: u64 = 0;
        var total: u128 = 0;
        for (p.bytes) |b| {
            if (b == 0) return error.InvalidExpertSize;
            largest = @max(largest, b);
            total += @as(u128, b) * p.experts;
        }

        @memset(p.homes, .host);
        @memset(p.pinned, 0);
        for (0..p.bytes.len) |i| {
            const row = p.ranked[i * p.experts ..][0..p.experts];
            for (row, 0..) |*e, j| e.* = @intCast(j);
            if (profile) |h| std.sort.heap(u16, row, @as([]const u64, h.layer(i)), hotter);
        }

        // Sizes are counted in the largest expert here, so that both shares are whole ones if all have the same size.
        const other = if (gpus.len == 2) gpus[1] else Gpu{ .room = 0 };
        const slots = [2]u64{ gpus[0].room / largest, other.room / largest };
        const first: usize = @intFromBool(gpus.len == 2 and (other.bandwidth > gpus[0].bandwidth or (other.bandwidth == gpus[0].bandwidth and slots[1] > slots[0])));
        const second = 1 - first;
        const resident = @min(total, (@as(u128, slots[0]) + slots[1]) * largest);
        const weights = [2]u64{ gpus[0].bandwidth, if (gpus.len == 2) other.bandwidth else 0 };
        const rooms = [2]u64{ gpus[0].room, other.room };
        const homes = [2]Home{ .gpu0, .gpu1 };
        var left = rooms;
        // The faster GPU gets its share, or more if the other one cannot hold the rest.
        while (true) {
            const used: u128 = rooms[first] - left[first];
            if (used * (weights[0] + weights[1]) >= resident * weights[first] and used + @as(u128, slots[second]) * largest >= resident) break;
            if (!p.pinNext(homes[first], &left[first], profile)) break;
        }
        while (p.pinNext(homes[second], &left[second], profile)) {}
        // Experts of different sizes can leave some room.
        while (p.pinNext(homes[first], &left[first], profile)) {}

        var totals = Totals.initFill(.{});
        for (p.homes, 0..) |home, i| {
            const t = totals.getPtr(home);
            t.experts += 1;
            t.bytes +|= p.bytes[i / p.experts];
            if (profile) |h| t.uses +|= h.counts[i];
        }
        return totals;
    }

    /// Pins the most used expert that is still in host memory and fits. Takes a step per layer.
    fn pinNext(p: *Placement, home: Home, left: *u64, profile: ?*const Histogram) bool {
        var best: ?struct { layer: usize, uses: u64, waiting: u128 } = null;
        for (p.bytes, p.pinned, 0..) |size, n, i| {
            if (n == p.experts or size > left.*) continue;
            const uses = if (profile) |h| h.layer(i)[p.ranked[i * p.experts + n]] else 0;
            const waiting = @as(u128, size) * (p.experts - n);
            if (best) |b| if (uses < b.uses or (uses == b.uses and waiting <= b.waiting)) continue;
            best = .{ .layer = i, .uses = uses, .waiting = waiting };
        }
        const i = (best orelse return false).layer;
        p.homes[i * p.experts + p.ranked[i * p.experts + p.pinned[i]]] = home;
        p.pinned[i] += 1;
        left.* -= p.bytes[i];
        return true;
    }

    fn hotter(counts: []const u64, a: u16, b: u16) bool {
        return counts[a] > counts[b] or (counts[a] == counts[b] and a < b);
    }
};

/// Position of each expert of a layer if those with the same home are together, in ascending order: first the ones on
/// `gpu0`, then on `gpu1`, then in host memory.
pub fn slotsOf(homes: []const Home, out: []u32) void {
    std.debug.assert(homes.len == out.len);
    var at: u32 = 0;
    for (std.enums.values(Home)) |home| for (homes, out) |h, *o| if (h == home) {
        o.* = at;
        at += 1;
    };
}

/// Consecutive experts with the same home.
pub const Run = struct {
    first: usize,
    n: usize,
    /// Experts before them with that home.
    at: usize,
};

/// The runs of experts of one layer that are in the same place.
pub const Runs = struct {
    homes: []const Home,
    home: Home,
    next_expert: usize = 0,
    at: usize = 0,

    pub fn next(r: *Runs) ?Run {
        const first = std.mem.indexOfScalarPos(Home, r.homes, r.next_expert, r.home) orelse return null;
        var end = first + 1;
        while (end < r.homes.len and r.homes[end] == r.home) end += 1;
        defer {
            r.next_expert = end;
            r.at += end - first;
        }
        return .{ .first = first, .n = end - first, .at = r.at };
    }
};

/// How often each expert was used. Concurrent updates need a lock.
pub const Histogram = struct {
    /// Experts of each layer.
    experts: u32,
    /// One layer after the other.
    counts: []u64,

    /// Snapshot: this, the numbers of layers and experts (u32), all counts (u64), and the CRC-32 of everything before
    /// it. All integers are little-endian.
    const MAGIC = "EXPHIST2";
    const HEAD = MAGIC.len + 2 * 4;
    /// Bytes of the largest snapshot.
    pub const MAX_SNAPSHOT = HEAD + MAX_EXPERTS * 8 + 4;

    pub const RecordError = error{ InvalidLayer, InvalidExpert, TooManyExperts };
    pub const SnapshotError = error{ InvalidProfile, ProfileMismatch };

    pub fn init(gpa: Allocator, n_layers: usize, experts: u32) (DimensionError || Allocator.Error)!Histogram {
        const counts = try gpa.alloc(u64, try checkDimensions(n_layers, experts));
        @memset(counts, 0);
        return .{ .experts = experts, .counts = counts };
    }

    pub fn deinit(h: *Histogram, gpa: Allocator) void {
        gpa.free(h.counts);
        h.* = undefined;
    }

    pub fn layers(h: *const Histogram) usize {
        return h.counts.len / h.experts;
    }

    pub fn layer(h: *const Histogram, i: usize) []u64 {
        return h.counts[i * h.experts ..][0..h.experts];
    }

    /// Counts the experts selected for a token. An error leaves all counts as they were. Counts stop at their maximum.
    pub fn record(h: *Histogram, i: usize, ids: []const u32) RecordError!void {
        if (i >= h.layers()) return error.InvalidLayer;
        if (ids.len > h.experts) return error.TooManyExperts;
        for (ids) |e| if (e >= h.experts) return error.InvalidExpert;
        for (ids) |e| h.layer(i)[e] +|= 1;
    }

    /// Adds counts of the first layers, one layer after the other.
    pub fn add(h: *Histogram, more: []const u32) void {
        for (h.counts[0..more.len], more) |*c, n| c.* +|= n;
    }

    pub fn reset(h: *Histogram) void {
        @memset(h.counts, 0);
    }

    /// Scales all counts by a fraction of at most 1, rounding down, so that later uses weigh more.
    pub fn decay(h: *Histogram, numerator: u32, denominator: u32) error{InvalidDecay}!void {
        if (denominator == 0 or numerator > denominator) return error.InvalidDecay;
        for (h.counts) |*c| c.* = @intCast(@as(u128, c.*) * numerator / denominator);
    }

    pub fn snapshotSize(h: *const Histogram) usize {
        return HEAD + h.counts.len * 8 + 4;
    }

    /// `out` has `snapshotSize()` bytes.
    pub fn exportSnapshot(h: *const Histogram, out: []u8) void {
        std.debug.assert(out.len == h.snapshotSize());
        @memcpy(out[0..MAGIC.len], MAGIC);
        std.mem.writeInt(u32, out[MAGIC.len..][0..4], @intCast(h.layers()), .little);
        std.mem.writeInt(u32, out[MAGIC.len + 4 ..][0..4], h.experts, .little);
        for (h.counts, 0..) |c, i| std.mem.writeInt(u64, out[HEAD + i * 8 ..][0..8], c, .little);
        const end = out.len - 4;
        std.mem.writeInt(u32, out[end..][0..4], std.hash.Crc32.hash(out[0..end]), .little);
    }

    /// Replaces all counts. `InvalidProfile` means damaged or foreign data, `ProfileMismatch` a snapshot of a model with
    /// other dimensions. Both leave the counts as they were.
    pub fn importSnapshot(h: *Histogram, bytes: []const u8) SnapshotError!void {
        if (bytes.len < HEAD + 4 or !std.mem.eql(u8, bytes[0..MAGIC.len], MAGIC)) return error.InvalidProfile;
        const end = bytes.len - 4;
        if (std.mem.readInt(u32, bytes[end..][0..4], .little) != std.hash.Crc32.hash(bytes[0..end])) return error.InvalidProfile;
        const n_layers = std.mem.readInt(u32, bytes[MAGIC.len..][0..4], .little);
        const experts = std.mem.readInt(u32, bytes[MAGIC.len + 4 ..][0..4], .little);
        const total = checkDimensions(n_layers, experts) catch return error.InvalidProfile;
        if (end != HEAD + total * 8) return error.InvalidProfile;
        if (n_layers != h.layers() or experts != h.experts) return error.ProfileMismatch;
        for (h.counts, 0..) |*c, i| c.* = std.mem.readInt(u64, bytes[HEAD + i * 8 ..][0..8], .little);
    }
};

const testing = std.testing;

/// Homes of the experts of all layers. The caller frees them.
fn testPlace(bytes: []const u64, experts: u32, gpus: []const Gpu, counts: ?[]const u64) !struct { homes: []Home, totals: Totals } {
    var p = try Placement.init(testing.allocator, bytes, experts);
    defer p.deinit(testing.allocator);
    const h: ?Histogram = if (counts) |c| .{ .experts = experts, .counts = @constCast(c) } else null;
    const totals = try p.place(gpus, if (h) |*x| x else null);
    return .{ .homes = try testing.allocator.dupe(Home, p.homes), .totals = totals };
}

fn expectHomes(want: []const Home, experts: u32, gpus: []const Gpu, counts: ?[]const u64) !void {
    var bytes: [8]u64 = @splat(10);
    const got = try testPlace(bytes[0 .. want.len / experts], experts, gpus, counts);
    defer testing.allocator.free(got.homes);
    try testing.expectEqualSlices(Home, want, got.homes);
}

test "all experts stay on the device if they fit" {
    for ([_]?[]const u64{ null, &@as([16]u64, @splat(3)) }) |counts| {
        const fits = try testPlace(&.{ 10, 30 }, 8, &.{.{ .room = 320 }}, counts);
        defer testing.allocator.free(fits.homes);
        for (fits.homes) |x| try testing.expectEqual(.gpu0, x);
        try testing.expectEqual(16, fits.totals.get(.gpu0).experts);
        try testing.expectEqual(320, fits.totals.get(.gpu0).bytes);
        try testing.expectEqual(Held{}, fits.totals.get(.host));
        // One byte less, and one expert goes.
        const less = try testPlace(&.{ 10, 30 }, 8, &.{.{ .room = 319 }}, counts);
        defer testing.allocator.free(less.homes);
        try testing.expectEqual(1, less.totals.get(.host).experts);
    }
}

test "without a profile, the overflow goes to host memory evenly and each layer keeps its first experts" {
    const experts = 256;
    const bytes = [5]u64{ 1000, 1000, 1000, 1500, 1000 }; // one has another weight format
    var all: u64 = 0;
    for (bytes) |b| all += b * experts;
    var last: u64 = 0;
    var p = try Placement.init(testing.allocator, &bytes, experts);
    defer p.deinit(testing.allocator);
    for ([_]u64{ 0, 999, 300_500, 600_000, 1_200_000, all - 1 }) |room| {
        const totals = try p.place(&.{.{ .room = room }}, null);
        const device = totals.get(.gpu0);
        const host = totals.get(.host);
        try testing.expect(device.bytes <= room and device.bytes >= last);
        last = device.bytes;
        // No other expert would fit.
        try testing.expect(host.experts > 0 and room - device.bytes < 1500);
        try testing.expectEqual(5 * experts, device.experts + host.experts);
        try testing.expectEqual(all, device.bytes + host.bytes);
        var least: u64 = std.math.maxInt(u64);
        var most: u64 = 0;
        for (bytes, p.pinned, 0..) |b, n, i| {
            for (p.layer(i), 0..) |home, e| try testing.expectEqual(if (e < n) Home.gpu0 else .host, home);
            least = @min(least, b * (experts - n));
            most = @max(most, b * (experts - n));
        }
        // From here on the larger experts have given up their lead.
        if (room >= 300_000) try testing.expect(most - least <= 3000);
    }
}

test "the hottest experts of all layers are pinned and the coldest are read from host memory" {
    const counts = [_]u64{ 2, 50, 1, 90, 0, 3 };
    try expectHomes(&.{ .host, .gpu0, .host, .gpu0, .host, .host }, 3, &.{.{ .room = 29 }}, &counts);
    try expectHomes(&.{ .gpu0, .gpu0, .host, .gpu0, .host, .gpu0 }, 3, &.{.{ .room = 40 }}, &counts);
    const got = try testPlace(&.{ 10, 10 }, 3, &.{.{ .room = 29 }}, &counts);
    defer testing.allocator.free(got.homes);
    try testing.expectEqual(Held{ .experts = 2, .bytes = 20, .uses = 140 }, got.totals.get(.gpu0));
    try testing.expectEqual(Held{ .experts = 4, .bytes = 40, .uses = 6 }, got.totals.get(.host));

    // In every layer, no expert in host memory is hotter than a pinned one.
    const experts = 256;
    var h = try Histogram.init(testing.allocator, 6, experts);
    defer h.deinit(testing.allocator);
    var prng = std.Random.DefaultPrng.init(7);
    for (h.counts) |*c| c.* = prng.random().uintLessThan(u64, 40);
    const bytes = [5]u64{ 1000, 1000, 1000, 1500, 1000 };
    var p = try Placement.init(testing.allocator, &bytes, experts);
    defer p.deinit(testing.allocator);
    var again = try Placement.init(testing.allocator, &bytes, experts);
    defer again.deinit(testing.allocator);
    for ([_]u64{ 0, 1000, 300_500, 900_000 }) |room| {
        const totals = try p.place(&.{.{ .room = room }}, &h);
        try testing.expect(totals.get(.gpu0).bytes <= room and room - totals.get(.gpu0).bytes < 1500);
        for (0..bytes.len) |i| {
            var coldest: u64 = std.math.maxInt(u64);
            var hottest: u64 = 0;
            for (p.layer(i), h.layer(i)) |home, c| if (home == .host) {
                hottest = @max(hottest, c);
            } else {
                coldest = @min(coldest, c);
            };
            try testing.expect(coldest >= hottest);
        }
        _ = try again.place(&.{.{ .room = room }}, &h);
        try testing.expectEqualSlices(Home, p.homes, again.homes);
    }
}

test "equal counts keep the default order" {
    const want = [_]Home{ .gpu0, .gpu0, .host, .gpu0, .host, .host };
    for ([_]?[]const u64{ null, &@as([6]u64, @splat(0)), &@as([6]u64, @splat(7)) }) |counts| try expectHomes(&want, 3, &.{.{ .room = 30 }}, counts);
}

test "two GPUs share the pinned experts by bandwidth, and the faster one gets the hottest" {
    try expectHomes(&.{ .gpu1, .gpu0, .gpu1, .gpu1, .gpu0, .host }, 6, &.{ .{ .room = 20, .bandwidth = 16 }, .{ .room = 30, .bandwidth = 4 } }, &.{ 5, 30, 10, 20, 40, 1 });
    // Either GPU can be the faster one. If neither is, the one with more room is preferred.
    const four = [_]u64{ 40, 30, 20, 10 };
    try expectHomes(&.{ .gpu1, .gpu0, .gpu0, .host }, 4, &.{ .{ .room = 20, .bandwidth = 4 }, .{ .room = 10, .bandwidth = 16 } }, &four);
    try expectHomes(&.{ .gpu1, .gpu1, .gpu0, .gpu0 }, 4, &.{ .{ .room = 20, .bandwidth = 4 }, .{ .room = 30, .bandwidth = 4 } }, &four);
    // With room to spare, bandwidth decides.
    const ten = [_]u64{ 10, 9, 8, 7, 6, 5, 4, 3, 2, 1 };
    const most = std.math.maxInt(u32);
    for ([_][2]u32{ .{ 16, 4 }, .{ 16, 16 }, .{ 4, 16 }, .{ most, most - 1 } }, [_]usize{ 8, 5, 8, 6 }, [_]Home{ .gpu0, .gpu0, .gpu1, .gpu0 }) |w, n, first| {
        const got = try testPlace(&.{10}, 10, &.{ .{ .room = 100, .bandwidth = w[0] }, .{ .room = 100, .bandwidth = w[1] } }, &ten);
        defer testing.allocator.free(got.homes);
        const second: Home = if (first == .gpu0) .gpu1 else .gpu0;
        for (got.homes, 0..) |home, i| try testing.expectEqual(if (i < n) first else second, home);
    }
}

test "two GPUs of any size leave as little as possible in host memory" {
    const counts = [_]u64{ 1, 2, 3, 4, 5 };
    for (0..8) |a| for (0..8) |b| {
        const got = try testPlace(&.{10}, 5, &.{ .{ .room = a * 10 + 3, .bandwidth = 4 }, .{ .room = b * 10 + 9, .bandwidth = 16 } }, &counts);
        defer testing.allocator.free(got.homes);
        const n = .{ got.totals.get(.gpu0).experts, got.totals.get(.gpu1).experts, got.totals.get(.host).experts };
        try testing.expectEqual(5 - @min(5, a + b), n[2]);
        try testing.expect(n[0] <= a and n[1] <= b);
        for (counts, got.homes) |c, home| switch (home) {
            .host => try testing.expect(c <= n[2]),
            .gpu0 => try testing.expect(c > n[2] and c <= n[2] + n[0]),
            .gpu1 => try testing.expect(c > 5 - n[1]),
        };
    };
    // Experts of different sizes: whatever the shares are, no room is left for another one.
    const mixed = try testPlace(&.{ 10, 15 }, 8, &.{ .{ .room = 70, .bandwidth = 3 }, .{ .room = 64 } }, null);
    defer testing.allocator.free(mixed.homes);
    try testing.expect(mixed.totals.get(.host).experts > 0);
    for ([_]Home{ .gpu0, .gpu1 }, [_]u64{ 70, 64 }) |home, room| {
        const used = mixed.totals.get(home).bytes;
        try testing.expect(used <= room and room - used < 15);
    }
}

test "extreme sizes do not overflow and wrong arguments are errors" {
    const big = std.math.maxInt(u64);
    const got = try testPlace(&.{big}, 4, &.{ .{ .room = big }, .{ .room = big } }, null);
    defer testing.allocator.free(got.homes);
    try testing.expectEqualSlices(Home, &.{ .gpu0, .gpu1, .host, .host }, got.homes);

    // The last index of the largest table.
    var h = try Histogram.init(testing.allocator, 1, MAX_EXPERTS);
    defer h.deinit(testing.allocator);
    h.counts[MAX_EXPERTS - 1] = 1;
    const large = try testPlace(&.{1}, MAX_EXPERTS, &.{.{ .room = 1 }}, h.counts);
    defer testing.allocator.free(large.homes);
    try testing.expectEqual(.gpu0, large.homes[MAX_EXPERTS - 1]);
    try testing.expectEqual(MAX_EXPERTS - 1, large.totals.get(.host).experts);

    try testing.expectError(error.InvalidDimensions, Histogram.init(testing.allocator, 2, MAX_EXPERTS));
    try testing.expectError(error.InvalidDimensions, Placement.init(testing.allocator, &.{}, 4));
    const one = Gpu{ .room = 1 };
    try testing.expectError(error.InvalidExpertSize, testPlace(&.{0}, 1, &.{one}, null));
    try testing.expectError(error.InvalidGpuCount, testPlace(&.{1}, 1, &.{}, null));
    try testing.expectError(error.InvalidBandwidth, testPlace(&.{1}, 1, &.{ one, .{ .room = 1, .bandwidth = 0 } }, null));
    try testing.expectError(error.ProfileMismatch, testPlace(&.{ 1, 1 }, 2, &.{one}, &.{ 1, 2 }));
}

test "too little device memory is an error" {
    try testing.expectEqual(100, try (Budget{ .limit = 1100, .fixed = 1000 }).room());
    try testing.expectEqual(0, try (Budget{ .limit = 1000, .fixed = 1000 }).room());
    try testing.expectError(error.InsufficientDeviceMemory, (Budget{ .limit = 999, .fixed = 1000 }).room());
}

test "slots and runs give every expert one place" {
    const homes = [_]Home{ .host, .gpu0, .gpu0, .host, .gpu1, .gpu0, .host, .host };
    var slots: [homes.len]u32 = undefined;
    slotsOf(&homes, &slots);
    try testing.expectEqualSlices(u32, &.{ 4, 0, 1, 5, 3, 2, 6, 7 }, &slots);
    var before: usize = 0;
    var seen: usize = 0;
    for (std.enums.values(Home)) |home| {
        var runs = Runs{ .homes = &homes, .home = home };
        while (runs.next()) |r| for (0..r.n) |i| {
            try testing.expectEqual(home, homes[r.first + i]);
            try testing.expectEqual(before + r.at + i, slots[r.first + i]);
            seen += 1;
        };
        before += std.mem.count(Home, &homes, &.{home});
    }
    try testing.expectEqual(homes.len, seen);
    // The default order changes nothing.
    slotsOf(&.{ .gpu0, .gpu0, .host }, slots[0..3]);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, slots[0..3]);
}

test "a histogram counts uses without wrapping and rejects invalid ones whole" {
    var h = try Histogram.init(testing.allocator, 2, 3);
    defer h.deinit(testing.allocator);
    try h.record(0, &.{ 2, 0, 2 });
    try h.record(1, &.{1});
    h.add(&.{ 10, 0, 0, 5 });
    const want = [_]u64{ 11, 0, 2, 5, 1, 0 };
    try testing.expectEqualSlices(u64, &want, h.counts);
    try testing.expectError(error.InvalidLayer, h.record(2, &.{0}));
    try testing.expectError(error.InvalidExpert, h.record(0, &.{ 0, 3 }));
    try testing.expectError(error.TooManyExperts, h.record(0, &.{ 0, 0, 0, 0 }));
    try testing.expectError(error.InvalidDecay, h.decay(3, 2));
    try testing.expectError(error.InvalidDecay, h.decay(1, 0));
    try testing.expectEqualSlices(u64, &want, h.counts);
    try h.decay(1, 2);
    try testing.expectEqualSlices(u64, &.{ 5, 0, 1, 2, 0, 0 }, h.counts);
    h.counts[0] = std.math.maxInt(u64) - 1;
    try h.record(0, &.{ 0, 0 });
    h.add(&.{9});
    try testing.expectEqual(std.math.maxInt(u64), h.counts[0]);
    h.reset();
    try testing.expectEqualSlices(u64, &@as([6]u64, @splat(0)), h.counts);
}

test "a snapshot is deterministic and survives a round trip" {
    var h = try Histogram.init(testing.allocator, 2, 2);
    defer h.deinit(testing.allocator);
    @memcpy(h.counts, &[_]u64{ 0x0807060504030201, 0, 99, std.math.maxInt(u64) });
    var bytes: [52]u8 = undefined;
    try testing.expectEqual(bytes.len, h.snapshotSize());
    h.exportSnapshot(&bytes);
    try testing.expectEqualSlices(u8, "EXPHIST2\x02\x00\x00\x00\x02\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08", bytes[0..24]);
    var other = try Histogram.init(testing.allocator, 2, 2);
    defer other.deinit(testing.allocator);
    try other.importSnapshot(&bytes);
    try testing.expectEqualSlices(u64, h.counts, other.counts);
    var again: [52]u8 = undefined;
    other.exportSnapshot(&again);
    try testing.expectEqualSlices(u8, &bytes, &again);
}

test "damaged, truncated and foreign snapshots are rejected and change nothing" {
    var h = try Histogram.init(testing.allocator, 1, 2);
    defer h.deinit(testing.allocator);
    @memcpy(h.counts, &[_]u64{ 3, 4 });
    var bytes: [37]u8 = undefined;
    const good = bytes[0..36];
    h.exportSnapshot(good);
    for (0..good.len) |n| try testing.expectError(error.InvalidProfile, h.importSnapshot(good[0..n]));
    bytes[36] = 0;
    try testing.expectError(error.InvalidProfile, h.importSnapshot(&bytes));
    // Every single wrong bit is noticed.
    for (0..good.len * 8) |bit| {
        const mask = @as(u8, 1) << @intCast(bit % 8);
        good[bit / 8] ^= mask;
        try testing.expectError(error.InvalidProfile, h.importSnapshot(good));
        good[bit / 8] ^= mask;
    }
    // Dimensions that do not fit the length, with a valid checksum.
    std.mem.writeInt(u32, good[8..12], std.math.maxInt(u32), .little);
    std.mem.writeInt(u32, good[32..36], std.hash.Crc32.hash(good[0..32]), .little);
    try testing.expectError(error.InvalidProfile, h.importSnapshot(good));
    try testing.expectEqualSlices(u64, &.{ 3, 4 }, h.counts);

    var other = try Histogram.init(testing.allocator, 2, 1);
    defer other.deinit(testing.allocator);
    h.exportSnapshot(good);
    try testing.expectError(error.ProfileMismatch, other.importSnapshot(good));
}
