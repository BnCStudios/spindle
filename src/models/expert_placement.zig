//! Divides the routed experts of a model between device memory and pinned host memory that the GPU reads itself.
//!
//! Every block keeps its first `Layer.pinned` experts on the device and the others in host memory. Which experts a text
//! needs is not known in advance, so the blocks give up about equally many bytes.
const std = @import("std");

pub const Home = enum { device, host };

pub const Layer = struct {
    /// Bytes of one expert.
    expert_bytes: u64,
    /// Experts below this index are in device memory.
    pinned: u32 = 0,

    pub fn home(l: Layer, expert: u32) Home {
        return if (expert < l.pinned) .device else .host;
    }
    pub fn bytes(l: Layer, experts: u32, where: Home) u64 {
        return l.expert_bytes * switch (where) {
            .device => l.pinned,
            .host => experts - l.pinned,
        };
    }
};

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

pub const Totals = struct {
    pinned: u64 = 0,
    streamed: u64 = 0,
    device_bytes: u64 = 0,
    host_bytes: u64 = 0,
};

/// Pins as many experts as fit into `room`.
pub fn place(layers: []Layer, experts: u32, room: u64) Totals {
    for (layers) |*l| l.pinned = 0;
    var left = room;
    // The block with the most bytes in host memory is next, as long as there is one whose next expert fits.
    while (true) {
        var next: ?*Layer = null;
        for (layers) |*l| {
            if (l.pinned == experts or l.expert_bytes > left) continue;
            if (next == null or l.bytes(experts, .host) > next.?.bytes(experts, .host)) next = l;
        }
        const l = next orelse break;
        l.pinned += 1;
        left -= l.expert_bytes;
    }
    var t = Totals{};
    for (layers) |l| {
        t.pinned += l.pinned;
        t.streamed += experts - l.pinned;
        t.device_bytes += l.bytes(experts, .device);
        t.host_bytes += l.bytes(experts, .host);
    }
    return t;
}

test "all experts stay on the device if they fit" {
    const t = std.testing;
    var layers = [_]Layer{ .{ .expert_bytes = 10 }, .{ .expert_bytes = 30 } };
    try t.expectEqual(Totals{ .pinned = 16, .device_bytes = 320 }, place(&layers, 8, 320));
    for (layers) |l| try t.expectEqual(.device, l.home(7));
    // One byte less, and one expert goes.
    try t.expectEqual(1, place(&layers, 8, 319).streamed);
}

test "the overflow goes to host memory, evenly" {
    const t = std.testing;
    const experts = 256;
    var layers: [5]Layer = @splat(.{ .expert_bytes = 1000 });
    layers[3].expert_bytes = 1500; // another weight format
    var all: u64 = 0;
    for (layers) |l| all += l.expert_bytes * experts;
    var last: u64 = 0;
    for ([_]u64{ 0, 999, 300_500, 600_000, 1_200_000, all - 1 }) |room| {
        const got = place(&layers, experts, room);
        try t.expect(got.device_bytes <= room and got.device_bytes >= last);
        last = got.device_bytes;
        // No other expert would fit.
        try t.expect(got.streamed > 0 and room - got.device_bytes < 1500);
        try t.expectEqual(5 * experts, got.pinned + got.streamed);
        try t.expectEqual(all, got.device_bytes + got.host_bytes);
        var least: u64 = std.math.maxInt(u64);
        var most: u64 = 0;
        for (layers) |l| {
            if (l.pinned < experts) try t.expectEqual(.host, l.home(experts - 1));
            if (l.pinned > 0) try t.expectEqual(.device, l.home(l.pinned - 1));
            least = @min(least, l.bytes(experts, .host));
            most = @max(most, l.bytes(experts, .host));
        }
        // From here on the larger experts have given up their lead.
        if (room >= 300_000) try t.expect(most - least <= 3000);
    }
}

test "too little device memory is an error" {
    const t = std.testing;
    try t.expectEqual(100, try (Budget{ .limit = 1100, .fixed = 1000 }).room());
    try t.expectEqual(0, try (Budget{ .limit = 1000, .fixed = 1000 }).room());
    try t.expectError(error.InsufficientDeviceMemory, (Budget{ .limit = 999, .fixed = 1000 }).room());
}
