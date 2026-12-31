//! Learned edits of the recurrent state. An adapter changes the state of some DeltaNet blocks once per answer, after its
//! first token has been picked and before that token is evaluated. Weights, attention caches and convolution history stay
//! as they are.
//!
//! For each value head, key `k` and value `v`, with `s = strength * scale`:
//!
//!     state[k][v] += s * delta[k][v]                                              without gains
//!     state[k][v] += s * (delta[k][v] + gain[k] * state[k][v] / rms(state[k]))    with gains, rms = sqrt(mean + 1e-12)
//!
//! File format `STADAPT1`, all numbers little-endian:
//!
//!     char[8]  "STADAPT1"
//!     u32      flags: 1 if there are gains
//!     u32      layers
//!     u32      value heads
//!     u32      dim, the number of keys and of values
//!     f32      scale
//!     u32      0
//!     u32      block[layers], ascending
//!     f32      delta[layers][heads][dim keys][dim values]
//!     f32      gain[layers][heads][dim keys], only with gains
//!     u32      CRC-32 of everything before it
//!
//! Value heads that share a key head follow each other, as in the original weights: head `h` belongs to key head
//! `h / (heads / key heads)`.
const std = @import("std");
const Allocator = std.mem.Allocator;

const MAGIC = "STADAPT1";
const HEAD = 32;
const GAINS = 1;
/// More than any model has, and few enough that no size below overflows.
const MOST = 4096;
/// Added to the mean square.
pub const EPS = 1e-12;

pub const Error = error{
    /// Not in this format.
    NotAStateAdapter,
    /// Shorter than its header says.
    TruncatedStateAdapter,
    /// Damaged: a wrong checksum or impossible contents.
    CorruptStateAdapter,
};

pub const Adapter = struct {
    bytes: []const u8,
    gains: bool,
    layers: u32,
    heads: u32,
    dim: u32,
    scale: f32,

    /// Checks everything that does not depend on a model. `bytes` must outlive the result.
    pub fn parse(bytes: []const u8) Error!Adapter {
        if (!std.mem.startsWith(u8, bytes, MAGIC[0..@min(bytes.len, MAGIC.len)]) or bytes.len == 0) return error.NotAStateAdapter;
        if (bytes.len < HEAD) return error.TruncatedStateAdapter;
        const flags = word(bytes, 8);
        const a = Adapter{ .bytes = bytes, .gains = flags == GAINS, .layers = word(bytes, 12), .heads = word(bytes, 16), .dim = word(bytes, 20), .scale = @bitCast(word(bytes, 24)) };
        for ([_]u32{ a.layers, a.heads, a.dim }) |n| if (n == 0 or n > MOST) return error.CorruptStateAdapter;
        if (flags > GAINS or word(bytes, 28) != 0 or !std.math.isFinite(a.scale)) return error.CorruptStateAdapter;
        const size = a.gainAt() + (if (a.gains) a.rows() * 4 else 0) + 4;
        if (bytes.len < size) return error.TruncatedStateAdapter;
        const end = bytes.len - 4;
        if (bytes.len > size or word(bytes, end) != std.hash.Crc32.hash(bytes[0..end])) return error.CorruptStateAdapter;
        for (1..a.layers) |i| if (a.block(i) <= a.block(i - 1)) return error.CorruptStateAdapter;
        var at = a.deltaAt();
        while (at < end) : (at += 4) if (!std.math.isFinite(@as(f32, @bitCast(word(bytes, at))))) return error.CorruptStateAdapter;
        return a;
    }

    /// Fails unless the adapter fits a model with these heads whose block `i` is recurrent if `recurrent[i]`.
    pub fn check(a: Adapter, heads: u32, dim: u32, recurrent: []const bool) error{StateAdapterMismatch}!void {
        if (a.heads != heads or a.dim != dim) return error.StateAdapterMismatch;
        for (0..a.layers) |i| if (a.block(i) >= recurrent.len or !recurrent[a.block(i)]) return error.StateAdapterMismatch;
    }

    /// The block that layer `i` of the adapter edits.
    pub fn block(a: Adapter, i: usize) u32 {
        return word(a.bytes, HEAD + i * 4);
    }

    pub fn delta(a: Adapter, i: usize, head: usize, key: usize, value: usize) f32 {
        return @bitCast(word(a.bytes, a.deltaAt() + (a.row(i, head, key) * a.dim + value) * 4));
    }

    pub fn gain(a: Adapter, i: usize, head: usize, key: usize) f32 {
        return @bitCast(word(a.bytes, a.gainAt() + a.row(i, head, key) * 4));
    }

    /// Writes the edit of layer `i` for some heads in the engine's order: `delta[head][value][key]` and `gain[head][key]`.
    pub fn lay(a: Adapter, i: usize, heads: []const u32, deltas: []f32, gains: []f32) void {
        const d = a.dim;
        for (heads, 0..) |h, n| for (0..d) |k| {
            for (0..d) |v| deltas[(n * d + v) * d + k] = a.delta(i, h, k, v);
            if (a.gains) gains[n * d + k] = a.gain(i, h, k);
        };
    }

    fn row(a: Adapter, i: usize, head: usize, key: usize) usize {
        return (i * a.heads + head) * a.dim + key;
    }
    fn rows(a: Adapter) usize {
        return @as(usize, a.layers) * a.heads * a.dim;
    }
    fn deltaAt(a: Adapter) usize {
        return HEAD + @as(usize, a.layers) * 4;
    }
    fn gainAt(a: Adapter) usize {
        return a.deltaAt() + a.rows() * a.dim * 4;
    }
};

fn word(bytes: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, bytes[at..][0..4], .little);
}

/// Bytes of the largest adapter for a model.
pub fn mostBytes(blocks: usize, heads: usize, dim: usize) usize {
    return HEAD + blocks * (4 + heads * dim * (dim + 1) * 4) + 4;
}

/// The strength of an edit: at least 0 for none and at most 1.
pub fn validStrength(x: f32) error{InvalidStateStrength}!f32 {
    return if (x >= 0 and x <= 1) x else error.InvalidStateStrength;
}

pub const Contents = struct {
    scale: f32 = 1,
    heads: u32,
    dim: u32,
    blocks: []const u32,
    /// Little-endian FP32 values in the order of the file.
    delta: []const u8,
    gain: []const u8 = &.{},
};

/// A file with these contents, which the caller frees.
pub fn build(gpa: Allocator, c: Contents) (Allocator.Error || Error)![]u8 {
    const rows = @as(usize, c.heads) * c.dim * c.blocks.len;
    if (c.delta.len != rows * c.dim * 4 or (c.gain.len != 0 and c.gain.len != rows * 4)) return error.CorruptStateAdapter;
    var out: std.ArrayList(u8) = try .initCapacity(gpa, HEAD + c.blocks.len * 4 + c.delta.len + c.gain.len + 4);
    errdefer out.deinit(gpa);
    out.appendSliceAssumeCapacity(MAGIC);
    for ([_]u32{ @intFromBool(c.gain.len > 0), @intCast(c.blocks.len), c.heads, c.dim, @bitCast(c.scale), 0 }) |x| putWord(&out, x);
    for (c.blocks) |b| putWord(&out, b);
    out.appendSliceAssumeCapacity(c.delta);
    out.appendSliceAssumeCapacity(c.gain);
    putWord(&out, std.hash.Crc32.hash(out.items));
    _ = try Adapter.parse(out.items);
    return out.toOwnedSlice(gpa);
}

fn putWord(out: *std.ArrayList(u8), x: u32) void {
    std.mem.writeInt(u32, out.addManyAsArrayAssumeCapacity(4), x, .little);
}

const Value = std.json.Value;

/// Converts an adapter published as two FP32 tensors in the safetensors format, `B` with the shape
/// `[layers, heads, keys, values]` and `G` with `[layers, heads, keys, 1]`. `config` is the JSON file next to it, which names
/// the edited blocks and the scale.
pub fn convert(gpa: Allocator, config: []const u8, tensors: []const u8) ![]u8 {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const o = try object(arena, config);
    const layers = o.get("layers") orelse return error.UnsupportedConfig;
    if (layers != .array or layers.array.items.len > MOST) return error.UnsupportedConfig;
    const blocks = try arena.alloc(u32, layers.array.items.len);
    for (blocks, layers.array.items) |*b, x| b.* = try whole(x);
    const scale: f32 = switch (o.get("scale") orelse return error.UnsupportedConfig) {
        .float => |x| @floatCast(x),
        .integer => |x| @floatFromInt(x),
        else => return error.UnsupportedConfig,
    };
    // The reference edit adds this to the mean square and applies the scale itself.
    const eps = o.get("epsilon") orelse return error.UnsupportedConfig;
    const scaled = o.get("scaled") orelse return error.UnsupportedConfig;
    if (eps != .float or eps.float != EPS or scaled != .bool or scaled.bool) return error.UnsupportedConfig;

    if (tensors.len < 8) return error.TruncatedStateAdapter;
    const head = std.mem.readInt(u64, tensors[0..8], .little);
    if (head > tensors.len - 8) return error.TruncatedStateAdapter;
    const start: usize = 8 + @as(usize, @intCast(head));
    const list = try object(arena, tensors[8..start]);
    const b = try tensor(list, "B", tensors[start..]);
    const g = try tensor(list, "G", tensors[start..]);
    if (b.dims[0] != blocks.len or b.dims[2] != b.dims[3] or g.dims[3] != 1 or !std.mem.eql(u32, b.dims[0..3], g.dims[0..3])) return error.UnsupportedShape;
    return build(gpa, .{ .scale = scale, .heads = b.dims[1], .dim = b.dims[2], .blocks = blocks, .delta = b.data, .gain = g.data });
}

fn object(arena: Allocator, text: []const u8) !std.json.ObjectMap {
    const v = std.json.parseFromSliceLeaky(Value, arena, text, .{}) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.InvalidJson;
    return if (v == .object) v.object else error.InvalidJson;
}

fn whole(v: Value) error{UnsupportedShape}!u32 {
    if (v != .integer) return error.UnsupportedShape;
    return std.math.cast(u32, v.integer) orelse error.UnsupportedShape;
}

const Tensor = struct { dims: [4]u32, data: []const u8 };

fn tensor(list: std.json.ObjectMap, name: []const u8, data: []const u8) !Tensor {
    const v = list.get(name) orelse return error.MissingTensor;
    if (v != .object) return error.InvalidJson;
    const ty = v.object.get("dtype") orelse return error.InvalidJson;
    const shape = v.object.get("shape") orelse return error.InvalidJson;
    const span = v.object.get("data_offsets") orelse return error.InvalidJson;
    if (ty != .string or !std.mem.eql(u8, ty.string, "F32")) return error.UnsupportedQuant;
    if (shape != .array or shape.array.items.len != 4 or span != .array or span.array.items.len != 2) return error.UnsupportedShape;
    var t: Tensor = undefined;
    var bytes: u64 = 4;
    for (&t.dims, shape.array.items) |*d, x| {
        d.* = try whole(x);
        if (d.* == 0 or d.* > MOST) return error.UnsupportedShape;
        bytes *= d.*;
    }
    const from = try whole(span.array.items[0]);
    const to = try whole(span.array.items[1]);
    if (to > data.len) return error.TruncatedStateAdapter;
    if (from > to or to - from != bytes) return error.CorruptStateAdapter;
    t.data = data[from..to];
    return t;
}

/// What the shader does to one value head: `state` and `delta` are `[value][key]`, and `s` is strength times scale.
pub fn reference(state: []f32, delta: []const f32, gain: ?[]const f32, s: f32, dim: usize) void {
    if (s == 0) return;
    for (0..dim) |k| {
        var sum: f32 = 0;
        for (0..dim) |v| sum += state[v * dim + k] * state[v * dim + k];
        const f = if (gain) |g| g[k] / @sqrt(sum / @as(f32, @floatFromInt(dim)) + EPS) else 0;
        for (0..dim) |v| {
            const x = &state[v * dim + k];
            x.* += s * (if (gain != null) delta[v * dim + k] + f * x.* else delta[v * dim + k]);
        }
    }
}

const testing = std.testing;

/// Two layers of two heads with 4 keys and values. Every number is different.
const Sample = struct {
    delta: [2 * 2 * 16]f32,
    gain: [2 * 2 * 4]f32,

    fn init() Sample {
        var s: Sample = undefined;
        for (&s.delta, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i)) / 8 - 3;
        for (&s.gain, 0..) |*x, i| x.* = 100 + @as(f32, @floatFromInt(i));
        return s;
    }
    fn file(s: *const Sample, gains: bool) ![]u8 {
        return build(testing.allocator, .{ .scale = 0.5, .heads = 2, .dim = 4, .blocks = &.{ 1, 4 }, .delta = std.mem.sliceAsBytes(&s.delta), .gain = if (gains) std.mem.sliceAsBytes(&s.gain) else &.{} });
    }
};

fn seal(bytes: []u8) void {
    std.mem.writeInt(u32, bytes[bytes.len - 4 ..][0..4], std.hash.Crc32.hash(bytes[0 .. bytes.len - 4]), .little);
}

test "an adapter comes back as it was written, transposed for the engine" {
    const s = Sample.init();
    for ([_]bool{ false, true }) |gains| {
        const bytes = try s.file(gains);
        defer testing.allocator.free(bytes);
        const a = try Adapter.parse(bytes);
        try testing.expectEqual(gains, a.gains);
        try testing.expectEqual(0.5, a.scale);
        try testing.expectEqual([2]u32{ 1, 4 }, [2]u32{ a.block(0), a.block(1) });
        var d: [2 * 16]f32 = undefined;
        var g: [2 * 4]f32 = @splat(0);
        a.lay(1, &.{ 1, 0 }, &d, &g);
        for (0..2) |n| for (0..4) |k| {
            const h = 1 - n;
            for (0..4) |v| try testing.expectEqual(s.delta[((2 + h) * 4 + k) * 4 + v], d[(n * 4 + v) * 4 + k]);
            try testing.expectEqual(if (gains) s.gain[(2 + h) * 4 + k] else 0, g[n * 4 + k]);
        };
    }
}

test "truncated and damaged adapters are rejected" {
    const s = Sample.init();
    const good = try s.file(true);
    defer testing.allocator.free(good);
    for (0..good.len) |n| try testing.expectError(if (n == 0) error.NotAStateAdapter else error.TruncatedStateAdapter, Adapter.parse(good[0..n]));
    const bytes = try testing.allocator.alloc(u8, good.len + 1);
    defer testing.allocator.free(bytes);
    @memcpy(bytes[0..good.len], good);
    bytes[good.len] = 0;
    try testing.expectError(error.CorruptStateAdapter, Adapter.parse(bytes));
    const x = bytes[0..good.len];
    // Any flipped bit is found.
    for (0..good.len) |i| {
        x[i] ^= 0x10;
        defer x[i] ^= 0x10;
        if (Adapter.parse(x)) |_| return error.Accepted else |e| if (i < MAGIC.len) try testing.expectEqual(error.NotAStateAdapter, e);
    }
    // Impossible contents with a valid checksum.
    const nan: u32 = @bitCast(std.math.nan(f32));
    for ([_]struct { usize, u32 }{ .{ 8, 2 }, .{ 12, 0 }, .{ 16, 0 }, .{ 20, 0xffffffff }, .{ 24, nan }, .{ 28, 1 }, .{ HEAD + 4, 1 }, .{ HEAD + 8, nan }, .{ good.len - 8, nan } }) |c| {
        @memcpy(x, good);
        std.mem.writeInt(u32, x[c[0]..][0..4], c[1], .little);
        seal(x);
        errdefer std.debug.print("word at {d}\n", .{c[0]});
        try testing.expectError(error.CorruptStateAdapter, Adapter.parse(x));
    }
    @memcpy(x, good);
    std.mem.writeInt(u32, x[12..16], 3, .little);
    seal(x);
    try testing.expectError(error.TruncatedStateAdapter, Adapter.parse(x));
}

test "an adapter for another model is rejected" {
    const s = Sample.init();
    const bytes = try s.file(false);
    defer testing.allocator.free(bytes);
    const a = try Adapter.parse(bytes);
    const kinds = [_]bool{ true, true, true, false, true };
    try a.check(2, 4, &kinds);
    try testing.expectError(error.StateAdapterMismatch, a.check(4, 4, &kinds));
    try testing.expectError(error.StateAdapterMismatch, a.check(2, 8, &kinds));
    try testing.expectError(error.StateAdapterMismatch, a.check(2, 4, kinds[0..4]));
    try testing.expectError(error.StateAdapterMismatch, a.check(2, 4, &.{ true, false, true, true, true }));
}

test "strengths outside of 0 to 1 are rejected" {
    for ([_]f32{ 0, 0.25, 1 }) |x| try testing.expectEqual(x, try validStrength(x));
    for ([_]f32{ -0.001, 1.001, std.math.inf(f32), std.math.nan(f32) }) |x| try testing.expectError(error.InvalidStateStrength, validStrength(x));
}

test "strength 0 changes no bit, others add their part of the delta" {
    var delta: [16]f32 = undefined;
    var start: [16]f32 = undefined;
    for (&delta, &start, 0..) |*d, *x, i| {
        d.* = @as(f32, @floatFromInt(i)) - 7;
        x.* = @as(f32, @floatFromInt(i * i)) / 4;
    }
    start[3] = -0.0;
    start[5] = std.math.floatTrueMin(f32);
    var state = start;
    reference(&state, &delta, &.{ 1, 2, 3, 4 }, 0, 4);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&start), std.mem.sliceAsBytes(&state));
    for ([_]f32{ 0.25, 0.5, 1 }) |s| {
        state = start;
        reference(&state, &delta, null, s, 4);
        for (state, start, delta) |x, a, d| try testing.expectEqual(a + s * d, x);
    }
    // A key's gain scales with its values, whose mean square is 4 here.
    state = @splat(2);
    reference(&state, &@as([16]f32, @splat(0)), &.{ 0, 1, -1, 2 }, 0.5, 4);
    for (0..4) |v| for ([_]f32{ 2, 2.5, 1.5, 3 }, 0..) |want, k| try testing.expectApproxEqAbs(want, state[v * 4 + k], 1e-6);
}

test "published tensors are converted, damaged ones are not" {
    const gpa = testing.allocator;
    const s = Sample.init();
    const config = "{\"layers\":[1,4],\"scale\":0.5,\"scaled\":false,\"epsilon\":1e-12}";
    const head = "{\"__metadata__\":{},\"B\":{\"dtype\":\"F32\",\"shape\":[2,2,4,4],\"data_offsets\":[0,256]},\"G\":{\"dtype\":\"F32\",\"shape\":[2,2,4,1],\"data_offsets\":[256,320]}}";
    const file = try std.mem.concat(gpa, u8, &.{ std.mem.asBytes(&std.mem.nativeToLittle(u64, head.len)), head, std.mem.sliceAsBytes(&s.delta), std.mem.sliceAsBytes(&s.gain) });
    defer gpa.free(file);
    const got = try convert(gpa, config, file);
    defer gpa.free(got);
    const want = try s.file(true);
    defer gpa.free(want);
    try testing.expectEqualSlices(u8, want, got);
    for (0..file.len) |n| if (convert(gpa, config, file[0..n])) |x| {
        gpa.free(x);
        return error.Accepted;
    } else |_| {};
    for ([_][]const u8{
        "[]",
        "{\"layers\":[1],\"scale\":0.5,\"scaled\":false,\"epsilon\":1e-12}",
        "{\"layers\":[4,1],\"scale\":0.5,\"scaled\":false,\"epsilon\":1e-12}",
        "{\"layers\":[1,-4],\"scale\":0.5,\"scaled\":false,\"epsilon\":1e-12}",
        "{\"layers\":[1,4],\"scale\":0.5,\"scaled\":true,\"epsilon\":1e-12}",
        "{\"layers\":[1,4],\"scale\":0.5,\"scaled\":false,\"epsilon\":1e-6}",
    }) |bad| if (convert(gpa, bad, file)) |x| {
        gpa.free(x);
        return error.Accepted;
    } else |_| {};
}
