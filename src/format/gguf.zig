const std = @import("std");

pub const MAGIC = "GGUF";
pub const SUPPORTED_VERSION: u32 = 3;
pub const MAX_KV: usize = 512;
pub const MAX_TENSORS: usize = 4096;
pub const MAX_DIMS: usize = 4;
pub const MAX_NAME_BYTES: usize = 256;
pub const MAX_STR_VALUE_BYTES: usize = 1024;
pub const MAX_BOOL_ARRAY: usize = 256;
pub const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

pub const ValueType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool_ = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
    _,
};

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    tq1_0 = 34,
    tq2_0 = 35,
    mxfp4 = 39,
    _,

    pub fn name(self: GgmlType) []const u8 {
        return switch (self) {
            .f32 => "F32",
            .f16 => "F16",
            .q4_0 => "Q4_0",
            .q4_1 => "Q4_1",
            .q5_0 => "Q5_0",
            .q5_1 => "Q5_1",
            .q8_0 => "Q8_0",
            .q8_1 => "Q8_1",
            .q2_k => "Q2_K",
            .q3_k => "Q3_K",
            .q4_k => "Q4_K",
            .q5_k => "Q5_K",
            .q6_k => "Q6_K",
            .q8_k => "Q8_K",
            .iq2_xxs => "IQ2_XXS",
            .iq2_xs => "IQ2_XS",
            .iq3_xxs => "IQ3_XXS",
            .iq1_s => "IQ1_S",
            .iq4_nl => "IQ4_NL",
            .iq3_s => "IQ3_S",
            .iq2_s => "IQ2_S",
            .iq4_xs => "IQ4_XS",
            .i8 => "I8",
            .i16 => "I16",
            .i32 => "I32",
            .i64 => "I64",
            .f64 => "F64",
            .iq1_m => "IQ1_M",
            .bf16 => "BF16",
            .tq1_0 => "TQ1_0",
            .tq2_0 => "TQ2_0",
            .mxfp4 => "MXFP4",
            _ => "UNKNOWN",
        };
    }

    pub const BlockLayout = struct {
        elems_per_block: u64,
        bytes_per_block: u64,
    };

    pub fn blockLayout(self: GgmlType) ?BlockLayout {
        return switch (self) {
            .f32, .i32 => .{ .elems_per_block = 1, .bytes_per_block = 4 },
            .f16, .bf16, .i16 => .{ .elems_per_block = 1, .bytes_per_block = 2 },
            .f64, .i64 => .{ .elems_per_block = 1, .bytes_per_block = 8 },
            .i8 => .{ .elems_per_block = 1, .bytes_per_block = 1 },
            .q4_0 => .{ .elems_per_block = 32, .bytes_per_block = 18 },
            .q4_1 => .{ .elems_per_block = 32, .bytes_per_block = 20 },
            .q5_0 => .{ .elems_per_block = 32, .bytes_per_block = 22 },
            .q5_1 => .{ .elems_per_block = 32, .bytes_per_block = 24 },
            .q8_0 => .{ .elems_per_block = 32, .bytes_per_block = 34 },
            .q8_1 => .{ .elems_per_block = 32, .bytes_per_block = 36 },
            .q2_k => .{ .elems_per_block = 256, .bytes_per_block = 84 },
            .q3_k => .{ .elems_per_block = 256, .bytes_per_block = 110 },
            .q4_k => .{ .elems_per_block = 256, .bytes_per_block = 144 },
            .q5_k => .{ .elems_per_block = 256, .bytes_per_block = 176 },
            .q6_k => .{ .elems_per_block = 256, .bytes_per_block = 210 },
            .q8_k => .{ .elems_per_block = 256, .bytes_per_block = 292 },
            .iq2_xxs => .{ .elems_per_block = 256, .bytes_per_block = 66 },
            .iq2_xs => .{ .elems_per_block = 256, .bytes_per_block = 74 },
            .iq2_s => .{ .elems_per_block = 256, .bytes_per_block = 82 },
            .iq3_xxs => .{ .elems_per_block = 256, .bytes_per_block = 98 },
            .iq3_s => .{ .elems_per_block = 256, .bytes_per_block = 110 },
            .iq1_s => .{ .elems_per_block = 256, .bytes_per_block = 50 },
            .iq1_m => .{ .elems_per_block = 256, .bytes_per_block = 56 },
            .iq4_nl => .{ .elems_per_block = 32, .bytes_per_block = 18 },
            .iq4_xs => .{ .elems_per_block = 256, .bytes_per_block = 136 },
            .tq1_0 => .{ .elems_per_block = 256, .bytes_per_block = 54 },
            .tq2_0 => .{ .elems_per_block = 256, .bytes_per_block = 66 },
            .mxfp4 => .{ .elems_per_block = 32, .bytes_per_block = 17 },
            _ => null,
        };
    }
};

pub const ParseError = error{
    Truncated,
    InvalidMagic,
    UnsupportedVersion,
    TooManyKv,
    TooManyTensors,
    TooManyDims,
    NameTooLong,
    InvalidValueType,
    Overflow,
    BadAlignment,
    InvalidDimension,
};

pub const BoolArray = struct {
    items: [MAX_BOOL_ARRAY]bool = @splat(false),
    len: usize = 0,
};

pub const KvValue = union(enum) {
    u64_val: u64,
    i64_val: i64,
    f64_val: f64,
    bool_val: bool,
    str_val: [MAX_STR_VALUE_BYTES]u8,
    str_len: void,
    bool_array: BoolArray,
    skipped_array: u64,
};

pub const KvEntry = struct {
    key_buf: [MAX_NAME_BYTES]u8 = @splat(0),
    key_len: u16 = 0,
    tag: ValueTag = .skipped,
    u64_val: u64 = 0,
    i64_val: i64 = 0,
    f64_val: f64 = 0,
    bool_val: bool = false,
    str_buf: [MAX_STR_VALUE_BYTES]u8 = @splat(0),
    str_len: u16 = 0,
    bool_array: BoolArray = .{},
    array_len: u64 = 0,
    array_type: ValueType = .array,
    /// Byte offset of the first element in the parsed header.
    array_at: usize = 0,

    pub const ValueTag = enum {
        uint,
        int,
        float,
        bool_,
        string,
        bool_array,
        skipped,
    };

    pub fn key(self: *const KvEntry) []const u8 {
        return self.key_buf[0..self.key_len];
    }

    pub fn string(self: *const KvEntry) ?[]const u8 {
        if (self.tag != .string) return null;
        return self.str_buf[0..self.str_len];
    }
};

pub const TensorInfo = struct {
    name_buf: [MAX_NAME_BYTES]u8 = @splat(0),
    name_len: u16 = 0,
    n_dims: u8 = 0,
    dims: [MAX_DIMS]u64 = @splat(1),
    ggml_type: GgmlType = .f32,
    offset: u64 = 0,

    pub fn name(self: *const TensorInfo) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn elementCount(self: *const TensorInfo) ParseError!u64 {
        var total: u64 = 1;
        for (0..self.n_dims) |i| {
            total = std.math.mul(u64, total, self.dims[i]) catch return error.Overflow;
        }
        return total;
    }

    pub fn byteSize(self: *const TensorInfo) ParseError!?u64 {
        const layout = self.ggml_type.blockLayout() orelse return null;
        const elems = try self.elementCount();
        if (elems == 0) return 0;
        const blocks = std.math.divCeil(u64, elems, layout.elems_per_block) catch return error.Overflow;
        return std.math.mul(u64, blocks, layout.bytes_per_block) catch return error.Overflow;
    }
};

pub const TypeStat = struct {
    ggml_type: GgmlType,
    count: u32,
    bytes: u64,
};

pub const Header = struct {
    version: u32 = 0,
    tensor_count: u64 = 0,
    kv_count: u64 = 0,
    alignment: u64 = 32,
    data_offset: u64 = 0,
    kvs: [MAX_KV]KvEntry = undefined,
    kv_len: usize = 0,
    tensors: [MAX_TENSORS]TensorInfo = undefined,
    tensor_len: usize = 0,

    pub fn assertInvariants(self: *const Header) void {
        std.debug.assert(self.version == SUPPORTED_VERSION);
        std.debug.assert(self.kv_len <= MAX_KV);
        std.debug.assert(self.tensor_len <= MAX_TENSORS);
        std.debug.assert(self.alignment >= 1);
    }

    pub fn findKv(self: *const Header, k: []const u8) ?*const KvEntry {
        for (self.kvs[0..self.kv_len]) |*entry| {
            if (std.mem.eql(u8, entry.key(), k)) return entry;
        }
        return null;
    }

    pub fn getString(self: *const Header, k: []const u8) ?[]const u8 {
        const e = self.findKv(k) orelse return null;
        return e.string();
    }

    pub fn getU64(self: *const Header, k: []const u8) ?u64 {
        const e = self.findKv(k) orelse return null;
        return switch (e.tag) {
            .uint => e.u64_val,
            .int => if (e.i64_val >= 0) @intCast(e.i64_val) else null,
            else => null,
        };
    }

    pub fn getF64(self: *const Header, k: []const u8) ?f64 {
        const e = self.findKv(k) orelse return null;
        return switch (e.tag) {
            .float => e.f64_val,
            .uint => @floatFromInt(e.u64_val),
            .int => @floatFromInt(e.i64_val),
            else => null,
        };
    }

    pub fn getBoolArray(self: *const Header, k: []const u8) ?[]const bool {
        const e = self.findKv(k) orelse return null;
        if (e.tag != .bool_array) return null;
        return e.bool_array.items[0..e.bool_array.len];
    }

    /// Reads a scalar integer array out of `bytes`, the buffer this header was parsed from.
    pub fn readIntArray(self: *const Header, bytes: []const u8, k: []const u8, out: []u64) ParseError!?[]u64 {
        const e = self.findKv(k) orelse return null;
        const size: usize = switch (e.array_type) {
            .uint32, .int32 => 4,
            .uint64, .int64 => 8,
            else => return null,
        };
        if (e.array_len > out.len) return error.Overflow;
        const n: usize = @intCast(e.array_len);
        if (e.array_at > bytes.len or bytes.len - e.array_at < n * size) return error.Truncated;
        for (out[0..n], 0..) |*o, i| {
            const at = bytes[e.array_at + i * size ..];
            const negative = switch (e.array_type) {
                .int32 => std.mem.readInt(i32, at[0..4], .little) < 0,
                .int64 => std.mem.readInt(i64, at[0..8], .little) < 0,
                else => false,
            };
            if (negative) return error.Overflow;
            o.* = if (size == 4) std.mem.readInt(u32, at[0..4], .little) else std.mem.readInt(u64, at[0..8], .little);
        }
        return out[0..n];
    }

    pub fn findTensor(self: *const Header, wanted: []const u8) ?*const TensorInfo {
        for (self.tensors[0..self.tensor_len]) |*t| if (std.mem.eql(u8, t.name(), wanted)) return t;
        return null;
    }

    pub fn totalTensorBytes(self: *const Header) ParseError!u64 {
        var total: u64 = 0;
        for (self.tensors[0..self.tensor_len]) |*t| {
            if (try t.byteSize()) |bs| {
                total = std.math.add(u64, total, bs) catch return error.Overflow;
            }
        }
        return total;
    }

    pub fn collectTypeStats(self: *const Header, out: []TypeStat) ParseError!usize {
        var n: usize = 0;
        for (self.tensors[0..self.tensor_len]) |*t| {
            const bs = (try t.byteSize()) orelse 0;
            var found = false;
            for (out[0..n]) |*s| {
                if (s.ggml_type == t.ggml_type) {
                    s.count += 1;
                    s.bytes = std.math.add(u64, s.bytes, bs) catch return error.Overflow;
                    found = true;
                    break;
                }
            }
            if (!found and n < out.len) {
                out[n] = .{ .ggml_type = t.ggml_type, .count = 1, .bytes = bs };
                n += 1;
            }
        }
        return n;
    }
};

const Reader = struct {
    buf: []const u8,
    pos: usize = 0,

    fn readBytes(self: *Reader, n: usize) ParseError![]const u8 {
        const end = std.math.add(usize, self.pos, n) catch return error.Truncated;
        if (end > self.buf.len) return error.Truncated;
        const slice = self.buf[self.pos..end];
        self.pos = end;
        return slice;
    }

    fn readInt(self: *Reader, comptime T: type) ParseError!T {
        const raw = try self.readBytes(@sizeOf(T));
        return std.mem.readInt(T, raw[0..@sizeOf(T)], .little);
    }

    fn readF32(self: *Reader) ParseError!f32 {
        return @bitCast(try self.readInt(u32));
    }

    fn readF64(self: *Reader) ParseError!f64 {
        return @bitCast(try self.readInt(u64));
    }

    fn readString(self: *Reader) ParseError![]const u8 {
        const len_u64 = try self.readInt(u64);
        const len = std.math.cast(usize, len_u64) orelse return error.Truncated;
        return try self.readBytes(len);
    }

    fn skipValue(self: *Reader, vt: ValueType, depth: u8) ParseError!void {
        if (depth > 32) return error.InvalidValueType;
        switch (vt) {
            .uint8, .int8, .bool_ => _ = try self.readBytes(1),
            .uint16, .int16 => _ = try self.readBytes(2),
            .uint32, .int32, .float32 => _ = try self.readBytes(4),
            .uint64, .int64, .float64 => _ = try self.readBytes(8),
            .string => _ = try self.readString(),
            .array => {
                const elem_vt: ValueType = @fromBackingInt(@intCast(try self.readInt(u32)));
                const count_u64 = try self.readInt(u64);
                const count = std.math.cast(usize, count_u64) orelse return error.Truncated;
                if (scalarSize(elem_vt)) |sz| {
                    const bytes = std.math.mul(usize, count, sz) catch return error.Overflow;
                    _ = try self.readBytes(bytes);
                } else {
                    for (0..count) |_| {
                        try self.skipValue(elem_vt, depth + 1);
                    }
                }
            },
            _ => return error.InvalidValueType,
        }
    }
};

fn scalarSize(vt: ValueType) ?usize {
    return switch (vt) {
        .uint8, .int8, .bool_ => 1,
        .uint16, .int16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64 => 8,
        else => null,
    };
}

pub fn parseInto(bytes: []const u8, out: *Header) ParseError!void {
    var r = Reader{ .buf = bytes };
    const magic = try r.readBytes(4);
    if (!std.mem.eql(u8, magic, MAGIC)) return error.InvalidMagic;

    const version = try r.readInt(u32);
    if (version != SUPPORTED_VERSION) return error.UnsupportedVersion;

    const tensor_count = try r.readInt(u64);
    const kv_count = try r.readInt(u64);
    if (kv_count > MAX_KV) return error.TooManyKv;
    if (tensor_count > MAX_TENSORS) return error.TooManyTensors;

    out.version = version;
    out.tensor_count = tensor_count;
    out.kv_count = kv_count;
    out.alignment = 32;
    out.kv_len = 0;
    out.tensor_len = 0;

    for (0..@intCast(kv_count)) |_| {
        const k = try r.readString();
        const vt: ValueType = @fromBackingInt(@intCast(try r.readInt(u32)));
        var entry = KvEntry{};
        if (k.len > MAX_NAME_BYTES) {
            try r.skipValue(vt, 0);
            continue;
        }
        @memcpy(entry.key_buf[0..k.len], k);
        entry.key_len = @intCast(k.len);

        switch (vt) {
            .uint8 => {
                entry.tag = .uint;
                entry.u64_val = try r.readInt(u8);
            },
            .uint16 => {
                entry.tag = .uint;
                entry.u64_val = try r.readInt(u16);
            },
            .uint32 => {
                entry.tag = .uint;
                entry.u64_val = try r.readInt(u32);
            },
            .uint64 => {
                entry.tag = .uint;
                entry.u64_val = try r.readInt(u64);
            },
            .int8 => {
                entry.tag = .int;
                entry.i64_val = try r.readInt(i8);
            },
            .int16 => {
                entry.tag = .int;
                entry.i64_val = try r.readInt(i16);
            },
            .int32 => {
                entry.tag = .int;
                entry.i64_val = try r.readInt(i32);
            },
            .int64 => {
                entry.tag = .int;
                entry.i64_val = try r.readInt(i64);
            },
            .float32 => {
                entry.tag = .float;
                entry.f64_val = try r.readF32();
            },
            .float64 => {
                entry.tag = .float;
                entry.f64_val = try r.readF64();
            },
            .bool_ => {
                entry.tag = .bool_;
                entry.bool_val = (try r.readInt(u8)) != 0;
            },
            .string => {
                const sv = try r.readString();
                if (sv.len <= MAX_STR_VALUE_BYTES) {
                    entry.tag = .string;
                    @memcpy(entry.str_buf[0..sv.len], sv);
                    entry.str_len = @intCast(sv.len);
                } else {
                    entry.tag = .skipped;
                }
            },
            .array => {
                const elem_vt: ValueType = @fromBackingInt(@intCast(try r.readInt(u32)));
                const count_u64 = try r.readInt(u64);
                const count = std.math.cast(usize, count_u64) orelse return error.Truncated;
                entry.array_type = elem_vt;
                entry.array_at = r.pos;
                if (elem_vt == .bool_ and count <= MAX_BOOL_ARRAY) {
                    entry.tag = .bool_array;
                    entry.bool_array.len = count;
                    const raw = try r.readBytes(count);
                    for (raw, 0..) |b, i| {
                        entry.bool_array.items[i] = b != 0;
                    }
                } else if (scalarSize(elem_vt)) |sz| {
                    const skip = std.math.mul(usize, count, sz) catch return error.Overflow;
                    _ = try r.readBytes(skip);
                    entry.tag = .skipped;
                    entry.array_len = count_u64;
                } else {
                    for (0..count) |_| {
                        try r.skipValue(elem_vt, 0);
                    }
                    entry.tag = .skipped;
                    entry.array_len = count_u64;
                }
            },
            _ => return error.InvalidValueType,
        }

        if (out.kv_len < MAX_KV) {
            out.kvs[out.kv_len] = entry;
            out.kv_len += 1;
        }
    }

    if (out.getU64("general.alignment")) |a| {
        if (a == 0) return error.BadAlignment;
        out.alignment = a;
    }

    for (0..@intCast(tensor_count)) |_| {
        const tname = try r.readString();
        if (tname.len > MAX_NAME_BYTES) return error.NameTooLong;
        const n_dims = try r.readInt(u32);
        if (n_dims == 0) return error.InvalidDimension;
        if (n_dims > MAX_DIMS) return error.TooManyDims;

        var info = TensorInfo{};
        @memcpy(info.name_buf[0..tname.len], tname);
        info.name_len = @intCast(tname.len);
        info.n_dims = @intCast(n_dims);
        for (0..@intCast(n_dims)) |i| {
            info.dims[i] = try r.readInt(u64);
            if (info.dims[i] == 0 or info.dims[i] > std.math.maxInt(i64)) return error.InvalidDimension;
        }
        info.ggml_type = @fromBackingInt(@intCast(try r.readInt(u32)));
        info.offset = try r.readInt(u64);
        _ = try info.elementCount();

        out.tensors[out.tensor_len] = info;
        out.tensor_len += 1;
    }

    const pos_u64: u64 = @intCast(r.pos);
    const rem = pos_u64 % out.alignment;
    out.data_offset = if (rem == 0) pos_u64 else std.math.add(u64, pos_u64, out.alignment - rem) catch return error.Overflow;
    for (out.tensors[0..out.tensor_len]) |*t| {
        const start = std.math.add(u64, out.data_offset, t.offset) catch return error.Overflow;
        _ = std.math.add(u64, start, (try t.byteSize()) orelse 0) catch return error.Overflow;
    }
    out.assertInvariants();
}

test "parse synthetic GGUF v3 header with bool array and IQ3_S tensor" {
    var buf: [512]u8 = undefined;
    var fbs = std.Io.Writer.fixed(&buf);
    try fbs.writeAll("GGUF");
    try fbs.writeInt(u32, 3, .little);
    try fbs.writeInt(u64, 1, .little);
    try fbs.writeInt(u64, 2, .little);

    const k1 = "general.architecture";
    try fbs.writeInt(u64, k1.len, .little);
    try fbs.writeAll(k1);
    try fbs.writeInt(u32, @backingInt(ValueType.string), .little);
    const v1 = "sample";
    try fbs.writeInt(u64, v1.len, .little);
    try fbs.writeAll(v1);

    const k2 = "sample.attention.sliding_window_pattern";
    try fbs.writeInt(u64, k2.len, .little);
    try fbs.writeAll(k2);
    try fbs.writeInt(u32, @backingInt(ValueType.array), .little);
    try fbs.writeInt(u32, @backingInt(ValueType.bool_), .little);
    try fbs.writeInt(u64, 4, .little);
    try fbs.writeAll(&[_]u8{ 1, 1, 1, 0 });

    const tn = "blk.0.attn_q.weight";
    try fbs.writeInt(u64, tn.len, .little);
    try fbs.writeAll(tn);
    try fbs.writeInt(u32, 2, .little);
    try fbs.writeInt(u64, 6656, .little);
    try fbs.writeInt(u64, 4096, .little);
    try fbs.writeInt(u32, @backingInt(GgmlType.iq3_s), .little);
    try fbs.writeInt(u64, 0, .little);

    const header = try std.testing.allocator.create(Header);
    defer std.testing.allocator.destroy(header);
    try parseInto(fbs.buffered(), header);

    try std.testing.expectEqualStrings("sample", header.getString("general.architecture").?);
    const pat = header.getBoolArray("sample.attention.sliding_window_pattern").?;
    try std.testing.expectEqual(@as(usize, 4), pat.len);
    try std.testing.expect(pat[0] and pat[1] and pat[2] and !pat[3]);
    try std.testing.expectEqual(@as(usize, 1), header.tensor_len);
    const sz = (try header.tensors[0].byteSize()).?;
    try std.testing.expectEqual(@as(u64, (6656 * 4096 / 256) * 110), sz);
}

test "reject bad magic and unsupported version" {
    const header = try std.testing.allocator.create(Header);
    defer std.testing.allocator.destroy(header);
    try std.testing.expectError(error.InvalidMagic, parseInto("BAD!\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00", header));
    try std.testing.expectError(error.UnsupportedVersion, parseInto("GGUF\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00", header));
}

test "every incomplete tensor header fails and invalid extents cannot wrap" {
    const t = std.testing;
    const h = try t.allocator.create(Header);
    defer t.allocator.destroy(h);
    var buf: [128]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try w.writeAll(MAGIC);
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 1, .little);
    try w.writeInt(u64, 0, .little);
    try w.writeInt(u64, 1, .little);
    try w.writeAll("x");
    try w.writeInt(u32, 2, .little);
    const dim = w.buffered().len;
    try w.writeInt(u64, 8, .little);
    try w.writeInt(u64, 3, .little);
    try w.writeInt(u32, 0, .little);
    try w.writeInt(u64, 0, .little);
    const bytes = w.buffered();
    try parseInto(bytes, h);
    for (0..bytes.len) |cut| try t.expectError(error.Truncated, parseInto(bytes[0..cut], h));
    buf[0] = 0;
    try t.expectError(error.InvalidMagic, parseInto(bytes, h));
    buf[0] = 'G';
    for ([_]u64{ 0, std.math.maxInt(u64) }) |invalid| {
        std.mem.writeInt(u64, buf[dim..][0..8], invalid, .little);
        try t.expectError(error.InvalidDimension, parseInto(bytes, h));
    }
    for ([_]u64{ std.math.maxInt(i64), 1 << 61 }) |large| {
        std.mem.writeInt(u64, buf[dim..][0..8], large, .little);
        try t.expectError(error.Overflow, parseInto(bytes, h));
    }
}
