//! A GGUF model split over several files: header parsing, tensor lookup by name and positional reads.
const std = @import("std");
const gguf = @import("gguf.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const HEADER_BYTES = 32 << 20;

pub const Located = struct {
    shard: usize,
    info: *const gguf.TensorInfo,
    /// Absolute file offset.
    offset: u64,
    bytes: u64,
};

pub const Shards = struct {
    gpa: Allocator,
    io: Io,
    files: []Io.File,
    headers: []gguf.Header,
    /// Header bytes of the first shard, which holds the metadata and tokenizer.
    meta: []u8,

    /// `path` is the first shard; its siblings are found through `split.count` and the `-00001-of-0000N` suffix.
    pub fn open(gpa: Allocator, io: Io, path: []const u8) !Shards {
        const meta = try gpa.alloc(u8, HEADER_BYTES);
        errdefer gpa.free(meta);
        const first = try Io.Dir.cwd().openFile(io, path, .{});
        var opened: usize = 0;
        var files: []Io.File = &.{};
        errdefer {
            if (opened == 0) first.close(io);
            for (files[0..opened]) |f| f.close(io);
            gpa.free(files);
        }
        const n_meta = try first.readPositionalAll(io, meta, 0);
        var headers = try gpa.alloc(gguf.Header, 1);
        errdefer gpa.free(headers);
        try gguf.parseInto(meta[0..n_meta], &headers[0]);
        const n: usize = @intCast(headers[0].getU64("split.count") orelse 1);
        if (n == 0 or n > 99) return error.InvalidShardCount;
        if ((headers[0].getU64("split.no") orelse 0) != 0) return error.NotFirstShard;
        headers = try gpa.realloc(headers, n);
        files = try gpa.alloc(Io.File, n);
        files[0] = first;
        opened = 1;
        if (n > 1) {
            const buf = try gpa.alloc(u8, HEADER_BYTES);
            defer gpa.free(buf);
            for (1..n) |i| {
                const name = try siblingPath(gpa, path, i, n);
                defer gpa.free(name);
                files[i] = try Io.Dir.cwd().openFile(io, name, .{});
                opened += 1;
                const got = try files[i].readPositionalAll(io, buf, 0);
                try gguf.parseInto(buf[0..got], &headers[i]);
                if (headers[i].getU64("split.no") != i or headers[i].getU64("split.count") != n) return error.ShardMismatch;
            }
        }
        return .{ .gpa = gpa, .io = io, .files = files, .headers = headers, .meta = meta };
    }

    pub fn close(self: *Shards) void {
        for (self.files) |f| f.close(self.io);
        self.gpa.free(self.files);
        self.gpa.free(self.headers);
        self.gpa.free(self.meta);
        self.* = undefined;
    }

    pub fn find(self: *const Shards, name: []const u8) !Located {
        for (self.headers, 0..) |*h, i| if (h.findTensor(name)) |t| return .{
            .shard = i,
            .info = t,
            .offset = h.data_offset + t.offset,
            .bytes = (try t.byteSize()) orelse return error.UnsupportedQuant,
        };
        std.debug.print("missing tensor {s}\n", .{name});
        return error.MissingTensor;
    }

    /// Finds a tensor and checks its shape (`dims[0]` is the contiguous dimension, trailing ones are 1).
    pub fn expect(self: *const Shards, name: []const u8, dims: []const u64) !Located {
        const t = try self.find(name);
        for (t.info.dims, 0..) |d, i| if (d != (if (i < dims.len) dims[i] else 1)) {
            std.debug.print("{s} has shape {any}, expected {any}\n", .{ name, t.info.dims, dims });
            return error.UnsupportedShape;
        };
        return t;
    }

    pub fn read(self: *const Shards, t: Located, off: u64, out: []u8) !void {
        if (off + out.len > t.bytes) return error.OutOfRange;
        if (try self.files[t.shard].readPositionalAll(self.io, out, t.offset + off) != out.len) return error.Truncated;
    }
};

/// Replaces the shard number in `…-00001-of-0000N.gguf`.
pub fn siblingPath(gpa: Allocator, path: []const u8, i: usize, n: usize) ![]u8 {
    var buf: [32]u8 = undefined;
    const tail = try std.fmt.bufPrint(&buf, "-{d:0>5}-of-{d:0>5}.gguf", .{ 1, n });
    if (!std.mem.endsWith(u8, path, tail)) return error.InvalidShardName;
    return std.fmt.allocPrint(gpa, "{s}-{d:0>5}-of-{d:0>5}.gguf", .{ path[0 .. path.len - tail.len], i + 1, n });
}

test "shard sibling names" {
    const gpa = std.testing.allocator;
    const p = try siblingPath(gpa, "x/model-00001-of-00003.gguf", 2, 3);
    defer gpa.free(p);
    try std.testing.expectEqualStrings("x/model-00003-of-00003.gguf", p);
    try std.testing.expectError(error.InvalidShardName, siblingPath(gpa, "x/model.gguf", 1, 2));
}
