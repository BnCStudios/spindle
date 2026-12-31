//! Finds GGUF files on model hubs and reads their headers with range requests, without the weights.
const std = @import("std");
const gguf = @import("format/gguf.zig");
const shards = @import("format/shards.zig");
const spec = @import("models/spec.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;

/// First read of a header, `bytes=0-1048575`. A tokenizer often makes it longer, and then more follows.
pub const FIRST_READ = 1 << 20;
const NEXT_READ = 4 << 20;
const JSON_LIMIT = 32 << 20;

pub const Vendor = enum { hf, modelscope };

pub const Repo = struct { id: []const u8, downloads: u64 = 0 };
pub const File = struct { path: []const u8, bytes: u64 };
/// A model file, or the first one of a split model.
pub const Candidate = struct {
    path: []const u8,
    /// Of all shards.
    bytes: u64,
    shards: usize = 1,
    /// All shards are there.
    complete: bool = true,
};

// --- requests ------------------------------------------------------------------------------------------------------------

fn encode(w: *Io.Writer, text: []const u8, keep_slashes: bool) !void {
    for (text) |c| switch (c) {
        'a'...'z', 'A'...'Z', '0'...'9', '-', '.', '_', '~' => try w.writeByte(c),
        '/' => if (keep_slashes) try w.writeByte(c) else try w.writeAll("%2F"),
        else => try w.print("%{X:0>2}", .{c}),
    };
}

pub fn searchUrl(arena: Allocator, vendor: Vendor, query: []const u8, limit: usize) ![]const u8 {
    var w = Io.Writer.Allocating.init(arena);
    const o = &w.writer;
    switch (vendor) {
        .hf => {
            try o.writeAll("https://huggingface.co/api/models?search=");
            try encode(o, query, false);
            try o.print("&filter=gguf&sort=downloads&direction=-1&limit={d}", .{limit});
        },
        .modelscope => {
            try o.writeAll("https://www.modelscope.cn/openapi/v1/models?search=");
            try encode(o, query, false);
            // There is no filter by format.
            if (std.ascii.findIgnoreCase(query, "gguf") == null) try o.writeAll("%20gguf");
            try o.print("&sort=downloads&page_size={d}&page_number=1", .{limit});
        },
    }
    return w.written();
}

pub fn filesUrl(arena: Allocator, vendor: Vendor, repo: []const u8) ![]const u8 {
    var w = Io.Writer.Allocating.init(arena);
    const o = &w.writer;
    try o.writeAll(switch (vendor) {
        .hf => "https://huggingface.co/api/models/",
        .modelscope => "https://www.modelscope.cn/api/v1/models/",
    });
    try encode(o, repo, true);
    try o.writeAll(switch (vendor) {
        .hf => "/tree/main?recursive=true",
        .modelscope => "/repo/files?Revision=master&Recursive=true",
    });
    return w.written();
}

pub fn downloadUrl(arena: Allocator, vendor: Vendor, repo: []const u8, path: []const u8) ![]const u8 {
    var w = Io.Writer.Allocating.init(arena);
    const o = &w.writer;
    try o.writeAll(switch (vendor) {
        .hf => "https://huggingface.co/",
        .modelscope => "https://www.modelscope.cn/models/",
    });
    try encode(o, repo, true);
    try o.writeAll(switch (vendor) {
        .hf => "/resolve/main/",
        .modelscope => "/resolve/master/",
    });
    try encode(o, path, true);
    return w.written();
}

// --- answers -------------------------------------------------------------------------------------------------------------

fn parse(comptime T: type, arena: Allocator, json: []const u8) error{ InvalidHubResponse, OutOfMemory }!T {
    return std.json.parseFromSliceLeaky(T, arena, json, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch |e| switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidHubResponse,
    };
}

pub fn parseSearch(arena: Allocator, vendor: Vendor, json: []const u8) ![]Repo {
    return switch (vendor) {
        .hf => parse([]Repo, arena, json),
        .modelscope => (try parse(struct { data: struct { models: []Repo } }, arena, json)).data.models,
    };
}

pub fn parseFiles(arena: Allocator, vendor: Vendor, json: []const u8) ![]File {
    var out: std.ArrayList(File) = .empty;
    switch (vendor) {
        .hf => for (try parse([]struct { type: []const u8, path: []const u8, size: u64 = 0 }, arena, json)) |f| {
            if (std.mem.eql(u8, f.type, "file")) try out.append(arena, .{ .path = f.path, .bytes = f.size });
        },
        .modelscope => for ((try parse(struct { Data: struct { Files: []struct { Type: []const u8, Path: []const u8, Size: u64 = 0 } } }, arena, json)).Data.Files) |f| {
            if (std.mem.eql(u8, f.Type, "blob")) try out.append(arena, .{ .path = f.Path, .bytes = f.Size });
        },
    }
    return out.items;
}

const Shard = struct { stem: []const u8, no: usize, count: usize };

fn shardOf(path: []const u8) ?Shard {
    const tail = "-00001-of-00001.gguf".len;
    if (path.len < tail) return null;
    const end = path[path.len - tail ..];
    if (end[0] != '-' or !std.mem.eql(u8, end[6..10], "-of-") or !std.mem.endsWith(u8, end, ".gguf")) return null;
    for (end[1..6]) |c| if (!std.ascii.isDigit(c)) return null;
    for (end[10..15]) |c| if (!std.ascii.isDigit(c)) return null;
    const no = std.fmt.parseInt(usize, end[1..6], 10) catch return null;
    const count = std.fmt.parseInt(usize, end[10..15], 10) catch return null;
    return .{ .stem = path[0 .. path.len - tail], .no = no, .count = count };
}

/// The GGUF models among `files`, with their shards added up. Projectors of other modalities are left out.
pub fn candidates(arena: Allocator, files: []const File) ![]Candidate {
    var out: std.ArrayList(Candidate) = .empty;
    for (files) |f| {
        if (!std.ascii.endsWithIgnoreCase(f.path, ".gguf") or std.ascii.startsWithIgnoreCase(std.fs.path.basenamePosix(f.path), "mmproj")) continue;
        const first = shardOf(f.path) orelse {
            try out.append(arena, .{ .path = f.path, .bytes = f.bytes });
            continue;
        };
        if (first.no != 1) continue;
        var c = Candidate{ .path = f.path, .bytes = 0, .shards = first.count };
        var seen: usize = 0;
        for (files) |g| if (shardOf(g.path)) |s| if (s.count == first.count and s.no >= 1 and s.no <= s.count and std.mem.eql(u8, s.stem, first.stem)) {
            c.bytes += g.bytes;
            seen += 1;
        };
        c.complete = seen == first.count;
        try out.append(arena, c);
    }
    return out.items;
}

// --- reading -------------------------------------------------------------------------------------------------------------

pub const Client = struct {
    http: std.http.Client,
    /// Status of the last answer that was an error.
    status: u10 = 0,
    /// Bytes of bodies received.
    received: u64 = 0,

    pub fn init(gpa: Allocator, io: Io) Client {
        // Answers with signed locations have long headers.
        return .{ .http = .{ .allocator = gpa, .io = io, .read_buffer_size = 32 << 10 } };
    }

    pub fn deinit(c: *Client) void {
        c.http.deinit();
    }

    pub fn json(c: *Client, arena: Allocator, url: []const u8) ![]const u8 {
        var body = Io.Writer.Allocating.init(arena);
        var limited: LimitedWriter = .init(&body.writer, JSON_LIMIT);
        const r = try c.http.fetch(.{ .location = .{ .url = url }, .response_writer = &limited.writer, .headers = .{ .user_agent = .{ .override = "spindle" } } });
        c.received += body.written().len;
        if (r.status != .ok) {
            c.status = @backingInt(r.status);
            return error.HttpStatus;
        }
        return body.written();
    }

    /// Reads up to `out.len` bytes from `offset` on. Never receives more, even if the server ignores the range.
    pub fn range(c: *Client, url: []const u8, offset: u64, out: []u8) !usize {
        var buf: [64]u8 = undefined;
        const value = try std.fmt.bufPrint(&buf, "bytes={d}-{d}", .{ offset, offset + out.len - 1 });
        var req = try c.http.request(.GET, try std.Uri.parse(url), .{
            .headers = .{ .accept_encoding = .{ .override = "identity" }, .user_agent = .{ .override = "spindle" } },
            .extra_headers = &.{.{ .name = "range", .value = value }},
        });
        defer req.deinit();
        try req.sendBodiless();
        var redirect: [16 << 10]u8 = undefined;
        var res = try req.receiveHead(&redirect);
        // What is left of a body must not be read to reuse the connection: it could be the whole model.
        errdefer if (req.connection) |x| {
            x.closing = true;
        };
        if (res.head.status != .partial_content) {
            if (res.head.status != .ok) {
                c.status = @backingInt(res.head.status);
                return error.HttpStatus;
            }
            if (offset != 0) return error.RangesNotSupported;
            if (req.connection) |x| x.closing = true;
        }
        var transfer: [4096]u8 = undefined;
        const n = res.reader(&transfer).readSliceShort(out) catch return error.ReadFailed;
        c.received += n;
        return n;
    }
};

/// Fails instead of writing more than `left` bytes.
const LimitedWriter = struct {
    to: *Io.Writer,
    left: usize,
    writer: Io.Writer,

    fn init(to: *Io.Writer, limit: usize) LimitedWriter {
        return .{ .to = to, .left = limit, .writer = .{ .buffer = &.{}, .vtable = &.{ .drain = drain } } };
    }

    fn drain(w: *Io.Writer, data: []const []const u8, splat: usize) Io.Writer.Error!usize {
        const self: *LimitedWriter = @fieldParentPtr("writer", w);
        const n = Io.Writer.countSplat(data, splat);
        if (n > self.left) return error.WriteFailed;
        self.left -= n;
        try self.to.writeSplatAll(@constCast(data), splat);
        return n;
    }
};

/// Where the files of a model are.
pub const Source = union(enum) {
    remote: struct { client: *Client, vendor: Vendor, repo: []const u8 },
    local: struct { io: Io, dir: Io.Dir },
    memory: []const u8,

    fn read(s: Source, arena: Allocator, path: []const u8, offset: u64, out: []u8) !usize {
        switch (s) {
            .remote => |r| return r.client.range(try downloadUrl(arena, r.vendor, r.repo, path), offset, out),
            .local => |l| {
                const f = try l.dir.openFile(l.io, path, .{});
                defer f.close(l.io);
                return f.readPositionalAll(l.io, out, offset);
            },
            .memory => |m| {
                const n = @min(out.len, m.len -| offset);
                @memcpy(out[0..n], m[@intCast(offset)..][0..n]);
                return n;
            },
        }
    }
};

pub const Headers = struct {
    list: []gguf.Header,
    /// What the first one was parsed from.
    meta: []const u8,
};

/// Reads the headers of all shards. `arch` receives the architecture that the file names. If the engines do not know it,
/// reading ends with the first request.
pub fn readHeaders(arena: Allocator, source: Source, c: Candidate, arch: *[]const u8) !Headers {
    if (!c.complete) return error.MissingShards;
    if (c.shards == 0 or c.shards > 99) return error.InvalidShardCount;
    const list = try arena.alloc(gguf.Header, c.shards);
    var meta: []const u8 = &.{};
    for (list, 0..) |*h, i| {
        const path = if (c.shards == 1) c.path else try shards.siblingPath(arena, c.path, i, c.shards);
        const bytes = try readHeader(arena, source, path, h, i == 0);
        if (i == 0) {
            meta = bytes;
            if (h.getString("general.architecture")) |a| arch.* = try arena.dupe(u8, a);
            if (spec.detectArch(h) == .unknown) return error.UnsupportedArchitecture;
        }
        if ((h.getU64("split.count") orelse 1) != c.shards or (h.getU64("split.no") orelse 0) != i) return error.ShardMismatch;
    }
    return .{ .list = list, .meta = meta };
}

fn readHeader(arena: Allocator, source: Source, path: []const u8, h: *gguf.Header, first: bool) ![]const u8 {
    var bytes: std.ArrayList(u8) = .empty;
    var want: usize = FIRST_READ;
    while (true) {
        try bytes.ensureTotalCapacityPrecise(arena, want);
        const room = bytes.unusedCapacitySlice()[0 .. want - bytes.items.len];
        const got = try source.read(arena, path, bytes.items.len, room);
        bytes.items.len += got;
        h.kv_len = 0;
        h.tensor_len = 0;
        gguf.parseInto(bytes.items, h) catch |e| {
            if (e != error.Truncated or got < room.len or want >= gguf.MAX_HEADER_BYTES) return e;
            // The entries before the end are valid. The architecture is usually the first one.
            if (first and h.getString("general.architecture") != null and spec.detectArch(h) == .unknown) return bytes.items;
            want = @min(want + NEXT_READ, gguf.MAX_HEADER_BYTES);
            continue;
        };
        return bytes.items;
    }
}

const t = std.testing;

test "search results of both hubs" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hf = try parseSearch(a, .hf,
        \\[{"_id":"1","id":"org/sample-GGUF","likes":4,"private":false,"downloads":51404,"tags":["gguf"],"modelId":"org/sample-GGUF"},{"id":"org/other"}]
    );
    try t.expectEqual(2, hf.len);
    try t.expectEqualStrings("org/sample-GGUF", hf[0].id);
    try t.expectEqual(51404, hf[0].downloads);
    const ms = try parseSearch(a, .modelscope,
        \\{"success":true,"data":{"models":[{"id":"org/sample-GGUF","display_name":"x","downloads":7,"file_size":1}],"total_count":1}}
    );
    try t.expectEqual(1, ms.len);
    try t.expectEqual(7, ms[0].downloads);
    try t.expectError(error.InvalidHubResponse, parseSearch(a, .hf, "{\"error\":\"no\"}"));
    try t.expectError(error.InvalidHubResponse, parseSearch(a, .modelscope, "<html>"));
}

test "file lists of both hubs, with shards added up" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hf = try candidates(a, try parseFiles(a, .hf,
        \\[{"type":"directory","path":"Q4","size":0},{"type":"file","path":"README.md","size":9},
        \\{"type":"file","path":"mmproj-F16.gguf","size":5},
        \\{"type":"file","path":"Q4/m-00002-of-00003.gguf","size":20,"lfs":{"size":20}},{"type":"file","path":"Q4/m-00001-of-00003.gguf","size":1},
        \\{"type":"file","path":"Q4/m-00003-of-00003.gguf","size":300},{"type":"file","path":"Q8/m-00001-of-00002.gguf","size":4},
        \\{"type":"file","path":"m-Q2.gguf","size":7205246144}]
    ));
    try t.expectEqual(3, hf.len);
    try t.expectEqualDeep(Candidate{ .path = "Q4/m-00001-of-00003.gguf", .bytes = 321, .shards = 3 }, hf[0]);
    try t.expect(!hf[1].complete);
    try t.expectEqualDeep(Candidate{ .path = "m-Q2.gguf", .bytes = 7205246144 }, hf[2]);
    const ms = try candidates(a, try parseFiles(a, .modelscope,
        \\{"Code":200,"Data":{"Files":[{"Name":"x","Path":"x","Size":0,"Type":"tree"},{"Path":"m-Q4.gguf","Size":77,"Type":"blob","IsLFS":true}]}}
    ));
    try t.expectEqual(1, ms.len);
    try t.expectEqual(77, ms[0].bytes);
}

test "URLs are escaped" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqualStrings("https://huggingface.co/api/models?search=a%20b%26c&filter=gguf&sort=downloads&direction=-1&limit=10", try searchUrl(a, .hf, "a b&c", 10));
    try t.expectEqualStrings("https://www.modelscope.cn/openapi/v1/models?search=a%2Fb%20gguf&sort=downloads&page_size=5&page_number=1", try searchUrl(a, .modelscope, "a/b", 5));
    try t.expectEqualStrings("https://huggingface.co/api/models/o/r/tree/main?recursive=true", try filesUrl(a, .hf, "o/r"));
    try t.expectEqualStrings("https://huggingface.co/o/r/resolve/main/d/x%23y.gguf", try downloadUrl(a, .hf, "o/r", "d/x#y.gguf"));
    try t.expectEqualStrings("https://www.modelscope.cn/models/o/r/resolve/master/x.gguf", try downloadUrl(a, .modelscope, "o/r", "x.gguf"));
}

test "a header that is longer than the first read is completed, but not for an unknown architecture" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]?[]const u8{ spec.Arch.dense_swa.wireName(), "sample" }) |name| {
        var w = Io.Writer.Allocating.init(a);
        const o = &w.writer;
        try o.writeAll("GGUF");
        try o.writeInt(u32, 3, .little);
        try o.writeInt(u64, 0, .little);
        try o.writeInt(u64, 2, .little);
        for ([_][]const u8{ "general.architecture", name.? }, 0..) |s, i| {
            if (i == 1) try o.writeInt(u32, @backingInt(gguf.ValueType.string), .little);
            try o.writeInt(u64, s.len, .little);
            try o.writeAll(s);
        }
        try o.writeInt(u64, 1, .little);
        try o.writeAll("x");
        try o.writeInt(u32, @backingInt(gguf.ValueType.array), .little);
        try o.writeInt(u32, @backingInt(gguf.ValueType.uint8), .little);
        try o.writeInt(u64, 3 * FIRST_READ, .little);
        try o.splatByteAll(0, 3 * FIRST_READ);
        var arch: []const u8 = "";
        const got = readHeaders(a, .{ .memory = w.written() }, .{ .path = "m.gguf", .bytes = w.written().len }, &arch);
        try t.expectEqualStrings(name.?, arch);
        if (spec.Arch.dense_swa.wireName().?.ptr == name.?.ptr) try t.expectEqual(2, (try got).list[0].kv_len) else try t.expectError(error.UnsupportedArchitecture, got);
        // A file that ends early is an error, not an endless loop.
        if (spec.Arch.dense_swa.wireName().?.ptr == name.?.ptr) try t.expectError(error.Truncated, readHeaders(a, .{ .memory = w.written()[0 .. 2 * FIRST_READ] }, .{ .path = "m.gguf", .bytes = 0 }, &arch));
    }
}
