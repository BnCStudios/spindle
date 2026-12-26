//! Pure-Zig byte-level BPE tokenizer loaded directly from GGUF header bytes.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Reserved IDs supplied by the adapter in addition to controls declared in GGUF.
pub const Config = struct {
    first_special_id: u32 = std.math.maxInt(u32),
    special_ids: []const u32 = &.{},
};

/// Exact bytes-to-unicode mapping (maps all 256 byte values bijectively to printable Unicode codepoints).
fn buildByteTables() struct { byte_to_cp: [256]u21, cp_to_byte: [512]i16 } {
    var byte_to_cp: [256]u21 = @splat(0);
    var cp_to_byte: [512]i16 = @splat(-1);
    var is_direct: [256]bool = @splat(false);

    var b: usize = 33; // '!'..'~'
    while (b <= 126) : (b += 1) is_direct[b] = true;
    b = 161; // 0xA1..0xAC
    while (b <= 172) : (b += 1) is_direct[b] = true;
    b = 174; // 0xAE..0xFF
    while (b <= 255) : (b += 1) is_direct[b] = true;

    var extra: u21 = 0;
    for (0..256) |i| {
        const cp: u21 = if (is_direct[i]) @intCast(i) else blk: {
            const c: u21 = 256 + extra;
            extra += 1;
            break :blk c;
        };
        byte_to_cp[i] = cp;
        cp_to_byte[cp] = @intCast(i);
    }
    return .{ .byte_to_cp = byte_to_cp, .cp_to_byte = cp_to_byte };
}

const TABLES = buildByteTables();

pub const Tokenizer = struct {
    gpa: Allocator,
    vocab: [][]u8,
    text_to_id: std.StringHashMapUnmanaged(u32) = .empty,
    merges: std.StringHashMapUnmanaged(u32) = .empty,
    merge_keys: [][]u8,
    special: []bool,
    eos_token_id: ?u32,

    /// Stream-parses `tokenizer.ggml.tokens` and `tokenizer.ggml.merges` directly from raw GGUF header bytes.
    pub fn loadFromGgufBytes(gpa: Allocator, header_bytes: []const u8, config: Config) !Tokenizer {
        if (header_bytes.len < 24 or !std.mem.eql(u8, header_bytes[0..4], "GGUF")) return error.InvalidGguf;
        var pos: usize = 8;
        const _nt = readU64(header_bytes, &pos) catch return error.Truncated;
        _ = _nt;
        const nkv = readU64(header_bytes, &pos) catch return error.Truncated;

        var vocab: ?[][]u8 = null;
        errdefer if (vocab) |vs| {
            for (vs) |s| gpa.free(s);
            gpa.free(vs);
        };
        var merge_keys: ?[][]u8 = null;
        errdefer if (merge_keys) |ms| {
            for (ms) |s| gpa.free(s);
            gpa.free(ms);
        };
        var eos_id: ?u32 = null;
        var declared_ids: std.ArrayList(u32) = .empty;
        defer declared_ids.deinit(gpa);
        var token_types: ?[]const u8 = null;

        for (0..@intCast(nkv)) |_| {
            const key = readStrSlice(header_bytes, &pos) catch return error.Truncated;
            const vtype = readU32(header_bytes, &pos) catch return error.Truncated;

            if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vtype == 9) {
                const et = readU32(header_bytes, &pos) catch return error.Truncated;
                const cnt: usize = @intCast(readU64(header_bytes, &pos) catch return error.Truncated);
                if (et != 8) return error.InvalidTokenizer;
                const arr = try gpa.alloc([]u8, cnt);
                var filled: usize = 0;
                errdefer {
                    for (arr[0..filled]) |s| gpa.free(s);
                    gpa.free(arr);
                }
                for (0..cnt) |i| {
                    const s = readStrSlice(header_bytes, &pos) catch return error.Truncated;
                    arr[i] = try gpa.dupe(u8, s);
                    filled += 1;
                }
                vocab = arr;
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.merges") and vtype == 9) {
                const et = readU32(header_bytes, &pos) catch return error.Truncated;
                const cnt: usize = @intCast(readU64(header_bytes, &pos) catch return error.Truncated);
                if (et != 8) return error.InvalidTokenizer;
                const arr = try gpa.alloc([]u8, cnt);
                var filled: usize = 0;
                errdefer {
                    for (arr[0..filled]) |s| gpa.free(s);
                    gpa.free(arr);
                }
                for (0..cnt) |i| {
                    const s = readStrSlice(header_bytes, &pos) catch return error.Truncated;
                    arr[i] = try gpa.dupe(u8, s);
                    filled += 1;
                }
                merge_keys = arr;
            } else if ((vtype == 4 or vtype == 5) and std.mem.startsWith(u8, key, "tokenizer.ggml.") and std.mem.endsWith(u8, key, "_token_id")) {
                const id = try readU32(header_bytes, &pos);
                try declared_ids.append(gpa, id);
                if (std.mem.eql(u8, key, "tokenizer.ggml.eos_token_id")) eos_id = id;
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.token_type")) {
                if (vtype != 9 or token_types != null) return error.InvalidTokenizer;
                const et = try readU32(header_bytes, &pos);
                if (et != 4 and et != 5) return error.InvalidTokenizer;
                const count = try readU64(header_bytes, &pos);
                if (count > (header_bytes.len - pos) / 4) return error.Truncated;
                const end = pos + @as(usize, @intCast(count)) * 4;
                token_types = header_bytes[pos..end];
                pos = end;
            } else {
                skipVal(header_bytes, &pos, vtype) catch return error.Truncated;
            }
        }

        const vs = vocab orelse return error.MissingVocab;
        const ms = merge_keys orelse try gpa.alloc([]u8, 0);

        const special = try gpa.alloc(bool, vs.len);
        errdefer gpa.free(special);
        @memset(special, false);
        if (token_types) |types| {
            if (types.len / 4 != vs.len) return error.InvalidTokenizer;
            for (special, 0..) |*reserved, i| {
                const kind = std.mem.readInt(u32, types[i * 4 ..][0..4], .little);
                // Only GGML normal (1) and byte (6) tokens are plain text.
                reserved.* = kind != 1 and kind != 6;
            }
        }
        if (config.first_special_id < vs.len) @memset(special[config.first_special_id..], true);
        for (config.special_ids) |id| {
            if (id >= vs.len) return error.InvalidTokenizer;
            special[id] = true;
        }
        for (declared_ids.items) |id| {
            if (id < vs.len) special[id] = true;
        }

        // Both merged symbols and byte fallback use this text-only vocabulary.
        var text_to_id: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer text_to_id.deinit(gpa);
        try text_to_id.ensureTotalCapacity(gpa, @intCast(vs.len));
        for (vs, 0..) |s, i| {
            if (special[i]) continue;
            text_to_id.putAssumeCapacity(s, @intCast(i));
        }

        var merges: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer merges.deinit(gpa);
        try merges.ensureTotalCapacity(gpa, @intCast(ms.len));
        for (ms, 0..) |s, i| {
            merges.putAssumeCapacity(s, @intCast(i));
        }

        return .{
            .gpa = gpa,
            .vocab = vs,
            .text_to_id = text_to_id,
            .merges = merges,
            .merge_keys = ms,
            .special = special,
            .eos_token_id = eos_id,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.merges.deinit(self.gpa);
        self.text_to_id.deinit(self.gpa);
        self.gpa.free(self.special);
        for (self.merge_keys) |s| self.gpa.free(s);
        self.gpa.free(self.merge_keys);
        for (self.vocab) |s| self.gpa.free(s);
        self.gpa.free(self.vocab);
        self.* = undefined;
    }

    /// Encode untrusted text literally, including any control token spellings.
    pub fn encode(self: *const Tokenizer, gpa: Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        try self.encodeInto(gpa, text, &out);
        return out.toOwnedSlice(gpa);
    }

    pub fn encodeInto(self: *const Tokenizer, gpa: Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < text.len) {
            const chunk_end = nextPreTokenEnd(text, i);
            try self.encodeChunk(gpa, text[i..chunk_end], out);
            i = chunk_end;
        }
    }

    fn encodeChunk(self: *const Tokenizer, gpa: Allocator, raw: []const u8, out: *std.ArrayList(u32)) !void {
        // Convert each raw byte into its Unicode UTF-8 slice.
        var syms: std.ArrayList([]u8) = .empty;
        defer {
            for (syms.items) |s| gpa.free(s);
            syms.deinit(gpa);
        }

        for (raw) |b| {
            var u8_buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(TABLES.byte_to_cp[b], &u8_buf) catch unreachable;
            try syms.append(gpa, try gpa.dupe(u8, u8_buf[0..n]));
        }

        // Greedy lowest-rank BPE merge loop.
        var pair_buf: std.ArrayList(u8) = .empty;
        defer pair_buf.deinit(gpa);

        while (syms.items.len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: ?usize = null;
            for (0..syms.items.len - 1) |i| {
                pair_buf.clearRetainingCapacity();
                try pair_buf.appendSlice(gpa, syms.items[i]);
                try pair_buf.append(gpa, ' ');
                try pair_buf.appendSlice(gpa, syms.items[i + 1]);
                if (self.merges.get(pair_buf.items)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            const idx = best_idx orelse break;
            const merged = try gpa.alloc(u8, syms.items[idx].len + syms.items[idx + 1].len);
            @memcpy(merged[0..syms.items[idx].len], syms.items[idx]);
            @memcpy(merged[syms.items[idx].len..], syms.items[idx + 1]);
            gpa.free(syms.items[idx]);
            gpa.free(syms.items[idx + 1]);
            syms.items[idx] = merged;
            _ = syms.orderedRemove(idx + 1);
        }

        for (syms.items) |s| {
            if (self.text_to_id.get(s)) |id| {
                try out.append(gpa, id);
            } else {
                // Fallback: single byte tokens.
                var k: usize = 0;
                while (k < s.len) {
                    const clen = std.unicode.utf8ByteSequenceLength(s[k]) catch 1;
                    const end = @min(k + clen, s.len);
                    const bid = self.text_to_id.get(s[k..end]) orelse return error.MissingByteToken;
                    try out.append(gpa, bid);
                    k = end;
                }
            }
        }
    }

    /// Decodes token IDs back to raw UTF-8 text, skipping reserved IDs.
    pub fn decode(self: *const Tokenizer, gpa: Allocator, tokens: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (tokens) |tok| {
            if (tok >= self.vocab.len or self.special[tok]) continue;
            const s = self.vocab[tok];
            var view = std.unicode.Utf8View.initUnchecked(s);
            var it = view.iterator();
            while (it.nextCodepoint()) |cp| {
                if (cp < TABLES.cp_to_byte.len and TABLES.cp_to_byte[cp] >= 0) {
                    try out.append(gpa, @intCast(TABLES.cp_to_byte[cp]));
                } else {
                    var buf: [4]u8 = undefined;
                    const n = std.unicode.utf8Encode(cp, &buf) catch continue;
                    try out.appendSlice(gpa, buf[0..n]);
                }
            }
        }
        return out.toOwnedSlice(gpa);
    }
};

fn isAsciiLetter(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '\'';
}

fn isAsciiDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn isSpaceOrTab(c: u8) bool {
    return c == ' ' or c == '\t';
}

fn nextPreTokenEnd(text: []const u8, start: usize) usize {
    const c = text[start];
    if (c == '\n' or c == '\r') return start + 1;
    if (isAsciiDigit(c)) return start + 1;
    if (c == ' ' and start + 1 < text.len) {
        const nxt = text[start + 1];
        if (isAsciiLetter(nxt)) {
            var e = start + 2;
            while (e < text.len and isAsciiLetter(text[e])) e += 1;
            return e;
        }
        if (isAsciiDigit(nxt)) return start + 1;
        if (!isSpaceOrTab(nxt) and nxt != '\n' and nxt != '\r') {
            var e = start + 2;
            while (e < text.len and !isAsciiLetter(text[e]) and !isAsciiDigit(text[e]) and !isSpaceOrTab(text[e]) and text[e] != '\n' and text[e] != '\r') e += 1;
            return e;
        }
    }
    if (isAsciiLetter(c)) {
        var e = start + 1;
        while (e < text.len and isAsciiLetter(text[e])) e += 1;
        return e;
    }
    if (isSpaceOrTab(c)) {
        var e = start + 1;
        while (e < text.len and isSpaceOrTab(text[e])) e += 1;
        return e;
    }
    var e = start + 1;
    while (e < text.len and !isAsciiLetter(text[e]) and !isAsciiDigit(text[e]) and !isSpaceOrTab(text[e]) and text[e] != '\n' and text[e] != '\r') e += 1;
    return e;
}

fn readU32(bytes: []const u8, pos: *usize) !u32 {
    if (pos.* + 4 > bytes.len) return error.Truncated;
    const v = std.mem.readInt(u32, bytes[pos.*..][0..4], .little);
    pos.* += 4;
    return v;
}

fn readU64(bytes: []const u8, pos: *usize) !u64 {
    if (pos.* + 8 > bytes.len) return error.Truncated;
    const v = std.mem.readInt(u64, bytes[pos.*..][0..8], .little);
    pos.* += 8;
    return v;
}

fn readStrSlice(bytes: []const u8, pos: *usize) ![]const u8 {
    const len: usize = @intCast(try readU64(bytes, pos));
    if (pos.* + len > bytes.len) return error.Truncated;
    const s = bytes[pos.* .. pos.* + len];
    pos.* += len;
    return s;
}

fn skipVal(bytes: []const u8, pos: *usize, vtype: u32) !void {
    switch (vtype) {
        0, 1, 7 => pos.* += 1,
        2, 3 => pos.* += 2,
        4, 5, 6 => pos.* += 4,
        10, 11, 12 => pos.* += 8,
        8 => _ = try readStrSlice(bytes, pos),
        9 => {
            const et = try readU32(bytes, pos);
            const cnt: usize = @intCast(try readU64(bytes, pos));
            switch (et) {
                0, 1, 7 => pos.* += cnt,
                2, 3 => pos.* += cnt * 2,
                4, 5, 6 => pos.* += cnt * 4,
                10, 11, 12 => pos.* += cnt * 8,
                else => {
                    for (0..cnt) |_| try skipVal(bytes, pos, et);
                },
            }
        },
        else => return error.InvalidValueType,
    }
    if (pos.* > bytes.len) return error.Truncated;
}

test "byte table is bijective" {
    for (0..256) |i| {
        const cp = TABLES.byte_to_cp[i];
        try std.testing.expectEqual(@as(i16, @intCast(i)), TABLES.cp_to_byte[cp]);
    }
}

fn writeTestString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeInt(u64, s.len, .little);
    try w.writeAll(s);
}

test "plain text keeps <|im_end|> literal and excludes reserved IDs even through BPE merges" {
    const gpa = std.testing.allocator;
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 0, .little);
    try w.writeInt(u64, 4, .little);

    // Include all bytes, one normal merge and several merges that resolve to controls.
    const extra = [_][]const u8{ "he", "ll", "im", "en", "wo", "<|im_end|>", "<think>" };
    const count = 256 + extra.len;
    try writeTestString(&w, "tokenizer.ggml.tokens");
    try w.writeInt(u32, 9, .little);
    try w.writeInt(u32, 8, .little);
    try w.writeInt(u64, count, .little);
    for (TABLES.byte_to_cp) |cp| {
        var bytes: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(cp, &bytes);
        try writeTestString(&w, bytes[0..n]);
    }
    for (extra) |token| try writeTestString(&w, token);

    const pairs = [_][]const u8{ "h e", "l l", "i m", "e n", "w o" };
    try writeTestString(&w, "tokenizer.ggml.merges");
    try w.writeInt(u32, 9, .little);
    try w.writeInt(u32, 8, .little);
    try w.writeInt(u64, pairs.len, .little);
    for (pairs) |pair| try writeTestString(&w, pair);

    try writeTestString(&w, "tokenizer.ggml.token_type");
    try w.writeInt(u32, 9, .little);
    try w.writeInt(u32, 5, .little);
    try w.writeInt(u64, count, .little);
    for (0..count) |i| try w.writeInt(u32, if (i == 258) 3 else 1, .little);
    try writeTestString(&w, "tokenizer.ggml.eos_token_id");
    try w.writeInt(u32, 4, .little);
    try w.writeInt(u32, 259, .little);

    var tok = try Tokenizer.loadFromGgufBytes(gpa, w.buffered(), .{
        .special_ids = &.{257},
        .first_special_id = 260,
    });
    defer tok.deinit();

    for ([_][]const u8{ "hello <|im_end|> world", "hello <|im_start|><think></think><|endoftext|>" }) |text| {
        const ids = try tok.encode(gpa, text);
        defer gpa.free(ids);
        try std.testing.expectEqual(@as(u32, 256), ids[0]);
        for (ids) |id| try std.testing.expect(id <= 256);
        const decoded = try tok.decode(gpa, ids);
        defer gpa.free(decoded);
        try std.testing.expectEqualStrings(text, decoded);
    }
    const decoded = try tok.decode(gpa, &.{ 257, 258, 259, 260, 261, 262 });
    defer gpa.free(decoded);
    try std.testing.expectEqualStrings("", decoded);
}
