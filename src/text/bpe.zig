//! Pure-Zig byte-level BPE tokenizer loaded directly from GGUF header bytes.
const std = @import("std");
const Allocator = std.mem.Allocator;
const classOf = @import("unicode_class.zig").classOf;

/// Reserved IDs supplied by the adapter in addition to controls declared in GGUF.
pub const Config = struct {
    first_special_id: u32 = std.math.maxInt(u32),
    special_ids: []const u32 = &.{},
    split: Split = .ascii_words,
    /// A pre-token that is itself a vocabulary entry is emitted without running the merges.
    whole_chunks: bool = false,
};

/// How text is cut into pre-tokens before merging.
pub const Split = enum {
    /// Letters, digits and punctuation of ASCII; everything else counts as punctuation.
    ascii_words,
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    unicode_words,
    /// Words also end where the case goes from lower to upper, and numbers have up to three digits. With `U` for letters
    /// except a-z and `L` for letters except A-Z, and `end` for `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`:
    /// `[^\r\n\p{L}\p{N}]?U*L+end|[^\r\n\p{L}\p{N}]?U+L*end|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    cased_words,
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
    split: Split = .ascii_words,
    whole_chunks: bool = false,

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
            .split = config.split,
            .whole_chunks = config.whole_chunks,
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
            const chunk_end = switch (self.split) {
                .ascii_words => nextPreTokenEnd(text, i),
                .unicode_words => nextUnicodeWordEnd(text, i),
                .cased_words => nextCasedWordEnd(text, i),
            };
            try self.encodeChunk(gpa, text[i..chunk_end], out);
            i = chunk_end;
        }
    }

    /// Like `encodeInto`, but control-token spellings in `text` become their IDs. Only for trusted, pre-rendered text.
    pub fn encodeWithControls(self: *const Tokenizer, gpa: Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var plain: usize = 0;
        var i: usize = 0;
        while (i < text.len) : (i += 1) {
            if (text[i] != '<') continue;
            var best: ?u32 = null;
            for (self.special, 0..) |reserved, id| if (reserved and std.mem.startsWith(u8, text[i..], self.vocab[id])) {
                if (self.vocab[id].len > (if (best) |b| self.vocab[b].len else 0)) best = @intCast(id);
            };
            const id = best orelse continue;
            try self.encodeInto(gpa, text[plain..i], out);
            try out.append(gpa, id);
            i += self.vocab[id].len - 1;
            plain = i + 1;
        }
        try self.encodeInto(gpa, text[plain..], out);
    }

    /// The reserved token spelled exactly `text`.
    pub fn controlId(self: *const Tokenizer, text: []const u8) ?u32 {
        for (self.special, self.vocab, 0..) |reserved, s, i| if (reserved and std.mem.eql(u8, s, text)) return @intCast(i);
        return null;
    }

    const Pair = struct {
        rank: u32,
        left: u32,
        /// End of the right symbol when queued; a mismatch means the pair is stale.
        end: u32,

        fn order(_: void, a: Pair, b: Pair) std.math.Order {
            return std.math.order(a.rank, b.rank).differ() orelse std.math.order(a.left, b.left);
        }
    };

    /// Merges the lowest-ranked, leftmost pair until none is left.
    fn encodeChunk(self: *const Tokenizer, gpa: Allocator, raw: []const u8, out: *std.ArrayList(u32)) !void {
        // A symbol is a slice of the mapped chunk, identified by its start. `next[start]` is its end.
        const text = try gpa.alloc(u8, raw.len * 2);
        defer gpa.free(text);
        var n: usize = 0;
        for (raw) |b| n += std.unicode.utf8Encode(TABLES.byte_to_cp[b], text[n..]) catch unreachable;
        if (self.whole_chunks) if (self.text_to_id.get(text[0..n])) |id| return out.append(gpa, id);

        const next = try gpa.alloc(u32, n + 1);
        defer gpa.free(next);
        const prev = try gpa.alloc(u32, n + 1);
        defer gpa.free(prev);
        const none = std.math.maxInt(u32);
        @memset(next, none);
        prev[0] = none;
        var key: std.ArrayList(u8) = .empty;
        defer key.deinit(gpa);
        var queue: std.PriorityQueue(Pair, void, Pair.order) = .empty;
        defer queue.deinit(gpa);
        var at: usize = 0;
        while (at < n) {
            const end = at + (std.unicode.utf8ByteSequenceLength(text[at]) catch unreachable);
            next[at] = @intCast(end);
            prev[end] = @intCast(at);
            at = end;
        }
        const add = struct {
            fn f(t: *const Tokenizer, g: Allocator, q: anytype, k: *std.ArrayList(u8), txt: []const u8, nx: []const u32, left: u32) !void {
                const mid = nx[left];
                if (mid == txt.len) return;
                k.clearRetainingCapacity();
                try k.appendSlice(g, txt[left..mid]);
                try k.append(g, ' ');
                try k.appendSlice(g, txt[mid..nx[mid]]);
                if (t.merges.get(k.items)) |rank| try q.push(g, .{ .rank = rank, .left = left, .end = nx[mid] });
            }
        }.f;
        at = 0;
        while (at < n) : (at = next[at]) try add(self, gpa, &queue, &key, text[0..n], next, @intCast(at));
        while (queue.pop()) |p| {
            const mid = next[p.left];
            if (mid == none or mid == n or next[mid] != p.end) continue;
            // A stale entry can only match if both symbols are unchanged, or the same bytes were regrouped.
            key.clearRetainingCapacity();
            try key.appendSlice(gpa, text[p.left..mid]);
            try key.append(gpa, ' ');
            try key.appendSlice(gpa, text[mid..p.end]);
            if (self.merges.get(key.items) != p.rank) continue;
            next[p.left] = p.end;
            next[mid] = none;
            prev[p.end] = p.left;
            try add(self, gpa, &queue, &key, text[0..n], next, p.left);
            if (prev[p.left] != none) try add(self, gpa, &queue, &key, text[0..n], next, prev[p.left]);
        }

        at = 0;
        while (at < n) : (at = next[at]) {
            const s = text[at..next[at]];
            if (self.text_to_id.get(s)) |id| {
                try out.append(gpa, id);
                continue;
            }
            // Fallback: single byte tokens.
            var k: usize = 0;
            while (k < s.len) {
                const end = k + (std.unicode.utf8ByteSequenceLength(s[k]) catch unreachable);
                try out.append(gpa, self.text_to_id.get(s[k..end]) orelse return error.MissingByteToken);
                k = end;
            }
        }
    }

    /// Decodes token IDs back to raw UTF-8 text, skipping reserved IDs.
    pub fn decode(self: *const Tokenizer, gpa: Allocator, tokens: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (tokens) |tok| try self.appendBytes(gpa, tok, &out);
        return out.toOwnedSlice(gpa);
    }

    /// Appends the raw bytes of one token, which may end inside a UTF-8 sequence. Reserved IDs add nothing.
    pub fn appendBytes(self: *const Tokenizer, gpa: Allocator, tok: u32, out: *std.ArrayList(u8)) !void {
        if (tok >= self.vocab.len or self.special[tok]) return;
        var it = std.unicode.Utf8View.initUnchecked(self.vocab[tok]).iterator();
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

const Char = struct {
    cp: u21,
    end: usize,
    word: bool = false,
    number: bool = false,
    space: bool = false,

    fn symbol(c: Char) bool {
        return !c.word and !c.number and !c.space;
    }
    fn newline(c: Char) bool {
        return c.cp == '\n' or c.cp == '\r';
    }
};

/// Invalid UTF-8 counts as one symbol per byte.
fn charAt(text: []const u8, i: usize) ?Char {
    if (i >= text.len) return null;
    const n = std.unicode.utf8ByteSequenceLength(text[i]) catch return .{ .cp = 0xfffd, .end = i + 1 };
    if (i + n > text.len) return .{ .cp = 0xfffd, .end = i + 1 };
    const cp = std.unicode.utf8Decode(text[i..][0..n]) catch return .{ .cp = 0xfffd, .end = i + 1 };
    const class = classOf(cp);
    return .{ .cp = cp, .end = i + n, .word = class == .letter or class == .mark, .number = class == .number, .space = class == .space };
}

fn nextUnicodeWordEnd(text: []const u8, start: usize) usize {
    const c = charAt(text, start).?;
    const short = contractionEnd(text, start);
    if (short > start) return short;
    const second = charAt(text, c.end);
    if (c.word or (!c.newline() and !c.number and second != null and second.?.word)) {
        var e = c.end;
        while (charAt(text, e)) |x| : (e = x.end) if (!x.word) break;
        return e;
    }
    if (c.number) return c.end;
    if (c.symbol() or (c.cp == ' ' and second != null and second.?.symbol())) {
        var e = c.end;
        while (charAt(text, e)) |x| : (e = x.end) if (!x.symbol()) break;
        while (e < text.len and (text[e] == '\n' or text[e] == '\r')) e += 1;
        return e;
    }
    return spacesEnd(text, start);
}

/// End of `'s`, `'ll` and the like at `start`, or `start`.
fn contractionEnd(text: []const u8, start: usize) usize {
    if (start >= text.len or text[start] != '\'') return start;
    for ([_][]const u8{ "s", "t", "m", "d", "re", "ve", "ll" }) |x| if (std.ascii.startsWithIgnoreCase(text[start + 1 ..], x)) return start + 1 + x.len;
    return start;
}

fn nextCasedWordEnd(text: []const u8, start: usize) usize {
    const c = charAt(text, start).?;
    // Marks are symbols here.
    const letter = struct {
        fn f(x: ?Char) bool {
            return if (x) |y| classOf(y.cp) == .letter else false;
        }
    }.f;
    const symbol = struct {
        fn f(x: ?Char) bool {
            return if (x) |y| !y.space and !y.number and classOf(y.cp) != .letter else false;
        }
    }.f;
    const second = charAt(text, c.end);
    if (letter(c) or (!c.newline() and !c.number and letter(second))) {
        const first = if (letter(c)) start else c.end;
        var e = first;
        var both: usize = 0; // end of the last letter that counts as `U` and `L`
        while (charAt(text, e)) |x| : (e = x.end) {
            if (!letter(x) or (x.cp >= 'a' and x.cp <= 'z')) break;
            if (x.cp >= 0x80) both = x.end;
        }
        const upper = e;
        while (charAt(text, e)) |x| : (e = x.end) if (!letter(x) or (x.cp >= 'A' and x.cp <= 'Z')) break;
        // Without a letter after the `U`s, `L+` takes the last of them that it can.
        if (e == upper and both > 0) e = both;
        return contractionEnd(text, e);
    }
    if (c.number) {
        var e = c.end;
        for (0..2) |_| if (charAt(text, e)) |x| if (x.number) {
            e = x.end;
        };
        return e;
    }
    if (symbol(c) or (c.cp == ' ' and symbol(second))) {
        var e = c.end;
        while (charAt(text, e)) |x| : (e = x.end) if (!symbol(x)) break;
        while (e < text.len and (text[e] == '\n' or text[e] == '\r' or text[e] == '/')) e += 1;
        return e;
    }
    return spacesEnd(text, start);
}

/// `\s*[\r\n]+|\s+(?!\S)|\s+`
fn spacesEnd(text: []const u8, start: usize) usize {
    var e = start;
    var last = start;
    var after_newline: usize = 0;
    while (charAt(text, e)) |x| : (e = x.end) {
        if (!x.space) break;
        if (x.newline()) after_newline = x.end;
        last = e;
    }
    if (after_newline > 0) return after_newline;
    // A run of spaces leaves its last one to the following word.
    return if (e < text.len and last > start) last else e;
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
    if (pos.* > bytes.len) return error.Truncated;
    const rem = bytes.len - pos.*;
    switch (vtype) {
        0, 1, 7 => {
            if (rem < 1) return error.Truncated;
            pos.* += 1;
        },
        2, 3 => {
            if (rem < 2) return error.Truncated;
            pos.* += 2;
        },
        4, 5, 6 => {
            if (rem < 4) return error.Truncated;
            pos.* += 4;
        },
        10, 11, 12 => {
            if (rem < 8) return error.Truncated;
            pos.* += 8;
        },
        8 => _ = try readStrSlice(bytes, pos),
        9 => {
            const et = try readU32(bytes, pos);
            const cnt_u64 = try readU64(bytes, pos);
            const arr_rem = bytes.len - pos.*;
            const elem_size: ?usize = switch (et) {
                0, 1, 7 => 1,
                2, 3 => 2,
                4, 5, 6 => 4,
                10, 11, 12 => 8,
                else => null,
            };
            if (elem_size) |sz| {
                if (cnt_u64 > arr_rem / sz) return error.Truncated;
                pos.* += @as(usize, @intCast(cnt_u64)) * sz;
            } else {
                const cnt: usize = std.math.cast(usize, cnt_u64) orelse return error.Truncated;
                for (0..cnt) |_| try skipVal(bytes, pos, et);
            }
        },
        else => return error.InvalidValueType,
    }
}

test "byte table is bijective" {
    for (0..256) |i| {
        const cp = TABLES.byte_to_cp[i];
        try std.testing.expectEqual(@as(i16, @intCast(i)), TABLES.cp_to_byte[cp]);
    }
}

test "unicode word splitting" {
    const text = "Za\u{17c}\u{f3}\u{142}\u{107} g\u{119}\u{15b}l  x+=1;\r\n\u{1F642} caf\u{e9}\u{2019}s 12 won't I'LL \t\n\n  end \xff ";
    const want = [_][]const u8{ "Za\u{17c}\u{f3}\u{142}\u{107}", " g\u{119}\u{15b}l", " ", " x", "+=", "1", ";\r\n", "\u{1F642}", " caf\u{e9}", "\u{2019}s", " ", "1", "2", " won", "'t", " I", "'LL", " \t\n\n", " ", " end", " \xff", " " };
    var i: usize = 0;
    for (want) |w| {
        const e = nextUnicodeWordEnd(text, i);
        try std.testing.expectEqualStrings(w, text[i..e]);
        i = e;
    }
    try std.testing.expectEqual(text.len, i);
}

test "cased word splitting" {
    const text = "HTTPServer getURL's I'LL x=12345;//\n/a  b\u{c9}T\u{c9} \u{c9}AB cafe\u{301}s \t\n\n  end ";
    const want = [_][]const u8{ "HTTPServer", " get", "URL's", " I'LL", " x", "=", "123", "45", ";//\n/", "a", " ", " b\u{c9}", "T\u{c9}", " \u{c9}", "AB", " cafe", "\u{301}s", " \t\n\n", " ", " end", " " };
    var i: usize = 0;
    for (want) |w| {
        const e = nextCasedWordEnd(text, i);
        try std.testing.expectEqualStrings(w, text[i..e]);
        i = e;
    }
    try std.testing.expectEqual(text.len, i);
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
