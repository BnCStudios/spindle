//! Pure-Zig ASR `lmgg` (GGML binary format) file loader.
//!
//! Reads hparams, exact mel filterbank, byte-string vocabulary, special token IDs, and tensor index
//! directly from a GGML speech model file.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const MAGIC: u32 = 0x67676d6c; // "lmgg"

pub const HParams = extern struct {
    n_vocab: i32,
    n_audio_ctx: i32,
    n_audio_state: i32,
    n_audio_head: i32,
    n_audio_layer: i32,
    n_text_ctx: i32,
    n_text_state: i32,
    n_text_head: i32,
    n_text_layer: i32,
    n_mels: i32,
    ftype: i32,
};

pub const TensorInfo = struct {
    name: []u8,
    ftype: i32, // 0 = f32, 1 = f16
    n_dims: usize,
    dims: [4]usize,
    file_offset: u64,
    byte_size: u64,
};

pub const SpecialTokens = struct {
    eot: u32,
    sot: u32,
    en: u32,
    translate: u32,
    transcribe: u32,
    sot_lm: u32,
    sot_prev: u32,
    nospeech: u32,
    notimestamps: u32,
    timestamp_begin: u32,

    /// Standard multilingual v3 (n_vocab = 51866) / v1-v2 (51865) special token IDs.
    pub fn fromVocab(n_vocab: i32) SpecialTokens {
        const is_v3 = n_vocab >= 51866;
        const lang_count: u32 = if (is_v3) 100 else 99;
        const base: u32 = 50257;
        return .{
            .eot = base,
            .sot = base + 1,
            .en = base + 2,
            .translate = base + 2 + lang_count,
            .transcribe = base + 3 + lang_count,
            .sot_lm = base + 4 + lang_count,
            .sot_prev = base + 5 + lang_count,
            .nospeech = base + 6 + lang_count,
            .notimestamps = base + 7 + lang_count,
            .timestamp_begin = base + 8 + lang_count,
        };
    }
};

fn positive(value: i32) !usize {
    if (value <= 0) return error.InvalidDimension;
    return @intCast(value);
}

pub const ModelFile = struct {
    gpa: Allocator,
    hparams: HParams,
    special: SpecialTokens,
    mel_n_mel: usize,
    mel_n_fft: usize,
    mel_filters: []f32,
    vocab: [][]u8,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,

    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) !struct { model: ModelFile, file: std.Io.File } {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer file.close(io);

        const file_size = (try file.stat(io)).size;
        var pos: u64 = 0;
        var magic_buf: [4]u8 = undefined;
        if (try file.readPositionalAll(io, &magic_buf, pos) != 4) return error.Truncated;
        pos += 4;
        if (std.mem.readInt(u32, &magic_buf, .little) != MAGIC) return error.InvalidMagic;

        var hp_buf: [44]u8 = undefined;
        if (try file.readPositionalAll(io, &hp_buf, pos) != 44) return error.Truncated;
        pos += 44;
        var hp: HParams = undefined;
        @memcpy(std.mem.asBytes(&hp), &hp_buf);
        inline for (@typeInfo(HParams).@"struct".field_names) |field| {
            if (!std.mem.eql(u8, field, "ftype")) _ = try positive(@field(hp, field));
        }

        // Mel filterbank: [n_mel:i32, n_fft:i32, filters: f32[n_mel * n_fft]].
        var mel_hdr: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &mel_hdr, pos) != 8) return error.Truncated;
        pos += 8;
        const mel_n_mel: usize = try positive(std.mem.readInt(i32, mel_hdr[0..4], .little));
        const mel_n_fft: usize = try positive(std.mem.readInt(i32, mel_hdr[4..8], .little));
        const mel_count = try std.math.mul(usize, mel_n_mel, mel_n_fft);
        if (mel_count > (file_size - pos) / 4) return error.Truncated;
        const mel_filters = try gpa.alloc(f32, mel_count);
        errdefer gpa.free(mel_filters);
        const mel_bytes = std.mem.sliceAsBytes(mel_filters);
        if (try file.readPositionalAll(io, mel_bytes, pos) != mel_bytes.len) return error.Truncated;
        pos += mel_bytes.len;

        // Vocabulary: [n_vocab_file:i32, (len:u32, bytes[len])...].
        var nv_buf: [4]u8 = undefined;
        if (try file.readPositionalAll(io, &nv_buf, pos) != 4) return error.Truncated;
        pos += 4;
        const nv: usize = try positive(std.mem.readInt(i32, &nv_buf, .little));
        if (nv > (file_size - pos) / 4) return error.Truncated;
        const vocab = try gpa.alloc([]u8, nv);
        var vocab_loaded: usize = 0;
        errdefer {
            for (vocab[0..vocab_loaded]) |s| gpa.free(s);
            gpa.free(vocab);
        }
        for (0..nv) |i| {
            var lb: [4]u8 = undefined;
            if (try file.readPositionalAll(io, &lb, pos) != 4) return error.Truncated;
            pos += 4;
            const len: usize = std.mem.readInt(u32, &lb, .little);
            if (len > file_size - pos) return error.Truncated;
            const s = try gpa.alloc(u8, len);
            errdefer gpa.free(s);
            if (len > 0 and try file.readPositionalAll(io, s, pos) != len) return error.Truncated;
            pos += len;
            vocab[i] = s;
            vocab_loaded += 1;
        }

        var tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty;
        errdefer {
            var it = tensors.valueIterator();
            while (it.next()) |t| gpa.free(t.name);
            tensors.deinit(gpa);
        }

        while (pos < file_size) {
            var th: [12]u8 = undefined;
            if (try file.readPositionalAll(io, &th, pos) != 12) return error.Truncated;
            pos += 12;
            const n_dims: usize = try positive(std.mem.readInt(i32, th[0..4], .little));
            const name_len: usize = try positive(std.mem.readInt(i32, th[4..8], .little));
            const ttype: i32 = std.mem.readInt(i32, th[8..12], .little);
            if (n_dims == 0 or n_dims > 4 or name_len > 256) return error.InvalidTensor;

            var dims: [4]usize = .{ 1, 1, 1, 1 };
            var dbuf: [16]u8 = undefined;
            if (try file.readPositionalAll(io, dbuf[0 .. n_dims * 4], pos) != n_dims * 4) return error.Truncated;
            pos += n_dims * 4;
            var elems: u64 = 1;
            for (0..n_dims) |d| {
                const dim: usize = try positive(std.mem.readInt(i32, dbuf[d * 4 ..][0..4], .little));
                dims[d] = dim;
                elems = try std.math.mul(u64, elems, dim);
            }

            const name = try gpa.alloc(u8, name_len);
            errdefer gpa.free(name);
            if (try file.readPositionalAll(io, name, pos) != name_len) return error.Truncated;
            pos += name_len;

            const elem_bytes: u64 = switch (ttype) {
                0 => 4,
                1 => 2,
                else => return error.UnsupportedTensorType,
            };
            const byte_size = try std.math.mul(u64, elems, elem_bytes);
            if (byte_size > file_size - pos) return error.Truncated;
            if (tensors.contains(name)) return error.InvalidTensor;
            const info: TensorInfo = .{
                .name = name,
                .ftype = ttype,
                .n_dims = n_dims,
                .dims = dims,
                .file_offset = pos,
                .byte_size = byte_size,
            };
            try tensors.put(gpa, name, info);
            pos += byte_size;
        }

        if (tensors.count() == 0) return error.Truncated;
        return .{
            .model = .{
                .gpa = gpa,
                .hparams = hp,
                .special = SpecialTokens.fromVocab(hp.n_vocab),
                .mel_n_mel = mel_n_mel,
                .mel_n_fft = mel_n_fft,
                .mel_filters = mel_filters,
                .vocab = vocab,
                .tensors = tensors,
            },
            .file = file,
        };
    }

    pub fn deinit(self: *ModelFile) void {
        var it = self.tensors.valueIterator();
        while (it.next()) |t| self.gpa.free(t.name);
        self.tensors.deinit(self.gpa);
        for (self.vocab) |s| self.gpa.free(s);
        self.gpa.free(self.vocab);
        self.gpa.free(self.mel_filters);
        self.* = undefined;
    }

    pub fn readTensorBytes(self: *const ModelFile, io: std.Io, file: std.Io.File, name: []const u8) ![]u8 {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        const buf = try self.gpa.alloc(u8, @intCast(info.byte_size));
        errdefer self.gpa.free(buf);
        const got = try file.readPositionalAll(io, buf, info.file_offset);
        if (got != buf.len) return error.Truncated;
        return buf;
    }

    /// Decodes emitted token IDs to UTF-8 text, skipping special tokens (`>= eot`).
    pub fn decodeTokens(self: *const ModelFile, gpa: Allocator, tokens: []const u32) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (tokens) |tok| {
            if (tok >= self.special.eot or tok >= self.vocab.len) continue;
            try out.appendSlice(gpa, self.vocab[tok]);
        }
        const trimmed = std.mem.trim(u8, out.items, " \t\r\n");
        const copy = try gpa.dupe(u8, trimmed);
        out.deinit(gpa);
        return copy;
    }

    /// Greedy longest-match tokenizer for short custom vocabulary `initial_prompt` strings.
    pub fn encodePrompt(self: *const ModelFile, gpa: Allocator, text: []const u8) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        var pos: usize = 0;
        while (pos < text.len) {
            var best_len: usize = 0;
            var best_id: u32 = 0;
            for (self.vocab, 0..) |tok, id| {
                if (tok.len == 0 or tok.len <= best_len or pos + tok.len > text.len) continue;
                if (std.mem.eql(u8, text[pos .. pos + tok.len], tok)) {
                    best_len = tok.len;
                    best_id = @intCast(id);
                    if (best_len >= 16) break;
                }
            }
            if (best_len == 0) {
                pos += 1;
                continue;
            }
            try out.append(gpa, best_id);
            pos += best_len;
            if (out.items.len >= 128) break;
        }
        return out.toOwnedSlice(gpa);
    }
};

test "ASR SpecialTokens match multilingual v3 (n_vocab=51866)" {
    const sp = SpecialTokens.fromVocab(51866);
    try std.testing.expectEqual(@as(u32, 50257), sp.eot);
    try std.testing.expectEqual(@as(u32, 50258), sp.sot);
    try std.testing.expectEqual(@as(u32, 50259), sp.en);
    try std.testing.expectEqual(@as(u32, 50360), sp.transcribe);
    try std.testing.expectEqual(@as(u32, 50362), sp.sot_prev);
    try std.testing.expectEqual(@as(u32, 50364), sp.notimestamps);
    try std.testing.expectEqual(@as(u32, 50365), sp.timestamp_begin);
}

test "minimal GGML file rejects every truncation and malformed signed count without leaks" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var data: [160]u8 = undefined;
    var w = std.Io.Writer.fixed(&data);
    try w.writeInt(u32, MAGIC, .little);
    // Ten positive hparams, ftype, one mel filter, one vocabulary byte.
    for (0..10) |_| try w.writeInt(i32, 1, .little);
    for ([_]i32{ 0, 1, 1, 0, 1, 1 }) |v| try w.writeInt(i32, v, .little);
    try w.writeAll("a");
    const tensor = w.buffered().len;
    for ([_]i32{ 3, 1, 0, 1, 1, 1 }) |v| try w.writeInt(i32, v, .little);
    try w.writeAll("w");
    try w.writeInt(u32, 0, .little);
    const bytes = w.buffered();
    const file = struct {
        fn check(dir: std.Io.Dir, raw: []const u8) !void {
            try dir.writeFile(t.io, .{ .sub_path = "fixture", .data = raw });
            const path = try dir.realPathFileAlloc(t.io, "fixture", t.allocator);
            defer t.allocator.free(path);
            var opened = try ModelFile.open(t.allocator, t.io, path);
            defer opened.file.close(t.io);
            defer opened.model.deinit();
        }
    }.check;
    try file(tmp.dir, bytes);
    for (0..bytes.len) |cut| try t.expectError(error.Truncated, file(tmp.dir, bytes[0..cut]));
    data[0] ^= 1;
    try t.expectError(error.InvalidMagic, file(tmp.dir, bytes));
    data[0] ^= 1;
    for ([_]usize{ 4, 48, 52, 60, tensor, tensor + 4, tensor + 12 }) |offset| {
        const old = data[offset..][0..4].*;
        std.mem.writeInt(i32, data[offset..][0..4], -1, .little);
        try t.expectError(error.InvalidDimension, file(tmp.dir, bytes));
        data[offset..][0..4].* = old;
    }
    for (0..3) |i| std.mem.writeInt(i32, data[tensor + 12 + 4 * i ..][0..4], std.math.maxInt(i32), .little);
    try t.expectError(error.Overflow, file(tmp.dir, bytes));
}
