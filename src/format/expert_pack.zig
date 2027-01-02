//! 4096-byte page-aligned expert-grouped binary pack/mmap format (`SPEX`) inspired by `marrow` (MIT).
//!
//! Each MoE expert's 3 projections (`gate`, `up`, `down`) are stored contiguously in a single
//! 4096-byte-aligned expert slab so a single `pread` or `mmap` page touch loads the entire expert.
//! Every individual projection (`gate`, `up`, `down`) is also aligned to a 4096-byte OS page
//! boundary for zero-copy GPU buffer upload.
//!
//! Binary layout (all integers little-endian):
//!   [0 .. 4096)                          Header page (magic "SPEX", version, flags, CRCs)
//!   [4096 .. payload_offset)             Deterministic offset table (128B per `(layer, expert)`)
//!   [payload_offset .. total_bytes)      Contiguous 4096B-aligned expert slabs
const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("gguf.zig");

const Allocator = std.mem.Allocator;

pub const PAGE_SIZE: usize = 4096;
pub const MAGIC = [4]u8{ 'S', 'P', 'E', 'X' };
pub const FORMAT_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = PAGE_SIZE;
pub const ENTRY_SIZE: usize = 128;
pub const FLAG_PAGE_ALIGN_PROJECTIONS: u32 = 1 << 0;
pub const KNOWN_FLAGS: u32 = FLAG_PAGE_ALIGN_PROJECTIONS;

pub fn isPageAligned(value: u64) bool {
    return (value & (PAGE_SIZE - 1)) == 0;
}

pub fn alignUpPage(value: u64) !u64 {
    const mask: u64 = PAGE_SIZE - 1;
    const bumped = try std.math.add(u64, value, mask);
    return bumped & ~mask;
}

pub const ProjectionInput = struct {
    data: []const u8,
    rows: u32,
    cols: u32,
    ggml_type: gguf.GgmlType = .f16,
};

pub const ExpertInput = struct {
    layer: u32,
    expert: u32,
    gate: ProjectionInput,
    up: ProjectionInput,
    down: ProjectionInput,
};

pub const ProjectionDesc = struct {
    offset_in_slab: u64,
    byte_len: u64,
    rows: u32,
    cols: u32,
    ggml_type: u32,
    reserved: u32 = 0,

    pub fn writeTo(self: ProjectionDesc, out: []u8) void {
        std.debug.assert(out.len == 32);
        std.mem.writeInt(u64, out[0..8], self.offset_in_slab, .little);
        std.mem.writeInt(u64, out[8..16], self.byte_len, .little);
        std.mem.writeInt(u32, out[16..20], self.rows, .little);
        std.mem.writeInt(u32, out[20..24], self.cols, .little);
        std.mem.writeInt(u32, out[24..28], self.ggml_type, .little);
        std.mem.writeInt(u32, out[28..32], self.reserved, .little);
    }

    pub fn readFrom(src: []const u8) ProjectionDesc {
        std.debug.assert(src.len == 32);
        return .{
            .offset_in_slab = std.mem.readInt(u64, src[0..8], .little),
            .byte_len = std.mem.readInt(u64, src[8..16], .little),
            .rows = std.mem.readInt(u32, src[16..20], .little),
            .cols = std.mem.readInt(u32, src[20..24], .little),
            .ggml_type = std.mem.readInt(u32, src[24..28], .little),
            .reserved = std.mem.readInt(u32, src[28..32], .little),
        };
    }
};

pub const Entry = struct {
    layer: u32,
    expert: u32,
    slab_offset: u64,
    slab_size: u64,
    entry_crc32: u32,
    reserved: u32 = 0,
    gate: ProjectionDesc,
    up: ProjectionDesc,
    down: ProjectionDesc,

    pub fn writeTo(self: Entry, out: []u8) void {
        std.debug.assert(out.len == ENTRY_SIZE);
        std.mem.writeInt(u32, out[0..4], self.layer, .little);
        std.mem.writeInt(u32, out[4..8], self.expert, .little);
        std.mem.writeInt(u64, out[8..16], self.slab_offset, .little);
        std.mem.writeInt(u64, out[16..24], self.slab_size, .little);
        std.mem.writeInt(u32, out[24..28], self.entry_crc32, .little);
        std.mem.writeInt(u32, out[28..32], self.reserved, .little);
        self.gate.writeTo(out[32..64]);
        self.up.writeTo(out[64..96]);
        self.down.writeTo(out[96..128]);
    }

    pub fn readFrom(src: []const u8) Entry {
        std.debug.assert(src.len == ENTRY_SIZE);
        return .{
            .layer = std.mem.readInt(u32, src[0..4], .little),
            .expert = std.mem.readInt(u32, src[4..8], .little),
            .slab_offset = std.mem.readInt(u64, src[8..16], .little),
            .slab_size = std.mem.readInt(u64, src[16..24], .little),
            .entry_crc32 = std.mem.readInt(u32, src[24..28], .little),
            .reserved = std.mem.readInt(u32, src[28..32], .little),
            .gate = ProjectionDesc.readFrom(src[32..64]),
            .up = ProjectionDesc.readFrom(src[64..96]),
            .down = ProjectionDesc.readFrom(src[96..128]),
        };
    }
};

pub const Header = struct {
    version: u32 = FORMAT_VERSION,
    flags: u32 = FLAG_PAGE_ALIGN_PROJECTIONS,
    page_size: u32 = PAGE_SIZE,
    num_layers: u32,
    num_experts: u32,
    entry_count: u64,
    table_offset: u64,
    table_bytes: u64,
    payload_offset: u64,
    total_bytes: u64,
    table_crc32: u32,
    payload_crc32: u32,
    header_crc32: u32,

    pub fn encode(self: Header, out: *[HEADER_SIZE]u8) void {
        @memset(out, 0);
        @memcpy(out[0..4], &MAGIC);
        std.mem.writeInt(u32, out[4..8], self.version, .little);
        std.mem.writeInt(u32, out[8..12], self.flags, .little);
        std.mem.writeInt(u32, out[12..16], self.page_size, .little);
        std.mem.writeInt(u32, out[16..20], self.num_layers, .little);
        std.mem.writeInt(u32, out[20..24], self.num_experts, .little);
        std.mem.writeInt(u64, out[24..32], self.entry_count, .little);
        std.mem.writeInt(u64, out[32..40], self.table_offset, .little);
        std.mem.writeInt(u64, out[40..48], self.table_bytes, .little);
        std.mem.writeInt(u64, out[48..56], self.payload_offset, .little);
        std.mem.writeInt(u64, out[56..64], self.total_bytes, .little);
        std.mem.writeInt(u32, out[64..68], self.table_crc32, .little);
        std.mem.writeInt(u32, out[68..72], self.payload_crc32, .little);
        std.mem.writeInt(u32, out[72..76], 0, .little);
        const crc = std.hash.Crc32.hash(out);
        std.mem.writeInt(u32, out[72..76], crc, .little);
    }

    pub fn decode(bytes: []const u8) !Header {
        if (bytes.len < HEADER_SIZE) return error.TruncatedHeader;
        if (!std.mem.eql(u8, bytes[0..4], &MAGIC)) return error.InvalidMagic;
        const version = std.mem.readInt(u32, bytes[4..8], .little);
        if (version != FORMAT_VERSION) return error.UnsupportedVersion;
        const flags = std.mem.readInt(u32, bytes[8..12], .little);
        if ((flags & ~KNOWN_FLAGS) != 0) return error.UnsupportedFlags;
        const page_size = std.mem.readInt(u32, bytes[12..16], .little);
        if (page_size != PAGE_SIZE) return error.InvalidPageSize;

        const stored_crc = std.mem.readInt(u32, bytes[72..76], .little);
        var copy: [HEADER_SIZE]u8 = undefined;
        @memcpy(&copy, bytes[0..HEADER_SIZE]);
        std.mem.writeInt(u32, copy[72..76], 0, .little);
        if (std.hash.Crc32.hash(&copy) != stored_crc) return error.HeaderChecksumMismatch;

        return .{
            .version = version,
            .flags = flags,
            .page_size = page_size,
            .num_layers = std.mem.readInt(u32, bytes[16..20], .little),
            .num_experts = std.mem.readInt(u32, bytes[20..24], .little),
            .entry_count = std.mem.readInt(u64, bytes[24..32], .little),
            .table_offset = std.mem.readInt(u64, bytes[32..40], .little),
            .table_bytes = std.mem.readInt(u64, bytes[40..48], .little),
            .payload_offset = std.mem.readInt(u64, bytes[48..56], .little),
            .total_bytes = std.mem.readInt(u64, bytes[56..64], .little),
            .table_crc32 = std.mem.readInt(u32, bytes[64..68], .little),
            .payload_crc32 = std.mem.readInt(u32, bytes[68..72], .little),
            .header_crc32 = stored_crc,
        };
    }
};

pub const ExpertView = struct {
    entry: Entry,
    slab: []const u8,
    gate: []const u8,
    up: []const u8,
    down: []const u8,
};

fn expertOrderLess(_: void, a: ExpertInput, b: ExpertInput) bool {
    if (a.layer != b.layer) return a.layer < b.layer;
    return a.expert < b.expert;
}

/// Packs all `(layer, expert)` inputs deterministically into a 4096-byte page-aligned buffer.
/// Caller owns the returned slice (aligned to `PAGE_SIZE`).
pub fn writePackToBuffer(
    allocator: Allocator,
    num_layers: u32,
    num_experts: u32,
    inputs: []const ExpertInput,
) ![]align(PAGE_SIZE) u8 {
    if (num_layers == 0 or num_experts == 0) return error.InvalidShape;
    const expected_count = try std.math.mul(u64, num_layers, num_experts);
    if (inputs.len != expected_count) return error.IncompleteExperts;

    const sorted = try allocator.dupe(ExpertInput, inputs);
    defer allocator.free(sorted);
    std.mem.sort(ExpertInput, sorted, {}, expertOrderLess);

    // Ensure deterministic full coverage of every (layer, expert) slot with no duplicates.
    for (sorted, 0..) |item, idx| {
        const exp_layer: u32 = @intCast(idx / num_experts);
        const exp_expert: u32 = @intCast(idx % num_experts);
        if (item.layer != exp_layer or item.expert != exp_expert) return error.InvalidExpertOrder;
    }

    const table_offset: u64 = HEADER_SIZE;
    const table_bytes: u64 = try std.math.mul(u64, expected_count, ENTRY_SIZE);
    const payload_offset: u64 = try alignUpPage(try std.math.add(u64, table_offset, table_bytes));

    const entries = try allocator.alloc(Entry, sorted.len);
    defer allocator.free(entries);

    var cursor: u64 = payload_offset;
    for (sorted, entries) |item, *entry| {
        const gate_off: u64 = 0;
        const up_off: u64 = try alignUpPage(item.gate.data.len);
        const down_off: u64 = try alignUpPage(try std.math.add(u64, up_off, item.up.data.len));
        const slab_size: u64 = try alignUpPage(try std.math.add(u64, down_off, item.down.data.len));

        entry.* = .{
            .layer = item.layer,
            .expert = item.expert,
            .slab_offset = cursor,
            .slab_size = slab_size,
            .entry_crc32 = 0,
            .gate = .{
                .offset_in_slab = gate_off,
                .byte_len = item.gate.data.len,
                .rows = item.gate.rows,
                .cols = item.gate.cols,
                .ggml_type = @backingInt(item.gate.ggml_type),
            },
            .up = .{
                .offset_in_slab = up_off,
                .byte_len = item.up.data.len,
                .rows = item.up.rows,
                .cols = item.up.cols,
                .ggml_type = @backingInt(item.up.ggml_type),
            },
            .down = .{
                .offset_in_slab = down_off,
                .byte_len = item.down.data.len,
                .rows = item.down.rows,
                .cols = item.down.cols,
                .ggml_type = @backingInt(item.down.ggml_type),
            },
        };
        cursor = try std.math.add(u64, cursor, slab_size);
    }

    const total_bytes: u64 = cursor;
    const out = try allocator.alignedAlloc(u8, .fromByteUnits(PAGE_SIZE), @intCast(total_bytes));
    errdefer allocator.free(out);
    @memset(out, 0);

    for (sorted, entries) |item, *entry| {
        const slab = out[@intCast(entry.slab_offset)..][0..@intCast(entry.slab_size)];
        @memcpy(slab[@intCast(entry.gate.offset_in_slab)..][0..item.gate.data.len], item.gate.data);
        @memcpy(slab[@intCast(entry.up.offset_in_slab)..][0..item.up.data.len], item.up.data);
        @memcpy(slab[@intCast(entry.down.offset_in_slab)..][0..item.down.data.len], item.down.data);
        entry.entry_crc32 = std.hash.Crc32.hash(slab);
    }

    const table_slice = out[@intCast(table_offset)..][0..@intCast(table_bytes)];
    for (entries, 0..) |entry, i| {
        entry.writeTo(table_slice[i * ENTRY_SIZE ..][0..ENTRY_SIZE]);
    }
    const table_crc = std.hash.Crc32.hash(table_slice);
    const payload_crc = std.hash.Crc32.hash(out[@intCast(payload_offset)..@intCast(total_bytes)]);

    const hdr = Header{
        .num_layers = num_layers,
        .num_experts = num_experts,
        .entry_count = expected_count,
        .table_offset = table_offset,
        .table_bytes = table_bytes,
        .payload_offset = payload_offset,
        .total_bytes = total_bytes,
        .table_crc32 = table_crc,
        .payload_crc32 = payload_crc,
        .header_crc32 = 0,
    };
    hdr.encode(out[0..HEADER_SIZE]);
    return out;
}

/// Writes a 4096-byte page-aligned expert pack file to `path`.
pub fn writePackToFile(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    num_layers: u32,
    num_experts: u32,
    inputs: []const ExpertInput,
) !void {
    const bytes = try writePackToBuffer(allocator, num_layers, num_experts, inputs);
    defer allocator.free(bytes);
    const file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

/// Zero-copy validated reader over a `SPEX` pack buffer or `mmap` region.
pub const PackReader = struct {
    bytes: []const u8,
    header: Header,

    pub fn openBytes(bytes: []const u8) !PackReader {
        const hdr = try Header.decode(bytes);
        if (hdr.num_layers == 0 or hdr.num_experts == 0) return error.InvalidShape;
        const expected_count = try std.math.mul(u64, hdr.num_layers, hdr.num_experts);
        if (hdr.entry_count != expected_count) return error.InvalidEntryCount;
        if (hdr.table_offset != HEADER_SIZE) return error.InvalidTableOffset;
        const expected_table_bytes = try std.math.mul(u64, expected_count, ENTRY_SIZE);
        if (hdr.table_bytes != expected_table_bytes) return error.InvalidTableSize;
        if (!isPageAligned(hdr.table_offset) or !isPageAligned(hdr.payload_offset) or !isPageAligned(hdr.total_bytes)) {
            return error.MisalignedSection;
        }
        const expected_payload_off = try alignUpPage(try std.math.add(u64, hdr.table_offset, hdr.table_bytes));
        if (hdr.payload_offset != expected_payload_off) return error.InvalidPayloadOffset;
        if (bytes.len < hdr.total_bytes or bytes.len != hdr.total_bytes) return error.SizeMismatch;

        const table_slice = bytes[@intCast(hdr.table_offset)..][0..@intCast(hdr.table_bytes)];
        if (std.hash.Crc32.hash(table_slice) != hdr.table_crc32) return error.TableChecksumMismatch;

        // Validate every entry's deterministic order, 4096B alignment, non-overlap, and bounds.
        const page_align_proj = (hdr.flags & FLAG_PAGE_ALIGN_PROJECTIONS) != 0;
        var prev_end: u64 = hdr.payload_offset;
        var idx: u64 = 0;
        while (idx < hdr.entry_count) : (idx += 1) {
            const entry = Entry.readFrom(table_slice[@intCast(idx * ENTRY_SIZE)..][0..ENTRY_SIZE]);
            const exp_layer: u32 = @intCast(idx / hdr.num_experts);
            const exp_expert: u32 = @intCast(idx % hdr.num_experts);
            if (entry.layer != exp_layer or entry.expert != exp_expert) return error.InvalidExpertOrder;
            if (entry.reserved != 0) return error.InvalidEntry;
            if (!isPageAligned(entry.slab_offset) or !isPageAligned(entry.slab_size)) {
                return error.MisalignedSlab;
            }
            if (entry.slab_offset < prev_end) return error.OverlappingSlab;
            if (entry.slab_offset != prev_end) return error.NonContiguousSlab;
            const slab_end = try std.math.add(u64, entry.slab_offset, entry.slab_size);
            if (slab_end > hdr.total_bytes) return error.SlabOutOfBounds;

            try validateProj(entry.gate, entry.slab_size, page_align_proj);
            try validateProj(entry.up, entry.slab_size, page_align_proj);
            try validateProj(entry.down, entry.slab_size, page_align_proj);

            // Projections must be ordered contiguously within the slab without overlap.
            const gate_end = try std.math.add(u64, entry.gate.offset_in_slab, entry.gate.byte_len);
            const up_end = try std.math.add(u64, entry.up.offset_in_slab, entry.up.byte_len);
            if (entry.up.offset_in_slab < gate_end) return error.OverlappingProjection;
            if (entry.down.offset_in_slab < up_end) return error.OverlappingProjection;

            prev_end = slab_end;
        }
        if (prev_end != hdr.total_bytes) return error.SizeMismatch;

        return .{
            .bytes = bytes,
            .header = hdr,
        };
    }

    fn validateProj(proj: ProjectionDesc, slab_size: u64, page_align: bool) !void {
        if (proj.reserved != 0) return error.InvalidEntry;
        if (page_align and !isPageAligned(proj.offset_in_slab)) return error.MisalignedProjection;
        const end = try std.math.add(u64, proj.offset_in_slab, proj.byte_len);
        if (end > slab_size) return error.ProjectionOutOfBounds;
    }

    pub fn entryAt(self: *const PackReader, layer: u32, expert: u32) !Entry {
        if (layer >= self.header.num_layers or expert >= self.header.num_experts) {
            return error.OutOfBounds;
        }
        const idx: u64 = @as(u64, layer) * self.header.num_experts + expert;
        const off = @as(usize, @intCast(self.header.table_offset + idx * ENTRY_SIZE));
        return Entry.readFrom(self.bytes[off..][0..ENTRY_SIZE]);
    }

    pub fn getExpert(self: *const PackReader, layer: u32, expert: u32) !ExpertView {
        const entry = try self.entryAt(layer, expert);
        const slab = self.bytes[@intCast(entry.slab_offset)..][0..@intCast(entry.slab_size)];
        return .{
            .entry = entry,
            .slab = slab,
            .gate = slab[@intCast(entry.gate.offset_in_slab)..][0..@intCast(entry.gate.byte_len)],
            .up = slab[@intCast(entry.up.offset_in_slab)..][0..@intCast(entry.up.byte_len)],
            .down = slab[@intCast(entry.down.offset_in_slab)..][0..@intCast(entry.down.byte_len)],
        };
    }

    /// Validates a single expert slab CRC32 on demand (without touching the rest of the file).
    pub fn verifyExpert(self: *const PackReader, layer: u32, expert: u32) !void {
        const view = try self.getExpert(layer, expert);
        if (std.hash.Crc32.hash(view.slab) != view.entry.entry_crc32) {
            return error.ExpertChecksumMismatch;
        }
    }

    /// Validates the whole payload CRC32 and every expert slab CRC32.
    pub fn verifyAllPayloads(self: *const PackReader) !void {
        const payload = self.bytes[@intCast(self.header.payload_offset)..@intCast(self.header.total_bytes)];
        if (std.hash.Crc32.hash(payload) != self.header.payload_crc32) {
            return error.PayloadChecksumMismatch;
        }
        var l: u32 = 0;
        while (l < self.header.num_layers) : (l += 1) {
            var e: u32 = 0;
            while (e < self.header.num_experts) : (e += 1) {
                try self.verifyExpert(l, e);
            }
        }
    }
};

/// File-backed page-aligned pack handle. Uses POSIX `mmap` on Linux/macOS and page-aligned
/// buffered read elsewhere (including Windows).
pub const MappedPack = struct {
    backing: Backing,
    reader: PackReader,

    const Backing = union(enum) {
        aligned_heap: struct {
            allocator: Allocator,
            buf: []align(PAGE_SIZE) u8,
        },
        mmap: []align(std.heap.page_size_min) const u8,
    };

    pub fn openFile(allocator: Allocator, io: std.Io, path: []const u8) !MappedPack {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const size = (try file.stat(io)).size;
        if (size < HEADER_SIZE or !isPageAligned(size)) return error.MisalignedFile;

        if (comptime builtin.os.tag == .linux or builtin.os.tag == .macos) {
            const mapped = try std.posix.mmap(
                null,
                @intCast(size),
                .{ .READ = true },
                .{ .TYPE = .PRIVATE },
                file.handle,
                0,
            );
            errdefer std.posix.munmap(mapped);
            const reader = try PackReader.openBytes(mapped);
            return .{
                .backing = .{ .mmap = mapped },
                .reader = reader,
            };
        } else {
            const buf = try allocator.alignedAlloc(u8, .fromByteUnits(PAGE_SIZE), @intCast(size));
            errdefer allocator.free(buf);
            const got = try file.readPositionalAll(io, buf, 0);
            if (got != buf.len) return error.Truncated;
            const reader = try PackReader.openBytes(buf);
            return .{
                .backing = .{ .aligned_heap = .{ .allocator = allocator, .buf = buf } },
                .reader = reader,
            };
        }
    }

    pub fn deinit(self: *MappedPack) void {
        switch (self.backing) {
            .aligned_heap => |h| h.allocator.free(h.buf),
            .mmap => |m| {
                if (comptime builtin.os.tag == .linux or builtin.os.tag == .macos) {
                    std.posix.munmap(m);
                }
            },
        }
        self.* = undefined;
    }
};

// ============================================================================
// Tests
// ============================================================================

fn makePattern(allocator: Allocator, len: usize, seed: u8) ![]u8 {
    const buf = try allocator.alloc(u8, len);
    for (buf, 0..) |*b, i| b.* = seed ^ @as(u8, @truncate(i * 31 + 7));
    return buf;
}

fn resignPackForTest(bytes: []u8, hdr_patch_fn: ?*const fn (table: []u8) void) !void {
    const table_off = std.mem.readInt(u64, bytes[32..40], .little);
    const table_bytes = std.mem.readInt(u64, bytes[40..48], .little);
    const table = bytes[@intCast(table_off)..][0..@intCast(table_bytes)];
    if (hdr_patch_fn) |f| f(table);
    const new_table_crc = std.hash.Crc32.hash(table);
    std.mem.writeInt(u32, bytes[64..68], new_table_crc, .little);
    std.mem.writeInt(u32, bytes[72..76], 0, .little);
    const new_hdr_crc = std.hash.Crc32.hash(bytes[0..HEADER_SIZE]);
    std.mem.writeInt(u32, bytes[72..76], new_hdr_crc, .little);
}

test "pack round-trip preserves bytes, determinism, and 4096B page alignment" {
    const t = std.testing;
    const g_00 = try makePattern(t.allocator, 100, 0x11);
    defer t.allocator.free(g_00);
    const u_00 = try makePattern(t.allocator, 4096, 0x22);
    defer t.allocator.free(u_00);
    const d_00 = try makePattern(t.allocator, 5000, 0x33);
    defer t.allocator.free(d_00);

    const g_01 = try makePattern(t.allocator, 256, 0x44);
    defer t.allocator.free(g_01);
    const u_01 = try makePattern(t.allocator, 300, 0x55);
    defer t.allocator.free(u_01);
    const d_01 = try makePattern(t.allocator, 4097, 0x66);
    defer t.allocator.free(d_01);

    const g_10 = try makePattern(t.allocator, 128, 0x77);
    defer t.allocator.free(g_10);
    const u_10 = try makePattern(t.allocator, 192, 0x88);
    defer t.allocator.free(u_10);
    const d_10 = try makePattern(t.allocator, 2048, 0x99);
    defer t.allocator.free(d_10);

    const g_11 = try makePattern(t.allocator, 64, 0xAA);
    defer t.allocator.free(g_11);
    const u_11 = try makePattern(t.allocator, 64, 0xBB);
    defer t.allocator.free(u_11);
    const d_11 = try makePattern(t.allocator, 64, 0xCC);
    defer t.allocator.free(d_11);

    // Intentionally shuffled input order to prove deterministic sorting.
    const inputs = [_]ExpertInput{
        .{ .layer = 1, .expert = 1, .gate = .{ .data = g_11, .rows = 4, .cols = 8 }, .up = .{ .data = u_11, .rows = 4, .cols = 8 }, .down = .{ .data = d_11, .rows = 8, .cols = 4 } },
        .{ .layer = 0, .expert = 0, .gate = .{ .data = g_00, .rows = 5, .cols = 10 }, .up = .{ .data = u_00, .rows = 64, .cols = 32 }, .down = .{ .data = d_00, .rows = 50, .cols = 50 } },
        .{ .layer = 1, .expert = 0, .gate = .{ .data = g_10, .rows = 8, .cols = 8 }, .up = .{ .data = u_10, .rows = 8, .cols = 12 }, .down = .{ .data = d_10, .rows = 32, .cols = 32 } },
        .{ .layer = 0, .expert = 1, .gate = .{ .data = g_01, .rows = 16, .cols = 8 }, .up = .{ .data = u_01, .rows = 10, .cols = 15 }, .down = .{ .data = d_01, .rows = 32, .cols = 64 } },
    };

    const pack_a = try writePackToBuffer(t.allocator, 2, 2, &inputs);
    defer t.allocator.free(pack_a);
    const pack_b = try writePackToBuffer(t.allocator, 2, 2, &inputs);
    defer t.allocator.free(pack_b);

    // Deterministic output.
    try t.expectEqualSlices(u8, pack_a, pack_b);
    try t.expect(isPageAligned(pack_a.len));
    try t.expectEqual(@as(usize, 0), @intFromPtr(pack_a.ptr) % PAGE_SIZE);

    const reader = try PackReader.openBytes(pack_a);
    try reader.verifyAllPayloads();

    // Verify 4096B alignment invariants on every slab and projection, and byte-for-byte identity.
    for (inputs) |inp| {
        const view = try reader.getExpert(inp.layer, inp.expert);
        try t.expect(isPageAligned(view.entry.slab_offset));
        try t.expect(isPageAligned(view.entry.slab_size));
        try t.expect(isPageAligned(view.entry.gate.offset_in_slab));
        try t.expect(isPageAligned(view.entry.up.offset_in_slab));
        try t.expect(isPageAligned(view.entry.down.offset_in_slab));
        try t.expectEqual(@as(usize, 0), @intFromPtr(view.slab.ptr) % PAGE_SIZE);
        try t.expectEqual(@as(usize, 0), @intFromPtr(view.gate.ptr) % PAGE_SIZE);
        try t.expectEqual(@as(usize, 0), @intFromPtr(view.up.ptr) % PAGE_SIZE);
        try t.expectEqual(@as(usize, 0), @intFromPtr(view.down.ptr) % PAGE_SIZE);
        try t.expectEqualSlices(u8, inp.gate.data, view.gate);
        try t.expectEqualSlices(u8, inp.up.data, view.up);
        try t.expectEqualSlices(u8, inp.down.data, view.down);
    }

    // Out-of-bounds lookup rejected.
    try t.expectError(error.OutOfBounds, reader.getExpert(2, 0));
    try t.expectError(error.OutOfBounds, reader.getExpert(0, 2));
}

test "pack reader rejects corrupt headers, misaligned slabs/projections, and bad CRCs" {
    const t = std.testing;
    const g = try makePattern(t.allocator, 128, 0x01);
    defer t.allocator.free(g);
    const u = try makePattern(t.allocator, 128, 0x02);
    defer t.allocator.free(u);
    const d = try makePattern(t.allocator, 128, 0x03);
    defer t.allocator.free(d);

    const inputs = [_]ExpertInput{
        .{
            .layer = 0,
            .expert = 0,
            .gate = .{ .data = g, .rows = 8, .cols = 8 },
            .up = .{ .data = u, .rows = 8, .cols = 8 },
            .down = .{ .data = d, .rows = 8, .cols = 8 },
        },
    };
    const pack = try writePackToBuffer(t.allocator, 1, 1, &inputs);
    defer t.allocator.free(pack);

    // Truncated header.
    try t.expectError(error.TruncatedHeader, PackReader.openBytes(pack[0..128]));

    // Bad magic.
    const bad_magic = try t.allocator.dupe(u8, pack);
    defer t.allocator.free(bad_magic);
    bad_magic[0] = 'Z';
    try t.expectError(error.InvalidMagic, PackReader.openBytes(bad_magic));

    // Bad version.
    const bad_ver = try t.allocator.dupe(u8, pack);
    defer t.allocator.free(bad_ver);
    std.mem.writeInt(u32, bad_ver[4..8], 99, .little);
    try t.expectError(error.UnsupportedVersion, PackReader.openBytes(bad_ver));

    // Bad header checksum.
    const bad_hcrc = try t.allocator.dupe(u8, pack);
    defer t.allocator.free(bad_hcrc);
    bad_hcrc[72] ^= 0x01;
    try t.expectError(error.HeaderChecksumMismatch, PackReader.openBytes(bad_hcrc));

    // Bad table checksum.
    const bad_tcrc = try t.allocator.dupe(u8, pack);
    defer t.allocator.free(bad_tcrc);
    bad_tcrc[HEADER_SIZE] ^= 0xFF;
    try t.expectError(error.TableChecksumMismatch, PackReader.openBytes(bad_tcrc));

    // Misaligned slab offset (re-signed CRCs so alignment validator itself catches it).
    const mis_slab = try t.allocator.dupe(u8, pack);
    defer t.allocator.free(mis_slab);
    try resignPackForTest(mis_slab, struct {
        fn patch(table: []u8) void {
            const off = std.mem.readInt(u64, table[8..16], .little);
            std.mem.writeInt(u64, table[8..16], off + 16, .little);
        }
    }.patch);
    try t.expectError(error.MisalignedSlab, PackReader.openBytes(mis_slab));

    // Misaligned projection offset within slab.
    const mis_proj = try t.allocator.dupe(u8, pack);
    defer t.allocator.free(mis_proj);
    try resignPackForTest(mis_proj, struct {
        fn patch(table: []u8) void {
            // `up.offset_in_slab` is at entry offset 64.
            const up_off = std.mem.readInt(u64, table[64..72], .little);
            std.mem.writeInt(u64, table[64..72], up_off + 64, .little);
        }
    }.patch);
    try t.expectError(error.MisalignedProjection, PackReader.openBytes(mis_proj));

    // Corrupt payload byte detected by both verifyExpert and verifyAllPayloads.
    const bad_pay = try t.allocator.dupe(u8, pack);
    defer t.allocator.free(bad_pay);
    const reader_good = try PackReader.openBytes(pack);
    bad_pay[@intCast(reader_good.header.payload_offset)] ^= 0xAA;
    const reader_bad = try PackReader.openBytes(bad_pay);
    try t.expectError(error.ExpertChecksumMismatch, reader_bad.verifyExpert(0, 0));
    try t.expectError(error.PayloadChecksumMismatch, reader_bad.verifyAllPayloads());
}

test "pack file write and MappedPack open round-trip" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const g = try makePattern(t.allocator, 512, 0x13);
    defer t.allocator.free(g);
    const u = try makePattern(t.allocator, 4096, 0x37);
    defer t.allocator.free(u);
    const d = try makePattern(t.allocator, 777, 0x7F);
    defer t.allocator.free(d);

    const inputs = [_]ExpertInput{
        .{
            .layer = 0,
            .expert = 0,
            .gate = .{ .data = g, .rows = 16, .cols = 16 },
            .up = .{ .data = u, .rows = 32, .cols = 64 },
            .down = .{ .data = d, .rows = 1, .cols = 777 },
        },
    };

    const rel_name = "test_expert_pack.spex";
    const full_path = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, rel_name });
    defer t.allocator.free(full_path);

    try writePackToFile(t.allocator, t.io, full_path, 1, 1, &inputs);
    var mapped = try MappedPack.openFile(t.allocator, t.io, full_path);
    defer mapped.deinit();

    try mapped.reader.verifyAllPayloads();
    const view = try mapped.reader.getExpert(0, 0);
    try t.expectEqualSlices(u8, g, view.gate);
    try t.expectEqualSlices(u8, u, view.up);
    try t.expectEqualSlices(u8, d, view.down);
}
