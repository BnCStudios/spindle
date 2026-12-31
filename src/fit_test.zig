//! Offline tests of `fit`: models that exist only as GGUF headers, planned for several computers.
const std = @import("std");
const gguf = @import("format/gguf.zig");
const spec = @import("models/spec.zig");
const footprint = @import("models/footprint.zig");
const moe = @import("models/deltanet_moe.zig");
const hyper = @import("kernels/hyper_conn.zig");
const hardware = @import("hardware.zig");
const hub = @import("hub.zig");
const fit = @import("fit.zig");
const tune = @import("tune.zig");
const Allocator = std.mem.Allocator;
const Type = gguf.GgmlType;
const t = std.testing;
const MIB = hardware.MIB;
const GIB = hardware.GIB;

/// Collects metadata and tensors and writes the header.
const Fixture = struct {
    arena: Allocator,
    prefix: []const u8,
    kv: std.Io.Writer.Allocating,
    n_kv: u64 = 0,
    tensors: std.Io.Writer.Allocating,
    n_tensor: u64 = 0,
    data: u64 = 0,

    fn init(arena: Allocator, arch: spec.Arch) !Fixture {
        var f = Fixture{ .arena = arena, .prefix = arch.wireName().?, .kv = .init(arena), .tensors = .init(arena) };
        try f.key("general.architecture", .string);
        try string(&f.kv.writer, f.prefix);
        return f;
    }

    fn string(w: *std.Io.Writer, s: []const u8) !void {
        try w.writeInt(u64, s.len, .little);
        try w.writeAll(s);
    }

    fn key(f: *Fixture, name: []const u8, ty: gguf.ValueType) !void {
        try string(&f.kv.writer, name);
        try f.kv.writer.writeInt(u32, @backingInt(ty), .little);
        f.n_kv += 1;
    }

    /// Of the architecture.
    fn count(f: *Fixture, name: []const u8, x: u32) !void {
        try f.key(try std.fmt.allocPrint(f.arena, "{s}.{s}", .{ f.prefix, name }), .uint32);
        try f.kv.writer.writeInt(u32, x, .little);
    }

    fn list(f: *Fixture, name: []const u8, xs: []const u64) !void {
        try f.key(try std.fmt.allocPrint(f.arena, "{s}.{s}", .{ f.prefix, name }), .array);
        try f.kv.writer.writeInt(u32, @backingInt(gguf.ValueType.uint64), .little);
        try f.kv.writer.writeInt(u64, xs.len, .little);
        for (xs) |x| try f.kv.writer.writeInt(u64, x, .little);
    }

    fn tensor(f: *Fixture, block: ?usize, name: []const u8, ty: Type, dims: []const u64) !void {
        const w = &f.tensors.writer;
        try string(w, if (block) |b| try std.fmt.allocPrint(f.arena, "blk.{d}.{s}", .{ b, name }) else name);
        try w.writeInt(u32, @intCast(dims.len), .little);
        var n: u64 = 1;
        for (dims) |d| {
            try w.writeInt(u64, d, .little);
            n *= d;
        }
        try w.writeInt(u32, @backingInt(ty), .little);
        try w.writeInt(u64, f.data, .little);
        const lay = ty.blockLayout().?;
        f.data = std.mem.alignForward(u64, f.data + n / lay.elems_per_block * lay.bytes_per_block, 32);
        f.n_tensor += 1;
    }

    fn header(f: *Fixture) ![]const u8 {
        var w = std.Io.Writer.Allocating.init(f.arena);
        try w.writer.writeAll("GGUF");
        try w.writer.writeInt(u32, 3, .little);
        try w.writer.writeInt(u64, f.n_tensor, .little);
        try w.writer.writeInt(u64, f.n_kv, .little);
        try w.writer.writeAll(f.kv.written());
        try w.writer.writeAll(f.tensors.written());
        try w.writer.splatByteAll(0, std.mem.alignForward(usize, w.written().len, 32) - w.written().len);
        return w.written();
    }
};

/// 26 billion weights, three of four blocks with a sliding window.
fn denseFile(arena: Allocator, ty: Type) ![]const u8 {
    var f = try Fixture.init(arena, .dense_swa);
    const embd = 6656;
    const ff = 19968;
    const blocks = 52;
    inline for (.{ .{ "block_count", blocks }, .{ "context_length", 1 << 20 }, .{ "embedding_length", embd }, .{ "feed_forward_length", ff }, .{ "attention.head_count", 32 }, .{ "attention.head_count_kv", 2 }, .{ "attention.sliding_window", 2048 } }) |x| try f.count(x[0], x[1]);
    try f.key(try std.fmt.allocPrint(arena, "{s}.attention.sliding_window_pattern", .{f.prefix}), .array);
    try f.kv.writer.writeInt(u32, @backingInt(gguf.ValueType.bool_), .little);
    try f.kv.writer.writeInt(u64, blocks, .little);
    for (0..blocks) |i| try f.kv.writer.writeByte(@intFromBool(i % 4 != 3));
    try f.tensor(null, "token_embd.weight", ty, &.{ embd, 200_000 });
    for (0..blocks) |b| {
        inline for (.{ .{ "attn_norm", embd }, .{ "attn_q_norm", 128 }, .{ "attn_k_norm", 128 }, .{ "post_attention_norm", embd }, .{ "ffn_norm", embd }, .{ "post_ffw_norm", embd } }) |x| try f.tensor(b, x[0] ++ ".weight", .f32, &.{x[1]});
        inline for (.{ .{ "attn_q", embd, 4096 }, .{ "attn_k", embd, 256 }, .{ "attn_v", embd, 256 }, .{ "attn_gate", embd, 4096 }, .{ "attn_output", 4096, embd }, .{ "ffn_gate", embd, ff }, .{ "ffn_up", embd, ff }, .{ "ffn_down", ff, embd } }) |x| try f.tensor(b, x[0] ++ ".weight", ty, &.{ x[1], x[2] });
    }
    try f.tensor(null, "output_norm.weight", .f32, &.{embd});
    try f.tensor(null, "output.weight", ty, &.{ embd, 200_000 });
    return f.header();
}

/// `trunk` blocks and a draft block, with experts in `ty`.
fn moeFixture(arena: Allocator, trunk: u32, n_vocab: u32, table_rows: u64, ty: Type) !Fixture {
    var f = try Fixture.init(arena, .deltanet_moe);
    const embd = moe.EMBD;
    const streams = moe.STREAMS;
    inline for (.{
        .{ "block_count", trunk + 1 },          .{ "nextn_predict_layers", 1 },               .{ "context_length", 262144 },                 .{ "embedding_length", embd },
        .{ "attention.head_count", 16 },        .{ "attention.head_count_kv", 2 },            .{ "expert_count", 256 },                      .{ "expert_used_count", 8 },
        .{ "expert_feed_forward_length", 512 }, .{ "hyper_connection.count", 4 },             .{ "expert_shared_feed_forward_length", 512 }, .{ "hyper_connection.low_rank", 256 },
        .{ "attention.indexer.top_k", 2048 },   .{ "embedding_length_per_layer_input", 128 }, .{ "ple.heads_per_ngram", 8 },                 .{ "ple.eos_token_id", 1 },
        .{ "ple.ngram_size", 3 },               .{ "ple.conv_kernel", 4 },
    }) |x| try f.count(x[0], x[1]);
    try f.list("ple.layers", &.{1});
    try f.list("ple.layer_multipliers", &.{ 3, 5, 7 });
    try f.list("ple.head_vocab_sizes", &@as([16]u64, @splat(table_rows / 16)));
    var offsets: [16]u64 = undefined;
    for (&offsets, 0..) |*x, i| x.* = i * (table_rows / 16);
    try f.list("ple.head_offsets", &offsets);

    try f.tensor(null, "token_embd.weight", .q4_k, &.{ embd, n_vocab });
    try f.tensor(null, "per_layer_token_embd.weight", .q8_0, &.{ 128, table_rows });
    for (0..trunk + 1) |b| {
        if (b == 1) {
            try f.tensor(b, "ple_key.weight", .q8_0, &.{ embd, streams });
            try f.tensor(b, "ple_value.weight", .q8_0, &.{ embd, embd });
            inline for (.{ "key", "query", "conv" }) |x| try f.tensor(b, "ple_norm_" ++ x ++ ".weight", .f32, &.{streams});
            try f.tensor(b, "ple_conv1d.weight", .f32, &.{ 4, streams });
        }
        inline for (.{ "hc_attn", "hc_ffn" }) |x| try gate(&f, b, x, "down_inject", hyper.LOW);
        if (b != trunk and (b + 1) % 4 != 0) {
            try f.tensor(b, "attn_qkv_gate.weight", .q4_k, &.{ embd, 12288 });
            try f.tensor(b, "ssm_beta_alpha.weight", .q4_k, &.{ embd, 64 });
            try f.tensor(b, "ssm_out.weight", .q4_k, &.{ 2 * embd, embd });
            try f.tensor(b, "ssm_conv1d.weight", .f32, &.{ 4, 8192 });
            try f.tensor(b, "ssm_a", .f32, &.{32});
            try f.tensor(b, "ssm_dt.bias", .f32, &.{32});
            try f.tensor(b, "ssm_norm.weight", .f32, &.{128});
        } else {
            try f.tensor(b, "attn_q.weight", .q4_k, &.{ embd, 8192 });
            try f.tensor(b, "attn_k.weight", .q4_k, &.{ embd, 512 });
            try f.tensor(b, "attn_v.weight", .q4_k, &.{ embd, 512 });
            try f.tensor(b, "indexer.q_proj.weight", .q8_0, &.{ embd, 512 });
            try f.tensor(b, "indexer.k_proj.weight", .q8_0, &.{ embd, 128 });
            try f.tensor(b, "attn_output.weight", .q4_k, &.{ 2 * embd, embd });
            inline for (.{ .{ "attn_q_norm", 256 }, .{ "attn_k_norm", 256 }, .{ "indexer.q_norm", 128 }, .{ "indexer.k_norm", 128 } }) |x| try f.tensor(b, x[0] ++ ".weight", .f32, &.{x[1]});
        }
        try f.tensor(b, "ffn_gate_inp.weight", .f16, &.{ embd, 256 });
        try f.tensor(b, "ffn_gate_inp_shexp.weight", .f16, &.{embd});
        inline for (.{ .{ "exps", &.{256} }, .{ "shexp", &.{} } }) |x| {
            const rest: []const u64 = x[1];
            const e = if (rest.len > 0) ty else .q4_k;
            for ([_][]const u8{ "ffn_gate_", "ffn_up_", "ffn_down_" }, 0..) |name, i| {
                const dims = try std.mem.concat(arena, u64, &.{ if (i < 2) &.{ embd, 512 } else &.{ 512, embd }, rest });
                try f.tensor(b, try std.fmt.allocPrint(arena, "{s}{s}.weight", .{ name, x[0] }), e, dims);
            }
        }
    }
    try gate(&f, trunk, "nextn.hc_head", "down", moe.LOW);
    try f.tensor(trunk, "nextn.enorm.weight", .f32, &.{embd});
    try f.tensor(trunk, "nextn.hnorm.weight", .f32, &.{streams});
    try f.tensor(trunk, "nextn.eh_proj.weight", .q8_0, &.{ 2 * embd, embd });
    try gate(&f, null, "output_hc", "down", moe.LOW);
    try f.tensor(null, "output.weight", .q4_k, &.{ embd, n_vocab });
    return f;
}

fn gate(f: *Fixture, b: ?usize, comptime prefix: []const u8, comptime down: []const u8, rows: u64) !void {
    try f.tensor(b, prefix ++ "_norm.weight", .f32, &.{moe.STREAMS});
    try f.tensor(b, prefix ++ "_" ++ down ++ ".weight", .q8_0, &.{ moe.STREAMS, rows });
    try f.tensor(b, prefix ++ "_up.weight", .q8_0, &.{ moe.LOW, moe.STREAMS });
}

fn load(arena: Allocator, bytes: []const u8) !footprint.Model {
    var arch: []const u8 = "";
    const h = try hub.readHeaders(arena, .{ .memory = bytes }, .{ .path = "m.gguf", .bytes = bytes.len }, &arch);
    var fault: []const u8 = "";
    errdefer std.debug.print("{s}\n", .{fault});
    return footprint.Model.read(arena, .{ .headers = h.list, .meta = h.meta }, &fault);
}

const Case = struct { profile: []const u8, tier: fit.Tier };

test "tiers of a dense model and of a mixture of experts on 8, 11, 2x16 and 24 GB" {
    var state = std.heap.ArenaAllocator.init(t.allocator);
    defer state.deinit();
    const a = state.allocator();
    const dense = try load(a, try denseFile(a, .q6_k));
    var f = try moeFixture(a, 59, 248_320, 16_000_000, .q2_k);
    const mixture = try load(a, try f.header());
    // Everything is accounted for: what is not an expert is loaded or mapped, apart from the differences of the layouts.
    try t.expect(mixture.file_expert_bytes > 14 * GIB and mixture.file_expert_bytes < mixture.file_bytes);
    try t.expect(mixture.expert_bytes >= mixture.file_expert_bytes * 98 / 100 and mixture.expert_bytes < mixture.file_expert_bytes * 105 / 100);

    for ([_]struct { m: *const footprint.Model, cases: [4]Case }{
        .{ .m = &dense, .cases = .{ .{ .profile = "8gb/64gb", .tier = .WONT_FIT }, .{ .profile = "11gb/64gb", .tier = .WONT_FIT }, .{ .profile = "2x16gb/64gb", .tier = .DUAL_GPU_TP2 }, .{ .profile = "24gb/64gb", .tier = .FULL_VRAM } } },
        .{ .m = &mixture, .cases = .{ .{ .profile = "8gb/64gb", .tier = .PARTIAL_VRAM_OFFLOAD }, .{ .profile = "11gb/64gb", .tier = .PARTIAL_VRAM_OFFLOAD }, .{ .profile = "2x16gb/64gb", .tier = .DUAL_GPU_TP2 }, .{ .profile = "24gb/64gb", .tier = .FULL_VRAM } } },
    }) |x| for (x.cases) |c| {
        const host = try hardware.parseProfile(a, c.profile);
        const p = try fit.plan(a, x.m, &host, .{}, 16384);
        if (p.tier != c.tier) std.debug.print("{t} on {s}: {s}\n", .{ x.m.arch, c.profile, p.reason });
        try t.expectEqual(c.tier, p.tier);
        try t.expectEqual(c.tier == .WONT_FIT, (try fit.command(a, x.m, &p, "m.gguf")) == null);
        if (c.tier == .WONT_FIT) {
            try t.expect(p.reason.len > 0);
            continue;
        }
        for (p.device_bytes, p.device_limit) |used, limit| try t.expect(used <= limit);
        try t.expect(p.kv_bytes > 0 and p.estimated_tokens_per_second.? > 0 and p.max_context >= p.context);
        try t.expectEqual(x.m.expert_bytes, p.expert_device_bytes + p.expert_host_bytes);
        try t.expectEqual(c.tier == .PARTIAL_VRAM_OFFLOAD, p.expert_host_bytes > 0);
        // The longest context fits, and one step more does not.
        const at = try fit.plan(a, x.m, &host, .{}, p.max_context);
        try t.expect(at.tier != .WONT_FIT);
        if (p.max_context < x.m.max_context) try t.expectEqual(.WONT_FIT, (try fit.plan(a, x.m, &host, .{}, p.max_context + 1024)).tier);
    };
}

test "less memory moves experts to RAM and lowers the estimate, and too little RAM is an error" {
    var state = std.heap.ArenaAllocator.init(t.allocator);
    defer state.deinit();
    const a = state.allocator();
    var f = try moeFixture(a, 47, 248_320, 16_000_000, .q2_k);
    const m = try load(a, try f.header());
    const big = try fit.plan(a, &m, &try hardware.parseProfile(a, "11gb/64gb"), .{}, 16384);
    const small = try fit.plan(a, &m, &try hardware.parseProfile(a, "8gb/64gb"), .{}, 16384);
    try t.expect(small.expert_host_bytes > big.expert_host_bytes);
    try t.expect(small.estimated_tokens_per_second.? < big.estimated_tokens_per_second.?);
    const poor = try fit.plan(a, &m, &try hardware.parseProfile(a, "8gb/4gb"), .{}, 16384);
    try t.expectEqual(.WONT_FIT, poor.tier);
    try t.expect(std.mem.indexOf(u8, poor.reason, "RAM") != null);
    // RAM that the system does not report is not held against a model, and no GPU is no plan.
    try t.expectEqual(.PARTIAL_VRAM_OFFLOAD, (try fit.plan(a, &m, &try hardware.parseProfile(a, "8gb"), .{}, 16384)).tier);
    try t.expectEqual(.WONT_FIT, (try fit.plan(a, &m, &.{}, .{}, 16384)).tier);
}

test "starter commands use only options that the commands accept" {
    var state = std.heap.ArenaAllocator.init(t.allocator);
    defer state.deinit();
    const a = state.allocator();
    const dense = try load(a, try denseFile(a, .q6_k));
    const two = try hardware.parseProfile(a, "2x16gb/64gb");
    var p = try fit.plan(a, &dense, &two, .{}, 16384);
    try t.expectEqualStrings("spindle run dir/m.gguf --prompt \"The capital of France is\" -n 64 --gpus 0,1 --context 16384 --sync submit", (try fit.command(a, &dense, &p, "dir/m.gguf")).?);
    var f = try moeFixture(a, 47, 248_320, 16_000_000, .q2_k);
    const m = try load(a, try f.header());
    p = try fit.plan(a, &m, &try hardware.parseProfile(a, "11gb/64gb"), .{}, 16383);
    try t.expectEqualStrings("spindle serve \"my model.gguf\" --device 0 --vram-mb 10752 --context 16384 --lookup 7 --matrices 1 --sync submit", (try fit.command(a, &m, &p, "my model.gguf")).?);
    // A name from a hub must not run anything in a shell.
    for ([_][]const u8{ "$(x).gguf", "a\"; x.gguf", "`x`.gguf", "-x.gguf", "%x%.gguf" }) |bad| try t.expect(std.mem.startsWith(u8, (try fit.command(a, &m, &p, bad)).?, "spindle serve MODEL.gguf --device"));
}

test "weights in formats without a kernel are reported by tensor" {
    var state = std.heap.ArenaAllocator.init(t.allocator);
    defer state.deinit();
    const a = state.allocator();
    var arch: []const u8 = "";
    const h = try hub.readHeaders(a, .{ .memory = try denseFile(a, .iq2_xxs) }, .{ .path = "m.gguf", .bytes = 0 }, &arch);
    var fault: []const u8 = "";
    try t.expectError(error.UnsupportedQuant, footprint.Model.read(a, .{ .headers = h.list, .meta = h.meta }, &fault));
    try t.expect(std.mem.indexOf(u8, fault, "IQ2_XXS") != null);
}

test "a local directory gives valid JSON and text" {
    var state = std.heap.ArenaAllocator.init(t.allocator);
    defer state.deinit();
    const a = state.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "good.gguf", .data = try denseFile(a, .q4_k) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "bad.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "half-00001-of-00002.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "note.txt", .data = "x" });
    const path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    var w = std.Io.Writer.Allocating.init(a);
    const args = [_][]const u8{ "--local", path, "--profile", "24gb/64gb", "--json" };
    try fit.main(t.allocator, t.io, &w.writer, &args);
    const v = (try std.json.parseFromSliceLeaky(std.json.Value, a, w.written(), .{})).object;
    try t.expectEqualStrings("spindle.fit.v1", v.get("schema").?.string);
    const models = v.get("models").?.array.items;
    try t.expectEqual(3, models.len);
    try t.expect(models[0].object.get("plan").? == .null);
    try t.expectEqualStrings("cannot read the header: MissingShards", models[2].object.get("problem").?.string);
    const plan = models[1].object.get("plan").?.object;
    try t.expectEqualStrings("FULL_VRAM", plan.get("tier").?.string);
    try t.expectEqualStrings("dense_swa", models[1].object.get("engine").?.string);
    try t.expectEqual(16384, plan.get("context").?.integer);

    w.clearRetainingCapacity();
    try fit.main(t.allocator, t.io, &w.writer, args[0..4]);
    for ([_][]const u8{ "FULL_VRAM", "good.gguf", "spindle run ", "estimate" }) |x| try t.expect(std.mem.indexOf(u8, w.written(), x) != null);
}

test "files that the engines can read and that fit are looked at first" {
    var list = [_]hub.Candidate{
        .{ .path = "m-Q2_K.gguf", .bytes = 5 * GIB },
        .{ .path = "m-IQ2_XXS.gguf", .bytes = 9 * GIB },
        .{ .path = "m-Q8_0.gguf", .bytes = 30 * GIB },
        .{ .path = "m-q4_k_m.gguf", .bytes = 10 * GIB },
        .{ .path = "m-BF16.gguf", .bytes = 60 * GIB },
    };
    var state = std.heap.ArenaAllocator.init(t.allocator);
    defer state.deinit();
    fit.rank(&list, &try hardware.parseProfile(state.allocator(), "11gb"));
    for (list, [_]u64{ 10, 5, 30, 60, 9 }) |x, want| try t.expectEqual(want * GIB, x.bytes);
}

test "invalid arguments" {
    var w = std.Io.Writer.Allocating.init(t.allocator);
    defer w.deinit();
    for ([_][]const []const u8{ &.{}, &.{ "x", "--local", "y" }, &.{ "x", "--vendor", "z" }, &.{ "x", "--context", "0" }, &.{ "x", "--pcie-gbs", "nan" }, &.{ "x", "--json", "--limit" } }) |args|
        try t.expectError(error.InvalidArguments, fit.main(t.allocator, t.io, &w.writer, args));
    try t.expect(std.mem.indexOf(u8, w.written(), "usage: spindle fit") != null);
}
