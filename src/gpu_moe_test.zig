//! Runs the whole mixture-of-experts engine on a small model with random weights: edits of the recurrent state, and texts
//! that share the beginning of a prompt. All comparisons are bit for bit.
const std = @import("std");
const spindle = @import("spindle");
const engine = spindle.models.deltanet_moe;
const state_adapter = spindle.models.state_adapter;
const gguf = spindle.format.gguf;
const pack = spindle.format.quant_pack;
const sampler = spindle.text.sampler;
const moe = spindle.kernels.moe;
const sa = spindle.kernels.sparse_attn;
const Model = engine.Model;
const Type = gguf.GgmlType;
const Allocator = std.mem.Allocator;
const Io = std.Io;

const EMBD = 2048;
const STREAMS = 4 * EMBD;
const VOCAB = 4352;
/// Recurrent and attention blocks in turn, then the draft block.
const TRUNK = 4;
const EDITED = [_]u32{ 0, 2 };
const HEADS = 32;
const HD = 128;
const GEN = 24;

/// Writes the model. Tensors of the same size share their weights, so the file is small.
const Writer = struct {
    arena: Allocator,
    head: Io.Writer.Allocating,
    kvs: u64 = 0,
    tensors: std.ArrayList(struct { name: []const u8, dims: []const u64, ty: Type, at: u64 }) = .empty,
    data: std.ArrayList(u8) = .empty,
    known: std.AutoHashMapUnmanaged(struct { Type, usize }, u64) = .empty,
    r: std.Random,

    fn string(w: *Writer, s: []const u8) !void {
        try w.head.writer.writeInt(u64, s.len, .little);
        try w.head.writer.writeAll(s);
    }
    fn key(w: *Writer, name: []const u8, ty: gguf.ValueType) !void {
        try w.string(name);
        try w.head.writer.writeInt(u32, @backingInt(ty), .little);
        w.kvs += 1;
    }
    fn number(w: *Writer, comptime name: []const u8, v: u32) !void {
        try w.key(spindle.models.spec.deltanet_moe_key ++ "." ++ name, .uint32);
        try w.head.writer.writeInt(u32, v, .little);
    }
    fn array(w: *Writer, name: []const u8, ty: gguf.ValueType, n: usize) !void {
        try w.key(name, .array);
        try w.head.writer.writeInt(u32, @backingInt(ty), .little);
        try w.head.writer.writeInt(u64, n, .little);
    }
    fn numbers(w: *Writer, comptime name: []const u8, v: []const u64) !void {
        try w.array(spindle.models.spec.deltanet_moe_key ++ "." ++ name, .uint64, v.len);
        for (v) |x| try w.head.writer.writeInt(u64, x, .little);
    }

    fn space(w: *Writer, n: usize) !struct { u64, []u8 } {
        const at = std.mem.alignForward(usize, w.data.items.len, 32);
        try w.data.resize(w.arena, at + n);
        return .{ at, w.data.items[at..] };
    }
    fn add(w: *Writer, name: []const u8, dims: []const u64, ty: Type, at: u64) !void {
        try w.tensors.append(w.arena, .{ .name = name, .dims = try w.arena.dupe(u64, dims), .ty = ty, .at = at });
    }
    fn matrix(w: *Writer, name: []const u8, dims: []const u64) !void {
        var rows: usize = 1;
        for (dims[1..]) |d| rows *= @intCast(d);
        const n = pack.nativeBytes(.iq4_nl, @intCast(dims[0])) * rows;
        const k = try w.known.getOrPut(w.arena, .{ .iq4_nl, n });
        if (!k.found_existing) {
            const s = try w.space(n);
            pack.randomBlocks(.iq4_nl, w.r, s[1]);
            k.value_ptr.* = s[0];
        }
        try w.add(name, dims, .iq4_nl, k.value_ptr.*);
    }
    /// FP32 values between `lo` and `hi`.
    fn floats(w: *Writer, name: []const u8, dims: []const u64, lo: f32, hi: f32) !void {
        var n: usize = 1;
        for (dims) |d| n *= @intCast(d);
        const s = try w.space(n * 4);
        for (0..n) |i| std.mem.writeInt(u32, s[1][i * 4 ..][0..4], @bitCast(lo + (hi - lo) * w.r.float(f32)), .little);
        try w.add(name, dims, .f32, s[0]);
    }
    fn norm(w: *Writer, name: []const u8, n: u64) !void {
        try w.floats(name, &.{n}, 0.5, 1.5);
    }

    fn of(w: *Writer, i: usize, name: []const u8) ![]const u8 {
        return std.fmt.allocPrint(w.arena, "blk.{d}.{s}", .{ i, name });
    }
    fn gate(w: *Writer, prefix: []const u8, down: []const u8, rows: u64) !void {
        try w.norm(try std.fmt.allocPrint(w.arena, "{s}_norm.weight", .{prefix}), STREAMS);
        try w.matrix(try std.fmt.allocPrint(w.arena, "{s}_{s}.weight", .{ prefix, down }), &.{ STREAMS, rows });
        try w.matrix(try std.fmt.allocPrint(w.arena, "{s}_up.weight", .{prefix}), &.{ 256, STREAMS });
    }

    fn block(w: *Writer, i: usize, recurrent: bool) !void {
        try w.gate(try w.of(i, "hc_attn"), "down_inject", spindle.kernels.hyper_conn.LOW);
        try w.gate(try w.of(i, "hc_ffn"), "down_inject", spindle.kernels.hyper_conn.LOW);
        if (recurrent) {
            try w.matrix(try w.of(i, "attn_qkv_gate.weight"), &.{ EMBD, 12 * 1024 });
            try w.matrix(try w.of(i, "ssm_beta_alpha.weight"), &.{ EMBD, 64 });
            try w.matrix(try w.of(i, "ssm_out.weight"), &.{ 2 * EMBD, EMBD });
            try w.floats(try w.of(i, "ssm_conv1d.weight"), &.{ 4, 8 * 1024 }, -0.5, 0.5);
            try w.floats(try w.of(i, "ssm_a"), &.{HEADS}, -0.1, -0.01);
            try w.floats(try w.of(i, "ssm_dt.bias"), &.{HEADS}, -1, 1);
            try w.norm(try w.of(i, "ssm_norm.weight"), HD);
        } else {
            try w.matrix(try w.of(i, "attn_q.weight"), &.{ EMBD, 4 * EMBD });
            for ([_][]const u8{ "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight" }) |name| try w.matrix(try w.of(i, name), &.{ EMBD, 512 });
            try w.matrix(try w.of(i, "indexer.k_proj.weight"), &.{ EMBD, 128 });
            try w.matrix(try w.of(i, "attn_output.weight"), &.{ 2 * EMBD, EMBD });
            for ([_][]const u8{ "attn_q_norm.weight", "attn_k_norm.weight" }) |name| try w.norm(try w.of(i, name), 256);
            for ([_][]const u8{ "indexer.q_norm.weight", "indexer.k_norm.weight" }) |name| try w.norm(try w.of(i, name), 128);
        }
        try w.matrix(try w.of(i, "ffn_gate_inp.weight"), &.{ EMBD, moe.EXPERTS });
        try w.matrix(try w.of(i, "ffn_gate_inp_shexp.weight"), &.{EMBD});
        for ([_][]const u8{ "ffn_gate_exps.weight", "ffn_up_exps.weight" }) |name| try w.matrix(try w.of(i, name), &.{ EMBD, 512, moe.EXPERTS });
        try w.matrix(try w.of(i, "ffn_down_exps.weight"), &.{ 512, EMBD, moe.EXPERTS });
        for ([_][]const u8{ "ffn_gate_shexp.weight", "ffn_up_shexp.weight" }) |name| try w.matrix(try w.of(i, name), &.{ EMBD, 512 });
        try w.matrix(try w.of(i, "ffn_down_shexp.weight"), &.{ 512, EMBD });
    }

    fn write(w: *Writer, io: Io, path: []const u8) !void {
        try w.key("general.architecture", .string);
        try w.string(spindle.models.spec.deltanet_moe_key);
        inline for (.{
            .{ "block_count", TRUNK + 1 },      .{ "context_length", 8192 },                    .{ "embedding_length", EMBD },
            .{ "attention.head_count", 16 },    .{ "attention.head_count_kv", 2 },              .{ "expert_count", moe.EXPERTS },
            .{ "expert_used_count", moe.USED }, .{ "expert_feed_forward_length", 512 },         .{ "expert_shared_feed_forward_length", 512 },
            .{ "full_attention_interval", 2 },  .{ "hyper_connection.count", 4 },               .{ "hyper_connection.low_rank", 256 },
            .{ "nextn_predict_layers", 1 },     .{ "attention.indexer.top_k", 512 * sa.BLOCK }, .{ "embedding_length_per_layer_input", 128 },
            .{ "ple.heads_per_ngram", 8 },      .{ "ple.eos_token_id", VOCAB - 1 },             .{ "ple.ngram_size", 3 },
            .{ "ple.conv_kernel", 4 },
        }) |x| try w.number(x[0], x[1]);
        try w.numbers("ple.layers", &.{1});
        try w.numbers("ple.layer_multipliers", &.{ 0x9e3779b1, 0x85ebca77, 0xc2b2ae3d });
        const rows = 1000;
        var offsets: [16]u64 = undefined;
        for (&offsets, 0..) |*o, i| o.* = i * rows;
        try w.numbers("ple.head_vocab_sizes", &@as([16]u64, @splat(rows)));
        try w.numbers("ple.head_offsets", &offsets);
        try w.array("tokenizer.ggml.tokens", .string, VOCAB);
        for (0..VOCAB) |i| try w.string(try std.fmt.allocPrint(w.arena, "t{d}", .{i}));

        try w.matrix("token_embd.weight", &.{ EMBD, VOCAB });
        try w.matrix("output.weight", &.{ EMBD, VOCAB });
        try w.matrix("per_layer_token_embd.weight", &.{ 128, 16 * rows });
        try w.gate("output_hc", "down", 256);
        for (0..TRUNK + 1) |i| try w.block(i, i % 2 == 0 and i < TRUNK);
        try w.matrix("blk.1.ple_key.weight", &.{ EMBD, STREAMS });
        try w.matrix("blk.1.ple_value.weight", &.{ EMBD, EMBD });
        inline for (.{ "key", "query", "conv" }) |name| try w.norm("blk.1.ple_norm_" ++ name ++ ".weight", STREAMS);
        try w.floats("blk.1.ple_conv1d.weight", &.{ 4, STREAMS }, -0.5, 0.5);
        try w.gate(try w.of(TRUNK, "nextn.hc_head"), "down", 256);
        try w.norm(try w.of(TRUNK, "nextn.enorm.weight"), EMBD);
        try w.norm(try w.of(TRUNK, "nextn.hnorm.weight"), STREAMS);
        try w.matrix(try w.of(TRUNK, "nextn.eh_proj.weight"), &.{ 2 * EMBD, EMBD });

        const kvs = w.kvs;
        const body = w.head.written();
        var all: Io.Writer.Allocating = .init(w.arena);
        const o = &all.writer;
        try o.writeAll("GGUF");
        try o.writeInt(u32, 3, .little);
        try o.writeInt(u64, w.tensors.items.len, .little);
        try o.writeInt(u64, kvs, .little);
        try o.writeAll(body);
        for (w.tensors.items) |t| {
            try o.writeInt(u64, t.name.len, .little);
            try o.writeAll(t.name);
            try o.writeInt(u32, @intCast(t.dims.len), .little);
            for (t.dims) |d| try o.writeInt(u64, d, .little);
            try o.writeInt(u32, @backingInt(t.ty), .little);
            try o.writeInt(u64, t.at, .little);
        }
        try o.splatByteAll(0, std.mem.alignForward(usize, all.written().len, 32) - all.written().len);
        // Fails if there is a file already.
        const file = try Io.Dir.cwd().createFile(io, path, .{ .exclusive = true });
        defer file.close(io);
        try file.writeStreamingAll(io, all.written());
        try file.writeStreamingAll(io, w.data.items);
    }
};

/// A greedy continuation: its tokens and all predictions.
const Text = struct {
    toks: [GEN]u32 = undefined,
    logits: []f32,

    fn init(arena: Allocator) !Text {
        return .{ .logits = try arena.alloc(f32, GEN * VOCAB) };
    }
    /// `single`: evaluate one token at a time, without guesses.
    fn go(t: *Text, s: *Model.Stream, strength: ?f32, single: bool) !void {
        for (&t.toks, 0..) |*id, i| {
            @memcpy(t.logits[i * VOCAB ..][0..VOCAB], s.logits());
            id.* = (try sampler.best(s.logits())).id;
            if (i == 0) if (strength) |x| try s.steer(x);
            if (single) try s.eval(&.{id.*}, true) else try s.advance(id.*);
        }
    }
    fn same(a: *const Text, b: *const Text) bool {
        return std.mem.eql(u32, &a.toks, &b.toks) and std.mem.eql(u8, std.mem.sliceAsBytes(a.logits), std.mem.sliceAsBytes(b.logits));
    }
};

fn expect(ok: bool, comptime what: []const u8) !void {
    if (ok) return;
    std.debug.print("engine-test: {s}\n", .{what});
    return error.Mismatch;
}

/// A thread that starts a text and continues it.
const Agent = struct {
    m: *Model,
    want: []const u32,
    marks: []const usize,
    text: Text,
    strength: ?f32 = null,
    reused: usize = 0,
    failed: ?anyerror = null,

    fn work(a: *Agent) void {
        a.go() catch |e| {
            a.failed = e;
        };
    }
    fn go(a: *Agent) !void {
        const s = try a.m.start(a.want, a.marks);
        defer s.close();
        a.reused = s.reused;
        try a.text.go(s, a.strength, false);
    }
    fn all(agents: []Agent) !void {
        var threads: [engine.MAX_STREAMS]std.Thread = undefined;
        for (threads[0..agents.len], agents) |*t, *a| t.* = try std.Thread.spawn(.{}, work, .{a});
        for (threads[0..agents.len]) |t| t.join();
        for (agents) |a| if (a.failed) |e| return e;
    }
};

pub fn run(gpa: Allocator, io: Io, out: *Io.Writer, path: []const u8, device: usize) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng = std.Random.DefaultPrng.init(0x5eed_2047);
    const r = prng.random();
    {
        var temporary: std.heap.ArenaAllocator = .init(gpa);
        defer temporary.deinit();
        var w = Writer{ .arena = temporary.allocator(), .head = .init(temporary.allocator()), .r = r };
        try w.write(io, path);
    }
    defer Io.Dir.cwd().deleteFile(io, path) catch {};
    const deltas = try arena.alloc(f32, EDITED.len * HEADS * HD * HD);
    for (deltas) |*x| x.* = r.float(f32) - 0.5;
    const gains = try arena.alloc(f32, EDITED.len * HEADS * HD);
    for (gains) |*x| x.* = r.float(f32) - 0.5;
    const file = try std.fmt.allocPrint(arena, "{s}.stadapt", .{path});
    defer Io.Dir.cwd().deleteFile(io, file) catch {};

    const prompt = try arena.alloc(u32, 1500);
    for (prompt) |*x| x.* = r.uintLessThan(u32, VOCAB - 1);
    var opts = engine.Options{ .gpus = &.{device}, .context = 4096, .checkpoints = 16 };
    // What the engine computes without an adapter.
    var plain = try Text.init(arena);
    {
        const m = try Model.load(gpa, io, path, opts, out);
        defer m.deinit();
        {
            const s = try m.start(prompt, &.{});
            defer s.close();
            try plain.go(s, null, false);
            try std.testing.expectError(error.NoStateAdapter, s.steer(1));
        }
        try fanOut(arena, m, prompt, r, out);
    }
    opts.state_adapter = file;
    for ([_]bool{ false, true }) |with_gains| {
        const bytes = try state_adapter.build(arena, .{ .scale = 0.25, .heads = HEADS, .dim = HD, .blocks = &EDITED, .delta = std.mem.sliceAsBytes(deltas), .gain = if (with_gains) std.mem.sliceAsBytes(gains) else &.{} });
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = file, .data = bytes });
        const m = try Model.load(gpa, io, path, opts, out);
        defer m.deinit();
        try steering(arena, io, m, prompt, &plain, try state_adapter.Adapter.parse(bytes), out);
    }
    // An adapter for a block with attention.
    const wrong = try state_adapter.build(arena, .{ .heads = HEADS, .dim = HD, .blocks = &.{ 0, 1 }, .delta = std.mem.sliceAsBytes(deltas) });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = file, .data = wrong });
    if (Model.load(gpa, io, path, opts, null)) |m| {
        m.deinit();
        return error.Mismatch;
    } else |e| try expect(e == error.StateAdapterMismatch, "an adapter for another model");
    try out.writeAll("PASS engine\n");
}

/// All versions of the recurrent state of both shares.
fn download(arena: Allocator, m: *Model) ![2][]f32 {
    var x: [2][]f32 = undefined;
    for (&x, &m.ranks) |*o, *rank| {
        o.* = try arena.alloc(f32, @intCast(rank.recurrent.len / 4));
        try m.gpus[0].download(rank.recurrent, std.mem.sliceAsBytes(o.*));
    }
    return x;
}

fn steering(arena: Allocator, io: Io, m: *Model, prompt: []const u32, plain: *const Text, a: state_adapter.Adapter, out: *Io.Writer) !void {
    var texts: [5]Text = undefined;
    for (&texts) |*t| t.* = try .init(arena);
    // Not asked for, or with strength 0.
    for (texts[0..2], [_]?f32{ null, 0 }) |*t, strength| {
        try m.forget();
        const s = try m.start(prompt, &.{});
        defer s.close();
        try t.go(s, strength, false);
        try expect(t.same(plain), "strength 0 differs from no adapter");
    }

    // The edit itself: only the matrices of one version change, exactly as they should.
    try m.forget();
    {
        const s = try m.start(prompt, &.{});
        defer s.close();
        const amount = 0.6;
        const before = try download(arena, m);
        const logits = try arena.dupe(f32, s.logits());
        try s.steer(amount);
        try expect(std.mem.eql(f32, logits, s.logits()), "an edit changes the prediction before it");
        const after = try download(arena, m);
        const each: usize = @intCast(m.version_bytes / 4);
        for (before, after, 0..) |want, got, share| {
            for (EDITED, 0..) |b, i| {
                const rank = &m.ranks[share];
                const at: usize = @intCast((rank.blocks[b].mixer.recurrent.state.off - rank.recurrent.off) / 4);
                for (0..HEADS / 2) |h| {
                    // Key head 8 share + h % 8; each has two value heads, which follow each other in the file.
                    const from = 2 * (8 * share + h % 8) + h / 8;
                    var delta: [HD * HD]f32 = undefined;
                    var gain: [HD]f32 = undefined;
                    for (0..HD) |k| {
                        for (0..HD) |v| delta[v * HD + k] = a.delta(i, from, k, v);
                        if (a.gains) gain[k] = a.gain(i, from, k);
                    }
                    state_adapter.reference(want[s.slots[0] * each + at + h * HD * HD ..][0 .. HD * HD], &delta, if (a.gains) &gain else null, amount * a.scale, HD);
                }
            }
            for (want, got) |x, y| if (if (a.gains) @abs(x - y) > 1e-5 else @as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
                std.debug.print("got {d} want {d}\n", .{ y, x });
                try expect(false, "edited state");
            };
        }
    }

    // The same text with guesses and without, and next to one that is not edited.
    try m.forget();
    {
        const s = try m.start(prompt, &.{});
        defer s.close();
        try texts[2].go(s, 1, true);
    }
    try expect(!texts[2].same(plain), "an edit has no effect");
    try expect(std.mem.eql(f32, texts[2].logits[0..VOCAB], plain.logits[0..VOCAB]), "the first token depends on the edit");
    var pair = [_]Agent{
        .{ .m = m, .want = prompt, .marks = &.{}, .text = texts[3], .strength = 1 },
        .{ .m = m, .want = prompt, .marks = &.{}, .text = texts[4] },
    };
    try Agent.all(&pair);
    try expect(pair[0].text.same(&texts[2]), "guesses change an edited text");
    try expect(pair[1].text.same(plain), "an edit reaches another text");

    // A longer prompt that contains the edited answer reuses the part before the edit only.
    try m.forget();
    try Agent.all(pair[0..1]);
    const longer = try std.mem.concat(arena, u32, &.{ prompt, &pair[0].text.toks, prompt[0..100] });
    var again: [2]Text = .{ try .init(arena), try .init(arena) };
    for (&again, 0..) |*t, i| {
        if (i == 1) try m.forget();
        const s = try m.start(longer, &.{prompt.len});
        defer s.close();
        try expect(s.reused == if (i == 0) prompt.len else 0, "reuse after an edit");
        try t.go(s, null, false);
    }
    try expect(again[0].same(&again[1]), "an edit reaches a later text");

    const s = try m.start(prompt, &.{});
    defer s.close();
    var ns: [200]i96 = undefined;
    for (&ns) |*x| {
        const t0 = Io.Timestamp.now(io, .awake);
        try s.steer(0.001);
        x.* = t0.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds;
    }
    std.mem.sort(i96, &ns, {}, std.sort.asc(i96));
    try out.print("state edit{s}: PASS, {d} blocks in {d} us\n", .{ if (a.gains) " with gains" else "", EDITED.len, @divTrunc(ns[ns.len / 2], 1000) });
    try out.flush();
}

fn fanOut(arena: Allocator, m: *Model, prompt: []const u32, r: std.Random, out: *Io.Writer) !void {
    const N = engine.MAX_STREAMS;
    var wants: [N][]u32 = undefined;
    var needed = prompt.len;
    for (&wants, 0..) |*w, i| {
        w.* = try arena.alloc(u32, prompt.len + 70 + 40 * i);
        @memcpy(w.*[0..prompt.len], prompt);
        for (w.*[prompt.len..], 0..) |*x, k| x.* = if (k == 0) @intCast(i) else r.uintLessThan(u32, VOCAB - 1);
        needed += w.*.len - prompt.len;
    }
    // With a mark all evaluate the same batches. Without one, only the text that others wait for is sure to.
    for ([_][]const usize{ &.{prompt.len}, &.{} }) |marks| {
        var alone: [N]Text = undefined;
        for (&alone, wants) |*t, want| {
            t.* = try .init(arena);
            try m.forget();
            const s = try m.start(want, marks);
            defer s.close();
            try t.go(s, null, false);
        }
        for (0..3) |_| {
            var agents: [N]Agent = undefined;
            for (&agents, wants) |*a, want| a.* = .{ .m = m, .want = want, .marks = marks, .text = try .init(arena) };
            try m.forget();
            try Agent.all(&agents);
            var evaluated: usize = 0;
            var firsts: usize = 0;
            for (&agents, &alone) |*a, *t| {
                evaluated += a.want.len - a.reused;
                firsts += @intFromBool(a.reused == 0);
                if (marks.len > 0 or a.reused == 0) try expect(a.text.same(t), "a fork differs from a text of its own");
            }
            try out.print("fan-out {s} mark: {d} tokens evaluated, {d} without sharing\n", .{ if (marks.len > 0) "with" else "without", evaluated, needed + (N - 1) * prompt.len });
            if (marks.len > 0) try expect(evaluated == needed and firsts == 1, "a shared prompt was evaluated twice");
        }
    }
    // Texts that part shortly after the start of a batch. A division there would leave few tokens, for which other kernels
    // round differently.
    const near = try arena.dupe(u32, prompt);
    near[engine.MAX_BATCH + 20] ^= 1;
    const pair = [_][]const u32{ prompt, near };
    var alone: [2]Text = undefined;
    for (&alone, pair) |*t, want| {
        t.* = try .init(arena);
        try m.forget();
        const s = try m.start(want, &.{});
        defer s.close();
        try t.go(s, null, false);
    }
    for (0..8) |_| {
        var agents: [2]Agent = undefined;
        for (&agents, pair) |*a, want| a.* = .{ .m = m, .want = want, .marks = &.{}, .text = try .init(arena) };
        try m.forget();
        try Agent.all(&agents);
        for (&agents, &alone) |*a, *t| if (a.reused == 0) try expect(a.text.same(t), "a text changes the one it waits for");
    }
    try out.writeAll("fan-out: PASS\n");
    try out.flush();
}
