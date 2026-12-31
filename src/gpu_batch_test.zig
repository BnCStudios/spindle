//! Seeded CPU parity for the token-batch kernels: every weight format and grouping mode, expert routing, batched
//! DeltaNet, hyper-connections, n-gram injection and indexed attention, including state carried between batches.
const std = @import("std");
const spindle = @import("spindle");
const tp = spindle.vk.tp;
const pack = spindle.format.quant_pack;
const quant = spindle.format.quant;
const Type = spindle.format.gguf.GgmlType;
const mm = spindle.kernels.packed_matmul;
const tm = spindle.kernels.tile_matmul;
const hyper = spindle.kernels.hyper_conn;
const moe = spindle.kernels.moe;
const dn = spindle.kernels.deltanet_batch;
const sa = spindle.kernels.sparse_attn;
const ng = spindle.kernels.ngram_gate;
const dh = spindle.kernels.draft_head;
const br = spindle.kernels.batch_rows;
const se = spindle.kernels.state_edit;
const state_adapter = spindle.models.state_adapter;
const expert_placement = spindle.models.expert_placement;
const Allocator = std.mem.Allocator;
const bytesOf = std.mem.asBytes;
const eps: f32 = 1e-6;

const T = struct {
    gpu: tp.Gpu,
    cmd: tp.Cmd,
    arena: std.heap.ArenaAllocator,
    r: std.Random,
    out: *std.Io.Writer,
    worst: f32 = 0,
    checks: usize = 0,

    fn alloc(t: *T, comptime E: type, n: usize) ![]E {
        return t.arena.allocator().alloc(E, n);
    }
    fn randn(t: *T, n: usize) ![]f32 {
        const x = try t.alloc(f32, n);
        for (x) |*v| v.* = t.r.float(f32) * 2 - 1;
        return x;
    }
    fn put(t: *T, comptime E: type, x: []const E) !tp.Span {
        const s = try t.gpu.alloc(x.len * @sizeOf(E));
        try t.gpu.upload(s, std.mem.sliceAsBytes(x));
        return s;
    }
    fn zeros(t: *T, n: usize) !tp.Span {
        const s = try t.gpu.alloc(n * 4);
        try t.gpu.clear(s);
        return s;
    }
    fn get(t: *T, s: tp.Span, n: usize) ![]f32 {
        const x = try t.alloc(f32, n);
        try t.gpu.download(s, std.mem.sliceAsBytes(x));
        return x;
    }
    fn check(t: *T, s: tp.Span, want: []const f32, atol: f32, rtol: f32) !void {
        const got = try t.get(s, want.len);
        const e = spindle.compare(got, want, atol, rtol) catch |err| {
            for (got, want, 0..) |a, b, i| if (!(@abs(a - b) <= atol + rtol * @abs(b))) {
                std.debug.print("  first mismatch [{d}] got {d} want {d}\n", .{ i, a, b });
                break;
            };
            return err;
        };
        t.worst = @max(t.worst, e);
        t.checks += 1;
    }
    fn tileProduct(t: *T, o: tm.Options) !tp.Pipeline {
        var d = mm.Defs{};
        tm.defs(&d, o);
        return t.gpu.pipeline("tile_matmul", tm.source, d.items());
    }
    /// Compares results computed from 16-bit floats.
    fn checkHalf(t: *T, s: tp.Span, want: []const f32, scale: []const f32) !void {
        const got = try t.get(s, want.len);
        var err2: f64 = 0;
        var sum2: f64 = 0;
        for (got, want, scale) |a, b, m| {
            if (!(@abs(a - b) <= HALF_ERROR * m)) {
                std.debug.print("  got {d} want {d}, magnitude {d}\n", .{ a, b, m });
                return error.Mismatch;
            }
            err2 += @as(f64, a - b) * (a - b);
            sum2 += @as(f64, b) * b;
            t.worst = @max(t.worst, @abs(a - b));
        }
        if (!(@sqrt(err2 / sum2) <= 1e-3)) return error.Mismatch;
        t.checks += 1;
    }
    /// Compares against a per-element rounding bound of `rel` times the magnitude of the summed terms.
    fn checkScaled(t: *T, s: tp.Span, want: []const f32, scale: []const f32, rel: f32) !void {
        const got = try t.get(s, want.len);
        var ratio: f32 = 0;
        var err2: f64 = 0;
        var sum2: f64 = 0;
        for (got, want, scale) |a, b, m| {
            err2 += @as(f64, a - b) * (a - b);
            sum2 += @as(f64, b) * b;
            if (!std.math.isFinite(a)) return error.Mismatch;
            t.worst = @max(t.worst, @abs(a - b));
            ratio = @max(ratio, @abs(a - b) / @max(m, 1e-6));
        }
        // The bound is loose for a single term, so the whole vector must also agree closely.
        const l2 = @sqrt(err2 / sum2);
        if (!(ratio <= rel) or !(l2 <= 5e-6)) {
            std.debug.print("  error/magnitude {e} (limit {e}), relative L2 {e}\n", .{ ratio, rel, l2 });
            return error.Mismatch;
        }
        t.checks += 1;
    }
    fn pipe(t: *T, name: []const u8, src: []const u8, shape: mm.Shape, flags: []const []const u8) !tp.Pipeline {
        return makePipe(&t.gpu, name, src, shape, flags);
    }
    fn matmul(t: *T, o: mm.Options) !tp.Pipeline {
        var d = mm.Defs{};
        mm.defs(&d, o, t.gpu.ctx.subgroup_size);
        return t.gpu.pipeline(@tagName(o.ty), mm.source, d.items());
    }
    /// Random native rows, uploaded packed. Returns the dense reference as well.
    fn matrix(t: *T, ty: Type, rows: usize, cols: usize) !Mat {
        const nb = pack.nativeBytes(ty, cols);
        const raw = try t.alloc(u8, nb * rows);
        pack.randomBlocks(ty, t.r, raw);
        const l = pack.layout(ty).?;
        const data = try t.alloc(u32, l.dataWords(rows, cols));
        const head = try t.alloc(u32, @max(4, l.headWords(rows, cols)));
        const dense = try t.alloc(f32, rows * cols);
        const dw = l.dataWords(1, cols);
        const hw = l.headWords(1, cols);
        for (0..rows) |i| {
            try pack.packRow(ty, raw[i * nb ..][0..nb], cols, data[i * dw ..][0..dw], head[i * hw ..][0..hw]);
            try quant.dequantRow(ty, raw[i * nb ..][0..nb], dense[i * cols ..][0..cols]);
        }
        return .{ .data = try t.put(u32, data), .head = try t.put(u32, head), .w = dense, .cols = cols };
    }
    /// Uploads `width` values of `x` for each token of a batch, other ones for those that will be taken back.
    fn slice(t: *T, x: []const f32, width: usize, f: *const Follow) !tp.Span {
        const y = try t.alloc(f32, f.n * width);
        var o = y;
        for (f.runs) |r| {
            for (o[0 .. r.n * width], x[f.at[r.of] * width ..][0 .. r.n * width], 0..) |*v, w, i| v.* = if (i < r.keep * width) w else 0.7 - w;
            o = o[r.n * width ..];
        }
        return t.put(f32, y);
    }
    /// Compares the results of the tokens that stay.
    fn checkRuns(t: *T, y: tp.Span, want: []const f32, width: usize, f: *const Follow, atol: f32, rtol: f32) !void {
        var first: u64 = 0;
        for (f.runs) |r| {
            try t.check(y.sub(first * width * 4, r.keep * width * 4), want[f.at[r.of] * width ..][0 .. r.keep * width], atol, rtol);
            first += r.n;
        }
    }
    fn done(t: *T, name: []const u8) !void {
        if (t.checks == 0) return error.NoComparison;
        try t.out.print("{s} PASS (checks={d}, max_abs={d:.8})\n", .{ name, t.checks, t.worst });
        try t.out.flush();
        t.worst = 0;
        t.checks = 0;
        _ = t.arena.reset(.retain_capacity);
        t.gpu.reset();
    }
};

/// The next `n` tokens of a sequence, of which the first `keep` stay in it.
const Run = struct { of: usize = 0, n: u32, keep: u32 };

/// Two sequences that both follow the reference, so that a batch can continue either or both.
const Follow = struct {
    /// Versions of the state: one for each sequence and one for each guess.
    const VERSIONS = 9;
    at: [2]usize = .{ 0, 0 },
    live: [2]u32 = .{ 3, 0 },
    runs: []const Run = &.{},
    n: u32 = 0,
    rows: [32]br.Row = undefined,

    /// `cache` and `tail`: first rows of the second sequence.
    fn start(f: *Follow, t: *T, runs: []const Run, cache: u32, tail: u32) !tp.Span {
        f.runs = runs;
        f.n = 0;
        var free: u32 = 0;
        for (runs) |r| {
            const first = f.n;
            for (0..r.n) |i| {
                const row = &f.rows[f.n];
                row.* = .{ .pos = @intCast(f.at[r.of] + i), .cache = if (r.of == 1) cache else 0, .tail = if (r.of == 1) tail else 0, .first = first };
                if (i == 0) {
                    row.load = f.live[r.of];
                    row.store = row.load;
                } else {
                    while (std.mem.indexOfScalar(u32, &f.live, free) != null) free += 1;
                    row.store = @min(free, VERSIONS - 1);
                    free += 1;
                }
                f.n += 1;
            }
        }
        return t.put(br.Row, f.rows[0..f.n]);
    }
    /// Several versions are kept.
    fn track(f: *const Follow) bool {
        return f.runs.len > 1 or f.runs[0].keep < f.runs[0].n;
    }
    fn next(f: *Follow) void {
        var first: usize = 0;
        for (f.runs) |r| {
            f.live[r.of] = f.rows[first + if (f.track()) r.keep - 1 else r.n - 1].store;
            f.at[r.of] += r.keep;
            first += r.n;
        }
    }
};

pub fn makePipe(gpu: *tp.Gpu, name: []const u8, src: []const u8, shape: mm.Shape, flags: []const []const u8) !tp.Pipeline {
    var d = mm.Defs{};
    mm.shapeDefs(&d, shape);
    mm.flagDefs(&d, flags);
    return gpu.pipeline(name, src, d.items());
}

const Mat = struct {
    data: tp.Span,
    head: tp.Span,
    w: []f32,
    cols: usize,
    fn dot(m: Mat, row: usize, x: []const f32) f32 {
        var s: f64 = 0;
        for (m.w[row * m.cols ..][0..m.cols], x[0..m.cols]) |a, b| s += @as(f64, a) * b;
        return @floatCast(s);
    }
    /// Sum of term magnitudes: the scale that bounds FP32 rounding when terms cancel.
    fn mag(m: Mat, row: usize, x: []const f32) f32 {
        var s: f64 = 0;
        for (m.w[row * m.cols ..][0..m.cols], x[0..m.cols]) |a, b| s += @abs(@as(f64, a) * b);
        return @floatCast(s);
    }
};

fn sigm(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}
fn silu(x: f32) f32 {
    return x * sigm(x);
}
fn dot(a: []const f32, b: []const f32) f32 {
    var s: f32 = 0;
    for (a, b) |x, y| s += x * y;
    return s;
}
fn rmsNorm(x: []const f32, w: []const f32, out: []f32) void {
    const k = 1 / @sqrt(dot(x, x) / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, w, out) |a, b, *o| o.* = a * k * b;
}

pub fn run(gpa: Allocator, io: std.Io, out: *std.Io.Writer, index: ?usize) !void {
    var t: T = .{ .gpu = try tp.Gpu.init(gpa, index orelse 0), .cmd = undefined, .arena = .init(gpa), .r = undefined, .out = out };
    defer t.gpu.deinit();
    defer t.arena.deinit();
    t.cmd = try tp.Cmd.init(&t.gpu, .{ .max_sets = 256 });
    defer t.cmd.deinit();
    var prng = std.Random.DefaultPrng.init(0x5eed_2047);
    t.r = prng.random();
    try out.print("batch kernels, subgroup {d}\n", .{t.gpu.ctx.subgroup_size});
    for (pack.all_types) |ty| try products(&t, ty);
    try sameBits(&t);
    if (t.gpu.ctx.matrices) {
        for (pack.all_types) |ty| try tiles(&t, ty);
        try t.done("tile_products");
        try tiledExpert(&t);
    }
    try streams(&t, .full);
    try streams(&t, .half);
    if (t.gpu.ctx.matrices) try streams(&t, .tiled);
    try routing(&t, .iq3_s, false);
    try routing(&t, .iq4_xs, false);
    if (t.gpu.ctx.matrices) try routing(&t, .iq3_s, true);
    try dividedExperts(&t, false);
    if (t.gpu.ctx.matrices) try dividedExperts(&t, true);
    try rankedExperts(&t, false);
    if (t.gpu.ctx.matrices) try rankedExperts(&t, true);
    try mixing(&t);
    try recurrence(&t);
    try stateEdit(&t, io);
    try ngram(&t);
    try attention(&t);
    try select(&t);
    try longAttention(&t);
    try draftEnds(&t);
}

fn products(t: *T, ty: Type) !void {
    for ([_]u32{ 2048, 256 }) |cols| for ([_]u32{ 1, 2, 4 }) |k| {
        const rows = 44;
        const n = 5;
        const o = mm.Options{ .ty = ty, .cols = cols, .k = k, .rows_per_wg = 16 };
        const p = try t.matmul(o);
        const m = try t.matrix(ty, rows, cols);
        const x = try t.randn(n * cols);
        const want = try t.alloc(f32, n * rows);
        for (0..n) |i| for (0..rows) |r| {
            want[i * rows + r] = m.dot(r, x[i * cols ..]);
        };
        const y = try t.zeros(n * rows);
        try t.cmd.begin();
        try t.cmd.dispatch(&p, &.{ m.data, m.head, try t.put(f32, x), y }, bytesOf(&mm.Push{ .n_tok = n, .rows = rows, .x_stride = cols, .y_stride = rows }), mm.groups(o, rows, n, 1));
        try t.cmd.finishAndRun();
        try t.check(y, want, 2e-4, 1e-4);
    };
    try t.done(@tagName(ty));
}

/// Speculative decoding relies on it: the products of a token do not depend on the other tokens of its batch.
fn sameBits(t: *T) !void {
    const n = 7;
    // The second number of rows leaves places in the last workgroup free.
    for ([_]u32{ 24, 28 }, [_]u32{ 8, 12 }) |rows, rows_per_wg| for (pack.all_types) |ty| for ([_]mm.Mode{ .plain, .expert_in, .stream_down, .mix_streams }) |mode| {
        const streams_in: u32 = if (mode == .stream_down) 4 else 1;
        const cols: u32 = if (mode == .mix_streams) 256 else 2048;
        const o = mm.Options{ .ty = ty, .mode = mode, .cols = cols, .k = 4, .rows_per_wg = rows_per_wg, .group = .dense };
        const p = try t.matmul(o);
        const m = try t.matrix(ty, 4 * rows, cols);
        const width = streams_in * cols;
        const x = try t.put(f32, try t.randn(n * width));
        const xn = try t.put(f32, try t.randn(n * 4 * rows));
        const nul = try t.zeros(4);
        const y = [2]tp.Span{ try t.zeros(n * rows), try t.zeros(n * rows) };
        try t.cmd.begin();
        for (0..n + 1) |i| {
            const count: u32 = if (i == n) n else 1;
            const at = if (i == n) 0 else i;
            const push = mm.Push{ .n_tok = count, .rows = rows, .x_stride = width, .y_stride = rows, .z_rows = rows, .z_x = cols, .x_off = @intCast(at * width), .y_off = @intCast(at * rows) };
            const b = [_]tp.Span{ m.data, m.head, x, if (i == n) y[1] else y[0], if (mode == .mix_streams) xn.sub(at * 4 * rows * 4, count * 4 * rows * 4) else nul, nul };
            try t.cmd.dispatch(&p, b[0..mm.bindings(mode)], bytesOf(&push), mm.groups(o, rows, count, 1));
        }
        try t.cmd.finishAndRun();
        const alone = try t.get(y[0], n * rows);
        const together = try t.get(y[1], n * rows);
        var other: usize = 0;
        for (alone, together) |a, b| other += @intFromBool(@as(u32, @bitCast(a)) != @as(u32, @bitCast(b)));
        if (other > 0) {
            std.debug.print("  {t} {t}: {d} of {d} values depend on the batch\n", .{ ty, mode, other, alone.len });
            return error.Mismatch;
        }
        t.checks += 1;
    };
    try t.done("same_bits");
}

/// 16-bit inputs and weights bound the error relative to the summed magnitudes.
const HALF_ERROR = 1.5 / 1024.0;

fn tiles(t: *T, ty: Type) !void {
    for ([_]u32{ 2048, 256 }) |cols| {
        const rows = 84;
        const n = 134; // two groups of tokens, the second one partly filled
        const p = try t.tileProduct(.{ .ty = ty, .cols = cols });
        const m = try t.matrix(ty, rows, cols);
        const x = try t.randn(n * cols);
        const want = try t.alloc(f32, n * rows);
        const scale = try t.alloc(f32, n * rows);
        for (0..n) |i| for (0..rows) |r| {
            want[i * rows + r] = m.dot(r, x[i * cols ..]);
            scale[i * rows + r] = m.mag(r, x[i * cols ..]);
        };
        const y = try t.zeros(n * rows);
        try t.cmd.begin();
        try t.cmd.dispatch(&p, &.{ m.data, m.head, try t.put(f32, x), y }, bytesOf(&mm.Push{ .n_tok = n, .rows = rows, .x_stride = cols, .y_stride = rows }), tm.groups(.plain, rows, n, 1));
        try t.cmd.finishAndRun();
        try t.checkHalf(y, want, scale);
    }
}

fn tiledExpert(t: *T) !void {
    const rows = 40;
    const n = 134; // two groups of tokens, the second one partly filled
    const p = try t.tileProduct(.{ .ty = .q4_k, .mode = .expert_in });
    const m = try t.matrix(.q4_k, 2 * rows, 2048);
    const x = try t.randn(n * 2048);
    const y = try t.zeros(n * rows);
    try t.cmd.begin();
    try t.cmd.dispatch(&p, &.{ m.data, m.head, try t.put(f32, x), y }, bytesOf(&mm.Push{ .n_tok = n, .rows = rows, .y_stride = rows }), tm.groups(.expert_in, rows, n, 1));
    try t.cmd.finishAndRun();
    const want = try t.alloc(f32, n * rows);
    const scale = try t.alloc(f32, n * rows);
    for (0..n) |i| {
        const xi = x[i * 2048 ..];
        for (0..rows) |r| {
            want[i * rows + r] = silu(m.dot(r, xi)) * m.dot(rows + r, xi);
            scale[i * rows + r] = m.mag(r, xi) * m.mag(rows + r, xi);
        }
    }
    try t.checkHalf(y, want, scale);
    try t.done("tile_expert");
}

const Precision = enum { full, half, tiled };

fn streams(t: *T, precision: Precision) !void {
    const half = precision != .full;
    const tiled = precision == .tiled;
    const n: u32 = if (tiled) 18 else 3;
    const res = try t.randn(n * 8192);
    const mine = try t.randn(n * 2048);
    const peer = try t.randn(n * 2048);
    if (half) for (mine, peer) |*a, *b| {
        a.* = @as(f16, @floatCast(a.*));
        b.* = @as(f16, @floatCast(b.*));
    };
    const packed_peer = try t.alloc(f16, peer.len);
    for (packed_peer, peer) |*a, b| a.* = @floatCast(b);
    const low = try t.randn(n * 260);
    const gamma = try t.randn(8192);
    const sg = t.gpu.ctx.subgroup_size;
    const p = try t.pipe("combine", hyper.source, .{ .subgroup = sg }, if (half) &.{ "COMBINE", "PEER", "NORM", "HALF" } else &.{ "COMBINE", "PEER", "NORM" });
    const d_res = try t.put(f32, res);
    const d_low = try t.put(f32, low);
    const xn = try t.zeros(n * 8192);
    const want = try t.alloc(f32, n * 8192);
    for (0..n) |i| for (0..4) |s| {
        const w = 2 * sigm(low[i * 260 + 256 + s]);
        const r = res[(i * 4 + s) * 2048 ..][0..2048];
        for (r, mine[i * 2048 ..][0..2048], peer[i * 2048 ..][0..2048]) |*a, b, c| a.* += (b + c) * w;
        rmsNorm(r, gamma[s * 2048 ..][0..2048], want[(i * 4 + s) * 2048 ..][0..2048]);
    };
    // Both gate projections of the next module.
    const o = mm.Options{ .ty = .q8_0, .mode = .mix_streams, .cols = 256, .k = 2, .rows_per_wg = 64 };
    const pm = try t.matmul(o);
    const up = try t.matrix(.q8_0, 8192, 256);
    const mixed = try t.zeros(n * 2048);
    const down = try t.matrix(.q8_0, 4 * 260, 2048);
    const next = try t.zeros(n * 260);
    const push_down = mm.Push{ .n_tok = n, .rows = 260, .x_stride = 8192, .y_stride = if (tiled) 1040 else 260, .z_rows = 260, .z_x = 2048, .z_y = 260 };
    const push_up = mm.Push{ .n_tok = n, .rows = 2048, .x_stride = 260 };
    try t.cmd.begin();
    try t.cmd.dispatch(&p, &.{ d_res, try t.put(f32, mine), if (half) try t.put(f16, packed_peer) else try t.put(f32, peer), d_low, xn, try t.put(f32, gamma) }, bytesOf(&hyper.Push{ .n_tok = n, .eps = eps }), .{ n, 1, 1 });
    t.cmd.sync();
    if (tiled) {
        const four = try t.zeros(n * 1040);
        const pd = try t.tileProduct(.{ .ty = .q8_0 });
        try t.cmd.dispatch(&pd, &.{ down.data, down.head, xn, four }, bytesOf(&push_down), tm.groups(.plain, 260, n, 4));
        t.cmd.sync();
        try t.cmd.dispatch(&try t.pipe("low", tm.low, .{ .subgroup = sg }, &.{}), &.{ four, next }, &.{}, .{ n, 1, 1 });
        t.cmd.sync();
        const pt = try t.tileProduct(.{ .ty = .q8_0, .mode = .mix_streams, .cols = 256 });
        try t.cmd.dispatch(&pt, &.{ up.data, up.head, next, mixed, xn }, bytesOf(&push_up), tm.groups(.mix_streams, 2048, n, 1));
    } else {
        const od = mm.Options{ .ty = .q8_0, .mode = .stream_down, .k = 2, .rows_per_wg = 12 };
        try t.cmd.dispatch(&try t.matmul(od), &.{ down.data, down.head, xn, next }, bytesOf(&push_down), mm.groups(od, 260, n, 1));
        t.cmd.sync();
        try t.cmd.dispatch(&pm, &.{ up.data, up.head, next, mixed, xn }, bytesOf(&push_up), mm.groups(o, 2048, n, 1));
    }
    try t.cmd.finishAndRun();
    try t.check(d_res, res, 1e-5, 1e-5);
    try t.check(xn, want, 1e-4, 1e-4);
    const wl = try t.alloc(f32, n * 260);
    const wm = try t.alloc(f32, n * 2048);
    for (0..n) |i| {
        const l = wl[i * 260 ..][0..260];
        for (l, 0..) |*o_low, r| {
            var s: f32 = 0;
            for (0..4) |z| s += down.dot(z * 260 + r, want[(i * 4 + z) * 2048 ..]);
            o_low.* = if (r < 256) silu(0.25 * s) else 0.25 * s;
        }
        for (0..2048) |d| {
            var s: f32 = 0;
            for (0..4) |z| s += want[(i * 4 + z) * 2048 + d] * sigm(up.dot(z * 2048 + d, l));
            wm[i * 2048 + d] = 0.25 * s;
        }
    }
    const tol: [2]f32 = if (tiled) .{ 2e-2, 2e-3 } else .{ 1e-4, 1e-4 };
    try t.check(next, wl, tol[0], tol[1]);
    try t.check(mixed, wm, tol[0], tol[1]);
    try t.done(switch (precision) {
        .full => "hyper_conn",
        .half => "hyper_conn_half",
        .tiled => "hyper_conn_tiled",
    });
}

const Pick = struct { id: [8]usize, w: [8]f32 };
fn pick(logits: []const f32) Pick {
    var p: Pick = undefined;
    var used: [256]bool = @splat(false);
    var sum: f32 = 0;
    for (0..8) |k| {
        var best: usize = 256;
        for (0..256) |e| if (!used[e] and (best == 256 or logits[e] > logits[best])) {
            best = e;
        };
        used[best] = true;
        p.id[k] = best;
        p.w[k] = @exp(logits[best] - logits[p.id[0]]);
        sum += p.w[k];
    }
    for (&p.w) |*w| w.* /= sum;
    return p;
}

fn routing(t: *T, ty: Type, tiled: bool) !void {
    const hid = 16;
    const rows = 24;
    const cap = 80;
    const k: u32 = if (tiled) tm.TOKENS else 4;
    const sg = t.gpu.ctx.subgroup_size;
    const in = try t.matrix(ty, 256 * hid * 2, 2048);
    const down = try t.matrix(.q4_k, 256 * rows, 256);
    const count = try t.zeros(256);
    for ([_]u32{ if (tiled) 70 else 11, 1 }) |n| {
        const single = n == 1;
        if (single and tiled) continue;
        const logits = try t.randn(n * 260);
        // Skew the router so that some lists span several groups.
        for (0..n) |i| logits[i * 260 + 7] += 3; // in every selection
        const x = try t.randn(n * 2048);
        const list = try t.zeros(256 * cap);
        const wt = try t.zeros(n * 8);
        const grp = try t.zeros(1024);
        const h = try t.zeros(n * 8 * 256);
        const o = try t.zeros(n * 8 * rows);
        const ptop = try t.pipe("topk", moe.topk, .{ .subgroup = sg }, if (single) &.{} else &.{"LISTS"});
        const pplan = try t.pipe("plan", moe.plan, .{ .subgroup = sg, .k = k }, &.{});
        const oi = mm.Options{ .ty = ty, .mode = .expert_in, .k = if (single) 1 else k, .rows_per_wg = 8, .group = if (single) .single else .lists };
        const oo = mm.Options{ .ty = .q4_k, .mode = .expert_out, .cols = 256, .k = if (single) 1 else k, .rows_per_wg = 16, .group = if (single) .single else .lists };
        const pin = if (tiled) try t.tileProduct(.{ .ty = oi.ty, .mode = oi.mode, .group = .lists }) else try t.matmul(oi);
        const pout = if (tiled) try t.tileProduct(.{ .ty = oo.ty, .mode = oo.mode, .cols = 256, .group = .lists }) else try t.matmul(oo);
        try t.cmd.begin();
        try t.cmd.dispatch(&ptop, &.{ try t.put(f32, logits), list, wt, count }, bytesOf(&moe.TopKPush{ .cap = cap }), .{ n, 1, 1 });
        t.cmd.sync();
        if (!single) {
            try t.cmd.dispatch(&pplan, &.{ count, grp }, bytesOf(&moe.PlanPush{ .in_groups = if (tiled) 1 else 2, .out_groups = if (tiled) 1 else 2 }), .{ 1, 1, 1 });
            t.cmd.barrier();
        }
        const b_in = [_]tp.Span{ in.data, in.head, try t.put(f32, x), h, grp, list };
        const b_out = [_]tp.Span{ down.data, down.head, h, o, grp, list };
        const push_in = mm.Push{ .n_tok = n, .rows = hid, .y_stride = 256, .aux = cap };
        const push_out = mm.Push{ .n_tok = n, .rows = rows, .x_stride = 256, .y_stride = rows, .aux = cap };
        if (single) {
            try t.cmd.dispatch(&pin, &b_in, bytesOf(&push_in), .{ 2, 8, 1 });
            t.cmd.sync();
            try t.cmd.dispatch(&pout, &b_out, bytesOf(&push_out), .{ 2, 8, 1 });
        } else {
            try t.cmd.dispatchIndirect(&pin, &b_in, bytesOf(&push_in), grp);
            t.cmd.sync();
            try t.cmd.dispatchIndirect(&pout, &b_out, bytesOf(&push_out), grp.sub(16, 16));
        }
        try t.cmd.finishAndRun();
        const ww = try t.alloc(f32, n * 8);
        const wo = try t.alloc(f32, n * 8 * rows);
        const so = try t.alloc(f32, n * 8 * rows);
        for (0..n) |i| {
            const p = pick(logits[i * 260 ..][0..256]);
            for (0..8) |s| {
                ww[i * 8 + s] = p.w[s];
                var hv: [256]f32 = @splat(0);
                var hm: [256]f32 = @splat(0);
                for (0..hid) |r| {
                    const row = p.id[s] * 2 * hid + r;
                    const xi = x[i * 2048 ..];
                    hv[r] = silu(in.dot(row, xi)) * in.dot(row + hid, xi);
                    hm[r] = in.mag(row, xi) * in.mag(row + hid, xi);
                }
                for (0..rows) |r| {
                    wo[(i * 8 + s) * rows + r] = down.dot(p.id[s] * rows + r, &hv);
                    so[(i * 8 + s) * rows + r] = down.mag(p.id[s] * rows + r, &hm);
                }
            }
        }
        try t.check(wt, ww, 1e-5, 1e-5);
        if (tiled) try t.checkHalf(o, wo, so) else try t.checkScaled(o, wo, so, 5e-7);
    }
    try t.done(if (tiled) "expert_routing_tiled" else if (ty == .iq3_s) "expert_routing_iq3_s" else "expert_routing_iq4_xs");
}

/// Experts divided between device and host memory give the results of the undivided matrices bit for bit.
fn dividedExperts(t: *T, tiled: bool) !void {
    const hid = 16;
    const rows = 24;
    const cap = 80;
    const k: u32 = if (tiled) tm.TOKENS else 4;
    const types = [2]Type{ .iq3_s, .q4_k };
    const each = [2]usize{ 2 * hid, rows };
    const cols = [2]usize{ 2048, 256 };
    const whole = [2]Mat{ try t.matrix(types[0], 256 * each[0], cols[0]), try t.matrix(types[1], 256 * each[1], cols[1]) };
    const count = try t.zeros(256);
    for ([_]u32{ if (tiled) 70 else 11, 1 }) |n| {
        const single = n == 1;
        if (single and tiled) continue;
        const logits = try t.put(f32, try t.randn(n * 260));
        const x = try t.put(f32, try t.randn(n * 2048));
        const list = try t.zeros(256 * cap);
        const wt = try t.zeros(n * 8);
        const grp = try t.zeros(1024);
        const ptop = try t.pipe("topk", moe.topk, .{ .subgroup = t.gpu.ctx.subgroup_size }, if (single) &.{} else &.{"LISTS"});
        const pplan = try t.pipe("plan", moe.plan, .{ .subgroup = t.gpu.ctx.subgroup_size, .k = k }, &.{});
        var want: []const f32 = &.{};
        // All experts on the device, then some, none, and all but one.
        for ([_]u32{ 256, 100, 0, 255 }) |pinned| {
            const partial = pinned > 0 and pinned < 256;
            // First expert and number, then the data and head of both matrices.
            const Pool = struct { first: u32, n: u32, m: [2][2]tp.Span };
            var pools: [2]Pool = undefined;
            var n_pool: usize = 0;
            if (pinned > 0) {
                pools[0] = .{ .first = 0, .n = pinned, .m = .{ .{ whole[0].data, whole[0].head }, .{ whole[1].data, whole[1].head } } };
                n_pool = 1;
            }
            try t.cmd.begin();
            if (pinned < 256) {
                const p = &pools[n_pool];
                p.* = .{ .first = pinned, .n = 256 - pinned, .m = undefined };
                n_pool += 1;
                for (types, each, cols, whole, &p.m) |ty, r, c, m, *to| {
                    const l = pack.layout(ty).?;
                    for ([_]tp.Span{ m.data, m.head }, [_]usize{ l.dataWords(r, c), l.headWords(r, c) }, to) |from, words, *s| {
                        const bytes = try t.alloc(u8, (256 - pinned) * words * 4);
                        try t.gpu.download(from.sub(pinned * words * 4, bytes.len), bytes);
                        s.* = try t.gpu.reserve(bytes.len, .host);
                        try t.gpu.upload(s.*, bytes);
                    }
                }
            }
            const oi = mm.Options{ .ty = types[0], .mode = .expert_in, .k = if (single) 1 else k, .rows_per_wg = 8, .group = if (single) .single else .lists, .partial = partial };
            const oo = mm.Options{ .ty = types[1], .mode = .expert_out, .cols = 256, .k = oi.k, .rows_per_wg = 16, .group = oi.group, .partial = partial };
            const pin = if (tiled) try t.tileProduct(.{ .ty = oi.ty, .mode = oi.mode, .group = .lists, .partial = partial }) else try t.matmul(oi);
            const pout = if (tiled) try t.tileProduct(.{ .ty = oo.ty, .mode = oo.mode, .cols = 256, .group = .lists, .partial = partial }) else try t.matmul(oo);
            const h = try t.zeros(n * 8 * 256);
            const o = try t.zeros(n * 8 * rows);
            try t.cmd.dispatch(&ptop, &.{ logits, list, wt, count }, bytesOf(&moe.TopKPush{ .cap = cap }), .{ n, 1, 1 });
            t.cmd.sync();
            if (!single) {
                try t.cmd.dispatch(&pplan, &.{ count, grp }, bytesOf(&moe.PlanPush{ .in_groups = if (tiled) 1 else 2, .out_groups = if (tiled) 1 else 2 }), .{ 1, 1, 1 });
                t.cmd.barrier();
            }
            for (pools[0..n_pool]) |p| {
                const push = mm.Push{ .n_tok = n, .rows = hid, .y_stride = 256, .aux = cap, .row0 = if (partial) p.first else 0, .z_rows = if (partial) p.n else 0 };
                const b = [_]tp.Span{ p.m[0][0], p.m[0][1], x, h, grp, list };
                if (single) try t.cmd.dispatch(&pin, &b, bytesOf(&push), .{ 2, 8, 1 }) else try t.cmd.dispatchIndirect(&pin, &b, bytesOf(&push), grp);
            }
            t.cmd.sync();
            for (pools[0..n_pool]) |p| {
                const push = mm.Push{ .n_tok = n, .rows = rows, .x_stride = 256, .y_stride = rows, .aux = cap, .row0 = if (partial) p.first else 0, .z_rows = if (partial) p.n else 0 };
                const b = [_]tp.Span{ p.m[1][0], p.m[1][1], h, o, grp, list };
                if (single) try t.cmd.dispatch(&pout, &b, bytesOf(&push), .{ 2, 8, 1 }) else try t.cmd.dispatchIndirect(&pout, &b, bytesOf(&push), grp.sub(16, 16));
            }
            try t.cmd.finishAndRun();
            const got = try t.get(o, n * 8 * rows);
            if (pinned == 256) {
                for (got) |v| if (v == 0) return error.BadTest;
                want = got;
                continue;
            }
            if (!std.mem.eql(u32, @ptrCast(got), @ptrCast(want))) {
                std.debug.print("  {d} tokens, {d} experts on the device: results differ\n", .{ n, pinned });
                return error.Mismatch;
            }
            t.checks += 1;
        }
    }
    try t.done(if (tiled) "divided_experts_tiled" else "divided_experts");
}

/// Any experts can be pinned, for example the most used ones: outputs and weights stay the same bit for bit, even if router
/// logits are equal, and the counters show what was selected.
fn rankedExperts(t: *T, tiled: bool) !void {
    const hid = 16;
    const rows = 24;
    const cap = 80;
    const k: u32 = if (tiled) tm.TOKENS else 4;
    const types = [2]Type{ .iq3_s, .q4_k };
    const each = [2]usize{ 2 * hid, rows };
    const cols = [2]usize{ 2048, 256 };
    var whole: [2][2][]u8 = undefined;
    var per: [2][2]usize = undefined; // bytes of an expert
    for (types, each, cols, &whole, &per) |ty, r, c, *to, *size| {
        const m = try t.matrix(ty, 256 * r, c);
        const l = pack.layout(ty).?;
        size.* = .{ l.dataWords(r, c) * 4, l.headWords(r, c) * 4 };
        for ([_]tp.Span{ m.data, m.head }, to, size) |from, *bytes, n| {
            bytes.* = try t.alloc(u8, 256 * n);
            try t.gpu.download(from, bytes.*);
        }
    }
    const count = try t.zeros(256);
    const sg = t.gpu.ctx.subgroup_size;
    for ([_]u32{ if (tiled) 70 else 11, 1 }) |n| {
        const single = n == 1;
        if (single and tiled) continue;
        const raw = try t.randn(n * 260);
        // More equal logits at the top than can be selected.
        for (0..n) |i| for (0..11) |j| {
            raw[i * 260 + (i * 13 + j * 23) % 256] = 2;
        };
        const logits = try t.put(f32, raw);
        const x = try t.put(f32, try t.randn(n * 2048));
        const list = try t.zeros(256 * cap);
        const grp = try t.zeros(1024);
        const pplan = try t.pipe("plan", moe.plan, .{ .subgroup = sg, .k = k }, &.{});
        var want: [2][]const f32 = undefined;
        // All on the device without a table of places, then random ones: some, all, one and none.
        for ([_]?u32{ null, 100, 256, 1, 0 }) |pinned| {
            var homes: [256]expert_placement.Home = @splat(.host);
            @memset(homes[0 .. pinned orelse 256], .gpu0);
            if (pinned != null) t.r.shuffle(expert_placement.Home, &homes);
            var slots: [256]u32 = undefined;
            expert_placement.slotsOf(&homes, &slots);
            const Pool = struct { first: u32, n: u32, m: [2][2]tp.Span };
            var list_of_pools: [2]Pool = undefined;
            var n_pool: usize = 0;
            var first: u32 = 0;
            for ([_]expert_placement.Home{ .gpu0, .host }, [_]tp.Gpu.Home{ .device, .host }) |which, home| {
                const held: u32 = @intCast(std.mem.countScalar(expert_placement.Home, &homes, which));
                if (held == 0) continue;
                const p = &list_of_pools[n_pool];
                n_pool += 1;
                p.* = .{ .first = first, .n = held, .m = undefined };
                first += held;
                for (&p.m, whole, per) |*to, from, sizes| for (to, from, sizes) |*s, bytes, size| {
                    s.* = try t.gpu.reserve(held * size, home);
                    var runs = expert_placement.Runs{ .homes = &homes, .home = which };
                    while (runs.next()) |r| try t.gpu.upload(s.sub(r.at * size, r.n * size), bytes[r.first * size ..][0 .. r.n * size]);
                };
            }
            const pools = list_of_pools[0..n_pool];
            const partial = n_pool == 2;
            const flags: []const []const u8 = if (pinned == null) (if (single) &.{} else &.{"LISTS"}) else if (single) &.{"PROFILE"} else &.{ "LISTS", "PROFILE" };
            const ptop = try t.pipe("topk", moe.topk, .{ .subgroup = sg }, flags);
            const oi = mm.Options{ .ty = types[0], .mode = .expert_in, .k = if (single) 1 else k, .rows_per_wg = 8, .group = if (single) .single else .lists, .partial = partial };
            const oo = mm.Options{ .ty = types[1], .mode = .expert_out, .cols = 256, .k = oi.k, .rows_per_wg = 16, .group = oi.group, .partial = partial };
            const pin = if (tiled) try t.tileProduct(.{ .ty = oi.ty, .mode = oi.mode, .group = .lists, .partial = partial }) else try t.matmul(oi);
            const pout = if (tiled) try t.tileProduct(.{ .ty = oo.ty, .mode = oo.mode, .cols = 256, .group = .lists, .partial = partial }) else try t.matmul(oo);
            const wt = try t.zeros(n * 8);
            const h = try t.zeros(n * 8 * 256);
            const o = try t.zeros(n * 8 * rows);
            const uses = try t.zeros(256);
            const bound = [_]tp.Span{ logits, list, wt, count, try t.put(u32, &slots), uses };
            try t.cmd.begin();
            try t.cmd.dispatch(&ptop, bound[0..if (pinned == null) 4 else 6], bytesOf(&moe.TopKPush{ .cap = cap }), .{ n, 1, 1 });
            t.cmd.sync();
            if (!single) {
                try t.cmd.dispatch(&pplan, &.{ count, grp }, bytesOf(&moe.PlanPush{ .in_groups = if (tiled) 1 else 2, .out_groups = if (tiled) 1 else 2 }), .{ 1, 1, 1 });
                t.cmd.barrier();
            }
            for (pools) |p| {
                const push = mm.Push{ .n_tok = n, .rows = hid, .y_stride = 256, .aux = cap, .row0 = if (partial) p.first else 0, .z_rows = if (partial) p.n else 0 };
                const b = [_]tp.Span{ p.m[0][0], p.m[0][1], x, h, grp, list };
                if (single) try t.cmd.dispatch(&pin, &b, bytesOf(&push), .{ 2, 8, 1 }) else try t.cmd.dispatchIndirect(&pin, &b, bytesOf(&push), grp);
            }
            t.cmd.sync();
            for (pools) |p| {
                const push = mm.Push{ .n_tok = n, .rows = rows, .x_stride = 256, .y_stride = rows, .aux = cap, .row0 = if (partial) p.first else 0, .z_rows = if (partial) p.n else 0 };
                const b = [_]tp.Span{ p.m[1][0], p.m[1][1], h, o, grp, list };
                if (single) try t.cmd.dispatch(&pout, &b, bytesOf(&push), .{ 2, 8, 1 }) else try t.cmd.dispatchIndirect(&pout, &b, bytesOf(&push), grp.sub(16, 16));
            }
            try t.cmd.finishAndRun();
            const got = [2][]const f32{ try t.get(o, n * 8 * rows), try t.get(wt, n * 8) };
            if (pinned == null) {
                for (got) |g| for (g) |v| if (v == 0) return error.BadTest;
                want = got;
                continue;
            }
            for (got, want) |g, w| if (!std.mem.eql(u32, @ptrCast(g), @ptrCast(w))) {
                std.debug.print("  {d} tokens, {d} experts on the device: results differ\n", .{ n, pinned.? });
                return error.Mismatch;
            };
            var picked: [256]u32 = @splat(0);
            for (0..n) |i| for (pick(raw[i * 260 ..][0..256]).id) |e| {
                picked[e] += 1;
            };
            if (!std.mem.eql(u32, &picked, @ptrCast(try t.get(uses, 256)))) return error.Mismatch;
            t.checks += 1;
        }
    }
    try t.done(if (tiled) "ranked_experts_tiled" else "ranked_experts");
}

fn mixing(t: *T) !void {
    const n = 3;
    const logits = try t.randn(n * 260);
    const wt = try t.randn(n * 8);
    const o = try t.randn(n * 8 * 2048);
    const sh = try t.randn(n * 2048);
    const y = try t.zeros(n * 2048);
    const p = try t.pipe("mix", moe.mix, .{ .subgroup = t.gpu.ctx.subgroup_size }, &.{});
    const y4 = try t.zeros(n * 2048);
    const p4 = try t.pipe("mix_parts", moe.mix, .{ .subgroup = t.gpu.ctx.subgroup_size, .parts = 4 }, &.{});
    // The shared expert uses the same product with one dense group.
    const k = 2;
    const oi = mm.Options{ .ty = .q8_0, .mode = .expert_in, .k = k, .rows_per_wg = 64, .group = .dense };
    const pin = try t.matmul(oi);
    const in = try t.matrix(.q8_0, 512, 2048);
    const x = try t.randn(n * 2048);
    const h = try t.zeros(n * 256);
    const nul = try t.zeros(4);
    try t.cmd.begin();
    const b = [_]tp.Span{ try t.put(f32, logits), try t.put(f32, wt), try t.put(f32, o), try t.put(f32, sh) };
    try t.cmd.dispatch(&p, &(b ++ .{y}), &.{}, .{ n, 1, 1 });
    try t.cmd.dispatch(&p4, &(b ++ .{y4}), &.{}, .{ n, 4, 1 });
    try t.cmd.dispatch(&pin, &.{ in.data, in.head, try t.put(f32, x), h, nul, nul }, bytesOf(&mm.Push{ .n_tok = n, .rows = 256, .y_stride = 256 }), mm.groups(oi, 256, n, 1));
    try t.cmd.finishAndRun();
    const want = try t.alloc(f32, n * 2048);
    const wh = try t.alloc(f32, n * 256);
    for (0..n) |i| {
        for (0..2048) |d| {
            var s = sigm(logits[i * 260 + 256]) * sh[i * 2048 + d];
            for (0..8) |r| s += wt[i * 8 + r] * o[(i * 8 + r) * 2048 + d];
            want[i * 2048 + d] = s;
        }
        for (0..256) |r| wh[i * 256 + r] = silu(in.dot(r, x[i * 2048 ..])) * in.dot(256 + r, x[i * 2048 ..]);
    }
    try t.check(y, want, 1e-5, 1e-5);
    try t.check(y4, want, 1e-5, 1e-5);
    try t.check(h, wh, 2e-4, 2e-4);
    try t.done("expert_mix");
}

fn recurrence(t: *T) !void {
    const hk = 8;
    const total = 9;
    const sg = t.gpu.ctx.subgroup_size;
    const shape = mm.Shape{ .subgroup = sg, .key_heads = hk };
    const pc = try t.pipe("conv", dn.conv, shape, &.{});
    const ps = try t.pipe("state", dn.state, shape, &.{});
    const pg = try t.pipe("gate", dn.gate, shape, &.{});
    const pct = try t.pipe("conv", dn.conv, shape, &.{"TRACK"});
    const pst = try t.pipe("state", dn.state, shape, &.{"TRACK"});
    const a = try t.randn(total * hk * 768);
    const w = try t.randn(hk * 512 * 4); // [channel][tap]
    const ba = try t.randn(total * hk * 4);
    ba[3] = 30; // softplus shortcut
    const ad = try t.randn(hk * 4);
    for (ad[0 .. hk * 2]) |*v| v.* = -@abs(v.*);
    const wn = try t.randn(128);
    // Reference over the whole sequence.
    const state = try t.alloc(f32, hk * 2 * 128 * 128);
    @memset(state, 0);
    const want = try t.alloc(f32, total * hk * 256);
    const chans = hk * 512;
    for (0..total) |i| {
        const c = try t.alloc(f32, chans);
        for (c, 0..) |*v, ch| {
            var s: f32 = 0;
            for (0..4) |tap| if (i + tap >= 3) {
                s += w[ch * 4 + tap] * a[(i + tap - 3) * hk * 768 + ch];
            };
            v.* = silu(s);
        }
        for (0..hk * 2) |h| {
            const q = c[(h % hk) * 128 ..][0..128];
            const k = c[hk * 128 + (h % hk) * 128 ..][0..128];
            const v = c[hk * 256 + h * 128 ..][0..128];
            const iq = 1 / @sqrt(dot(q, q) + eps);
            const ik = 1 / @sqrt(dot(k, k) + eps);
            const beta = sigm(ba[i * hk * 4 + h]);
            const decay = @exp(ad[h] * @log(1 + @exp(ba[i * hk * 4 + hk * 2 + h] + ad[hk * 2 + h])));
            var y: [128]f32 = undefined;
            for (0..128) |j| {
                const row = state[(h * 128 + j) * 128 ..][0..128];
                for (row) |*x| x.* *= decay;
                const delta = beta * (v[j] - dot(row, k) * ik);
                for (row, k) |*x, kv| x.* += delta * kv * ik;
                y[j] = dot(row, q) * iq / @sqrt(128.0);
            }
            const o = want[i * hk * 256 + h * 128 ..][0..128];
            rmsNorm(&y, wn, o);
            for (o, a[i * hk * 768 + hk * 512 + h * 128 ..][0..128]) |*x, z| x.* *= sigm(z);
        }
    }
    // Device weights are [channel/4][tap] vectors.
    const wt = try t.alloc(f32, w.len);
    for (0..chans) |ch| for (0..4) |tap| {
        wt[(ch / 4) * 16 + tap * 4 + ch % 4] = w[ch * 4 + tap];
    };
    const d_w = try t.put(f32, wt);
    const hist = try t.zeros(Follow.VERSIONS * 3 * chans);
    const st = try t.zeros(Follow.VERSIONS * state.len);
    const d_ad = try t.put(f32, ad);
    const d_wn = try t.put(f32, wn);
    var f = Follow{};
    for ([_][]const Run{
        &.{.{ .n = 4, .keep = 4 }},
        &.{.{ .n = 1, .keep = 1 }},
        &.{ .{ .n = 3, .keep = 2 }, .{ .of = 1, .n = 1, .keep = 1 } },
        &.{ .{ .of = 1, .n = 5, .keep = 3 }, .{ .n = 2, .keep = 1 } },
        &.{.{ .of = 1, .n = 4, .keep = 4 }},
        &.{ .{ .n = 1, .keep = 1 }, .{ .of = 1, .n = 1, .keep = 1 } },
    }) |runs| {
        const prm = try f.start(t, runs, 0, 0);
        const n = f.n;
        const track = f.track();
        const d_a = try t.slice(a, hk * 768, &f);
        const d_ba = try t.slice(ba, hk * 4, &f);
        const c = try t.zeros(n * chans);
        const o = try t.zeros(n * hk * 256);
        const y = try t.zeros(n * hk * 256);
        try t.cmd.begin();
        try t.cmd.dispatch(if (track) &pct else &pc, &.{ d_a, d_w, hist, c, prm }, bytesOf(&dn.ConvPush{ .n_tok = n, .stride = 3 * chans / 4 }), .{ chans / 4 / sg, 1, 1 });
        t.cmd.sync();
        try t.cmd.dispatch(if (track) &pst else &ps, &.{ st, c, c, d_ba, d_ad, o, prm }, bytesOf(&dn.StatePush{ .n_tok = n, .eps = eps, .stride = @intCast(state.len / 4) }), .{ hk * 512 / sg, 1, 1 });
        t.cmd.sync();
        try t.cmd.dispatch(&pg, &.{ o, d_wn, d_a, y }, bytesOf(&dn.GatePush{ .eps = eps }), .{ hk * 2, n, 1 });
        try t.cmd.finishAndRun();
        try t.checkRuns(y, want, hk * 256, &f, 1e-4, 1e-4);
        f.next();
    }
    if (f.at[0] != total or f.at[1] != total) return error.BadTest;
    for (f.live) |v| try t.check(st.sub(v * state.len * 4, state.len * 4), state, 1e-4, 1e-4);
    try t.done("deltanet_batch");
}

/// Edits of as many matrices as a model with 30 recurrent blocks has, in one of two versions of a state with gaps.
fn stateEdit(t: *T, io: std.Io) !void {
    const hk = 8;
    const layers = 60;
    const head = 128 * 128;
    const n = 2 * hk * head;
    const stride = n + 4096; // what lies between the matrices stays as it is
    const start = try t.randn(2 * layers * stride);
    const delta = try t.randn(layers * n);
    const gain = try t.randn(layers * 2 * hk * 128);
    const at = try t.alloc(u32, layers);
    for (at, 0..) |*x, i| x.* = @intCast(i * stride / 4);
    const d_at = try t.put(u32, at);
    const d_delta = try t.put(f32, delta);
    const d_gain = try t.put(f32, gain);
    const st = try t.gpu.alloc(start.len * 4);
    const size = layers * stride * 4;
    const got = try t.alloc(f32, start.len);
    for ([_]bool{ false, true }) |gains| {
        const p = try t.pipe("state_edit", se.source, .{ .subgroup = t.gpu.ctx.subgroup_size, .key_heads = hk }, if (gains) &.{"GAINS"} else &.{});
        const spans = [_]tp.Span{ st.sub(size, size), d_at, d_delta, d_gain };
        const push = se.Push{ .s = 0.07 * 0.3 };
        try t.gpu.upload(st, std.mem.sliceAsBytes(start));
        try t.cmd.begin();
        try t.cmd.dispatch(&p, spans[0..if (gains) 4 else 3], bytesOf(&push), .{ se.groups(hk), layers, 1 });
        try t.cmd.finishAndRun();
        try t.gpu.download(st, std.mem.sliceAsBytes(got));
        const want = try t.alloc(f32, start.len);
        @memcpy(want, start);
        for (0..layers) |i| for (0..2 * hk) |h| {
            const k = i * 2 * hk + h;
            state_adapter.reference(want[layers * stride + i * stride + h * head ..][0..head], delta[k * head ..][0..head], if (gains) gain[k * 128 ..][0..128] else null, push.s, 128);
        };
        for (got, want, start) |a, b, before| if (if (gains and b != before) @abs(a - b) > 1e-6 else @as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) {
            std.debug.print("state edit: got {d} want {d}\n", .{ a, b });
            return error.Mismatch;
        };
        var best: i96 = std.math.maxInt(i96);
        for (0..50) |_| {
            const t0 = std.Io.Timestamp.now(io, .awake);
            try t.cmd.run();
            best = @min(best, t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds);
        }
        try t.out.print("state edit of {d} MiB{s}: {d} us\n", .{ (layers * n * 4) >> 20, if (gains) " with gains" else ", exact", @divTrunc(best, 1000) });
        t.checks += got.len;
    }
    try t.done("state_edit");
}

fn ngram(t: *T) !void {
    const total = 13;
    const sg = t.gpu.ctx.subgroup_size;
    const pg = try t.pipe("ngram_gate", ng.gate, .{ .subgroup = sg }, &.{});
    const pc = try t.pipe("ngram_conv", ng.conv, .{ .subgroup = sg }, &.{});
    const pct = try t.pipe("ngram_conv", ng.conv, .{ .subgroup = sg }, &.{"TRACK"});
    const key = try t.randn(total * 8192);
    const val = try t.randn(total * 2048);
    const res = try t.randn(total * 8192);
    const nw = try t.randn(3 * 8192);
    const w = try t.randn(8192 * 4);
    const want = try t.alloc(f32, res.len);
    const pn = try t.alloc(f32, res.len);
    for (0..total) |i| for (0..4) |s| {
        const b = (i * 4 + s) * 2048;
        var kn: [2048]f32 = undefined;
        var qn: [2048]f32 = undefined;
        rmsNorm(key[b..][0..2048], nw[s * 2048 ..][0..2048], &kn);
        rmsNorm(res[b..][0..2048], nw[8192 + s * 2048 ..][0..2048], &qn);
        const m = dot(&kn, &qn) / @sqrt(2048.0);
        const g = sigm(std.math.sign(m) * @sqrt(@max(@abs(m), 1e-6)));
        var gated: [2048]f32 = undefined;
        for (&gated, val[i * 2048 ..][0..2048]) |*o, v| o.* = v * g;
        rmsNorm(&gated, nw[16384 + s * 2048 ..][0..2048], pn[b..][0..2048]);
        for (0..2048) |d| {
            var y: f32 = 0;
            for (0..4) |tap| if (i >= (3 - tap) * 3) {
                y += w[(s * 2048 + d) * 4 + tap] * pn[((i - (3 - tap) * 3) * 4 + s) * 2048 + d];
            };
            want[b + d] = res[b + d] + gated[d] + silu(y);
        }
    };
    const wt = try t.alloc(f32, w.len);
    for (0..8192) |ch| for (0..4) |tap| {
        wt[(ch / 4) * 16 + tap * 4 + ch % 4] = w[ch * 4 + tap];
    };
    const d_w = try t.put(f32, wt);
    const d_nw = try t.put(f32, nw);
    const hist = try t.zeros(Follow.VERSIONS * ng.HISTORY * 8192);
    var f = Follow{};
    for ([_][]const Run{
        &.{.{ .n = 2, .keep = 2 }},
        &.{ .{ .n = 6, .keep = 5 }, .{ .of = 1, .n = 2, .keep = 1 } },
        &.{.{ .n = 5, .keep = 5 }},
        &.{ .{ .of = 1, .n = 7, .keep = 6 }, .{ .n = 1, .keep = 1 } },
        &.{.{ .of = 1, .n = 6, .keep = 6 }},
    }) |runs| {
        const prm = try f.start(t, runs, 0, 0);
        const n = f.n;
        const track = f.track();
        const d_val = try t.slice(val, 2048, &f);
        const d_res = try t.slice(res, 8192, &f);
        const g = try t.zeros(n * 4);
        const p = try t.zeros(n * 8192);
        try t.cmd.begin();
        try t.cmd.dispatch(&pg, &.{ try t.slice(key, 8192, &f), d_val, d_res, d_nw, g, p }, bytesOf(&ng.GatePush{ .eps = eps }), .{ n, 1, 1 });
        t.cmd.sync();
        try t.cmd.dispatch(if (track) &pct else &pc, &.{ d_res, d_val, g, p, d_w, hist, prm }, bytesOf(&ng.ConvPush{ .n_tok = n, .stride = ng.HISTORY * 2048 }), .{ 32, 1, 1 });
        try t.cmd.finishAndRun();
        try t.checkRuns(d_res, want, 8192, &f, 1e-4, 1e-4);
        f.next();
    }
    if (f.at[0] != total or f.at[1] != total) return error.BadTest;
    try t.done("ngram_gate");
}

fn rotate(v: []f32, pos: usize) void {
    for (0..32) |i| {
        const th = @as(f64, @floatFromInt(pos)) * std.math.pow(f64, 1e7, -@as(f64, @floatFromInt(2 * i)) / 64.0);
        const c: f32 = @floatCast(@cos(th));
        const s: f32 = @floatCast(@sin(th));
        const a = v[i];
        const b = v[i + 32];
        v[i] = a * c - b * s;
        v[i + 32] = a * s + b * c;
    }
}

fn attention(t: *T) !void {
    const total = 47;
    const topk = 3;
    const sg = t.gpu.ctx.subgroup_size;
    const shape = mm.Shape{ .subgroup = sg, .topk = topk };
    const p_prep = try t.pipe("prep", sa.prep, shape, &.{});
    const p_iq = try t.pipe("index_query", sa.index_query, shape, &.{});
    const p_pool = try t.pipe("index_pool", sa.index_pool, shape, &.{});
    const p_tail = try t.pipe("index_tail", sa.index_tail, shape, &.{});
    const p_score = try t.pipe("score", sa.score, shape, &.{});
    const p_sel = try t.pipe("select", sa.select, shape, &.{});
    const p_att = try t.pipe("attend", sa.attend, shape, &.{});
    const p_batch = try t.pipe("attend_batch", sa.attend_batch, shape, &.{});
    const spread = mm.Shape{ .subgroup = sg, .topk = topk, .parts = 4 };
    const p_parts = try t.pipe("attend_parts", sa.attend, spread, &.{});
    const p_all = try t.pipe("attend_join", sa.attend_join, spread, &.{});
    const a = try t.randn(total * sa.PROJ);
    const r = try t.randn(total * sa.INDEX);
    const wn = try t.randn(512);
    const wi = try t.randn(256);
    const cs = try t.alloc(f32, total * 64);
    for (0..total) |p| for (0..32) |i| {
        const th = @as(f64, @floatFromInt(p)) * std.math.pow(f64, 1e7, -@as(f64, @floatFromInt(2 * i)) / 64.0);
        cs[p * 64 + i] = @floatCast(@cos(th));
        cs[p * 64 + 32 + i] = @floatCast(@sin(th));
    };
    // Reference from the whole sequence.
    const kk = try t.alloc(f32, total * 256);
    const pool = try t.alloc(f32, total / 4 * 128);
    for (0..total) |p| {
        rmsNorm(a[p * sa.PROJ + 4096 ..][0..256], wn[256..][0..256], kk[p * 256 ..][0..256]);
        rotate(kk[p * 256 ..][0..256], p);
    }
    for (0..total / 4) |b| {
        var m: [128]f32 = @splat(0);
        for (0..4) |i| for (&m, r[(b * 4 + i) * sa.INDEX + 512 ..][0..128]) |*x, y| {
            x.* += y / 4;
        };
        rmsNorm(&m, wi[128..][0..128], pool[b * 128 ..][0..128]);
        rotate(pool[b * 128 ..][0..128], b * 4);
    }
    const want = try t.alloc(f32, total * 2048);
    for (0..total) |p| {
        var iq: [4][128]f32 = undefined;
        for (&iq, 0..) |*q, h| {
            rmsNorm(r[p * sa.INDEX + h * 128 ..][0..128], wi[0..128], q);
            rotate(q, p);
        }
        const nb = (p + 1) / 4;
        var keep: [total]bool = @splat(false);
        for (nb * 4..p + 1) |i| keep[i] = true;
        var used: [total]bool = @splat(false);
        for (0..@min(nb, topk)) |_| {
            var best: ?usize = null;
            var bs: f32 = -1;
            for (0..nb) |b| if (!used[b]) {
                var s: f32 = 0;
                for (&iq) |*q| s += @max(0, dot(q, pool[b * 128 ..][0..128]));
                if (s > bs) {
                    bs = s;
                    best = b;
                }
            };
            used[best.?] = true;
            for (0..4) |i| keep[best.? * 4 + i] = true;
        }
        for (0..8) |h| {
            var q: [256]f32 = undefined;
            rmsNorm(a[p * sa.PROJ + h * 512 ..][0..256], wn[0..256], &q);
            rotate(&q, p);
            var acc: [256]f32 = @splat(0);
            var sum: f32 = 0;
            for (0..p + 1) |i| if (keep[i]) {
                const w = @exp(dot(&q, kk[i * 256 ..][0..256]) / 16);
                sum += w;
                for (&acc, a[i * sa.PROJ + 4352 ..][0..256]) |*x, v| x.* += w * v;
            };
            for (0..256) |d| want[p * 2048 + h * 256 + d] = acc[d] / sum * sigm(a[p * sa.PROJ + h * 512 + 256 + d]);
        }
    }
    const d_wn = try t.put(f32, wn);
    const d_wi = try t.put(f32, wi);
    const d_cs = try t.put(f32, cs);
    const second = total + 1; // first cache row of the second sequence
    const kc = try t.zeros(2 * second * 128);
    const vc = try t.zeros(2 * second * 128);
    const tail = try t.zeros(2 * sa.TAIL * 128);
    const pk = try t.zeros(2 * second / 4 * 128);
    var f = Follow{};
    for ([_][]const Run{
        &.{.{ .n = 1, .keep = 1 }},
        &.{.{ .n = 1, .keep = 1 }},
        &.{.{ .of = 1, .n = 18, .keep = 18 }},
        &.{.{ .n = 7, .keep = 7 }},
        // The widest batches of guesses, nearly all wrong.
        &.{.{ .n = 32, .keep = 1 }},
        &.{.{ .of = 1, .n = 26, .keep = 5 }},
        &.{ .{ .n = 3, .keep = 3 }, .{ .of = 1, .n = 5, .keep = 1 } },
        &.{.{ .n = 12, .keep = 11 }},
        &.{ .{ .of = 1, .n = 4, .keep = 2 }, .{ .n = 8, .keep = 1 } },
        &.{.{ .n = 8, .keep = 2 }},
        &.{ .{ .n = 8, .keep = 1 }, .{ .of = 1, .n = 8, .keep = 7 } },
        &.{ .{ .n = 1, .keep = 1 }, .{ .of = 1, .n = 1, .keep = 1 } },
        &.{.{ .n = 18, .keep = 18 }},
        &.{.{ .of = 1, .n = 13, .keep = 13 }},
    }) |runs| {
        const prm = try f.start(t, runs, second, sa.TAIL);
        const n = f.n;
        const d_a = try t.slice(a, sa.PROJ, &f);
        const d_r = try t.slice(r, sa.INDEX, &f);
        const q = try t.zeros(n * 2048);
        const iq = try t.zeros(n * 512);
        const sel = try t.zeros(n * topk);
        const sc = try t.zeros(n * total);
        const o = try t.zeros(n * 2048);
        const ob = try t.zeros(n * 2048);
        const oj = try t.zeros(n * 2048);
        const part = try t.zeros(n * 8 * spread.parts * 260);
        try t.cmd.begin();
        try t.cmd.dispatch(&p_prep, &.{ d_a, d_wn, d_cs, prm, q, kc, vc }, bytesOf(&sa.EpsPush{ .eps = eps }), .{ 9, n, 1 });
        try t.cmd.dispatch(&p_iq, &.{ d_r, d_wi, d_cs, prm, iq }, bytesOf(&sa.EpsPush{ .eps = eps }), .{ 4, n, 1 });
        try t.cmd.dispatch(&p_pool, &.{ d_r, d_wi, d_cs, prm, tail, pk }, bytesOf(&sa.EpsPush{ .eps = eps }), .{ n, 1, 1 });
        t.cmd.sync();
        try t.cmd.dispatch(&p_score, &.{ iq, pk, prm, sc }, bytesOf(&sa.SelectPush{ .cap = total }), .{ 2, n, 1 });
        t.cmd.barrier();
        try t.cmd.dispatch(&p_sel, &.{ prm, sc, sel }, bytesOf(&sa.SelectPush{ .cap = total }), .{ n, 1, 1 });
        try t.cmd.dispatch(&p_tail, &.{ d_r, prm, tail }, bytesOf(&sa.TokPush{ .n_tok = n }), .{ 1, 1, 1 });
        t.cmd.sync();
        try t.cmd.dispatch(&p_att, &.{ q, kc, vc, sel, prm, d_a, o }, &.{}, .{ 8, n, 1 });
        try t.cmd.dispatch(&p_batch, &.{ q, kc, vc, sel, prm, d_a, ob }, &.{}, .{ n, 1, 1 });
        try t.cmd.dispatch(&p_parts, &.{ q, kc, vc, sel, prm, part }, &.{}, .{ 8 * spread.parts, n, 1 });
        t.cmd.sync();
        try t.cmd.dispatch(&p_all, &.{ part, d_a, oj }, &.{}, .{ 8, n, 1 });
        try t.cmd.finishAndRun();
        for ([_]tp.Span{ o, ob, oj }) |x| try t.checkRuns(x, want, 2048, &f, 1e-3, 1e-3); // FP16 cache
        f.next();
    }
    if (f.at[0] != total or f.at[1] != total) return error.BadTest;
    try t.done("sparse_attn");
}

/// The best of many blocks, among scores that are far apart, close together or equal.
fn select(t: *T) !void {
    const n = 3;
    const cap = 4096;
    for ([_]u32{ 512, 7 }) |topk| {
        const p = try t.pipe("select", sa.select, .{ .subgroup = t.gpu.ctx.subgroup_size, .topk = topk }, &.{});
        for ([_]usize{ 4 * 512 + 9, 4 * cap - 5 }) |pos| for (0..4) |kind| {
            const scores = try t.alloc(f32, n * cap);
            for (scores) |*x| x.* = switch (kind) {
                0 => t.r.float(f32) * 100,
                1 => 1 + t.r.float(f32) * 1e-5,
                2 => @floatFromInt(t.r.uintLessThan(u32, 5)),
                else => 0,
            };
            const want = try t.alloc(f32, n * topk);
            for (0..n) |i| {
                const row = try t.alloc(f32, (pos + i + 1) / 4);
                @memcpy(row, scores[i * cap ..][0..row.len]);
                std.mem.sort(f32, row, {}, std.sort.desc(f32));
                @memcpy(want[i * topk ..][0..topk], row[0..topk]);
            }
            const sel = try t.zeros(n * topk);
            var rows: [n]br.Row = undefined;
            br.run(&rows, pos);
            try t.cmd.begin();
            try t.cmd.dispatch(&p, &.{ try t.put(br.Row, &rows), try t.put(f32, scores), sel }, bytesOf(&sa.SelectPush{ .cap = cap }), .{ n, 1, 1 });
            try t.cmd.finishAndRun();
            const got = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(try t.get(sel, n * topk)));
            const best = try t.alloc(f32, n * topk);
            for (0..n) |i| {
                const mine = got[i * topk ..][0..topk];
                std.mem.sort(u32, mine, {}, std.sort.asc(u32));
                for (mine, 0..) |b, j| {
                    if (b >= (pos + i + 1) / 4 or (j > 0 and mine[j - 1] == b)) return error.BadSelection;
                    best[i * topk + j] = scores[i * cap + b];
                }
                std.mem.sort(f32, best[i * topk ..][0..topk], {}, std.sort.desc(f32));
            }
            if (!std.mem.eql(f32, best, want)) return error.BadSelection;
            t.checks += 1;
        };
    }
    try t.done("select");
}

/// More positions than `attend_batch` takes at once, with scores that keep growing.
fn longAttention(t: *T) !void {
    const total = 1203;
    const n = 2;
    for ([_]u32{ 512, 150 }) |topk| {
        const shape = mm.Shape{ .subgroup = t.gpu.ctx.subgroup_size, .topk = topk };
        const p_att = try t.pipe("attend", sa.attend, shape, &.{});
        const p_batch = try t.pipe("attend_batch", sa.attend_batch, shape, &.{});
        const spread = mm.Shape{ .subgroup = t.gpu.ctx.subgroup_size, .topk = topk, .parts = 8 };
        const p_parts = try t.pipe("attend_parts", sa.attend, spread, &.{});
        const p_all = try t.pipe("attend_join", sa.attend_join, spread, &.{});
        const q = try t.randn(n * 2048);
        const a = try t.randn(n * sa.PROJ);
        const keys = try t.alloc(f16, total * 256);
        const values = try t.alloc(f16, total * 256);
        for (0..total) |p| for (0..256) |d| {
            keys[p * 256 + d] = @floatCast((t.r.float(f32) * 2 - 1) * (1 + 0.002 * @as(f32, @floatFromInt(p))));
            values[p * 256 + d] = @floatCast(t.r.float(f32) * 2 - 1);
        };
        const sel = try t.alloc(u32, n * topk);
        const stride = @max(1, total / 4 / topk);
        for (sel, 0..) |*b, i| b.* = @intCast(i % topk * stride);
        const want = try t.alloc(f32, n * 2048);
        for (0..n) |i| {
            const seen = total - n + 1 + i;
            const nb = seen / 4;
            for (0..8) |h| {
                var acc: [256]f64 = @splat(0);
                var top: f32 = -1e30;
                var sum: f64 = 0;
                for (0..2) |pass| for (0..seen) |p| {
                    const b = p / 4;
                    if (nb > topk and b < nb and (b % stride != 0 or b / stride >= topk)) continue;
                    var s: f32 = 0;
                    for (q[(i * 8 + h) * 256 ..][0..256], keys[p * 256 ..][0..256]) |x, y| s += x * y;
                    if (pass == 0) top = @max(top, s / 16) else {
                        const w = @exp(@as(f64, s / 16 - top));
                        sum += w;
                        for (&acc, values[p * 256 ..][0..256]) |*x, v| x.* += w * v;
                    }
                };
                for (0..256) |d| want[(i * 8 + h) * 256 + d] = @as(f32, @floatCast(acc[d] / sum)) * sigm(a[i * sa.PROJ + h * 512 + 256 + d]);
            }
        }
        const o = [3]tp.Span{ try t.zeros(n * 2048), try t.zeros(n * 2048), try t.zeros(n * 2048) };
        const part = try t.zeros(n * 8 * spread.parts * 260);
        var rows: [n]br.Row = undefined;
        br.run(&rows, total - n);
        const prm = try t.put(br.Row, &rows);
        const in = [_]tp.Span{ try t.put(f32, q), try t.put(f16, keys), try t.put(f16, values), try t.put(u32, sel), prm, try t.put(f32, a) };
        try t.cmd.begin();
        try t.cmd.dispatch(&p_att, &(in ++ .{o[0]}), &.{}, .{ 8, n, 1 });
        try t.cmd.dispatch(&p_batch, &(in ++ .{o[1]}), &.{}, .{ n, 1, 1 });
        try t.cmd.dispatch(&p_parts, &(in[0..5].* ++ .{part}), &.{}, .{ 8 * spread.parts, n, 1 });
        t.cmd.sync();
        try t.cmd.dispatch(&p_all, &.{ part, in[5], o[2] }, &.{}, .{ 8, n, 1 });
        try t.cmd.finishAndRun();
        for (o) |x| try t.check(x, want, 2e-5, 1e-4);
    }
    try t.done("sparse_attn_long");
}

fn draftEnds(t: *T) !void {
    const n = 4;
    const kept = 3;
    // Saved streams of the token before, at the start of each run.
    const before = [n]?u32{ 2, null, 0, null };
    const sg = t.gpu.ctx.subgroup_size;
    const p_in = try t.pipe("draft_input", dh.input, .{ .subgroup = sg }, &.{});
    const p_join = try t.pipe("draft_join", hyper.source, .{ .subgroup = sg }, &.{ "JOIN", "NORM" });
    const p_pick = try t.pipe("draft_pick", dh.pick, .{ .subgroup = sg }, &.{});
    const emb = try t.randn(n * 2048);
    const hid = try t.randn(kept * 8192);
    const res = try t.randn(n * 8192);
    const nw = try t.randn(2048 + 8192);
    const gamma = try t.randn(8192);
    const d_res = try t.put(f32, res);
    const en = try t.zeros(n * 2048);
    const hn = try t.zeros(n * 8192);
    var table: [n]br.Row = undefined;
    for (&table, before, 0..) |*x, b, i| x.* = .{ .pos = 0, .before = b orelse br.NONE, .store = @intCast((i * 3 + 1) % n) };
    const prm = try t.put(br.Row, &table);
    const xn = try t.zeros(n * 8192);
    const nul = try t.zeros(n * 2048);
    try t.cmd.begin();
    try t.cmd.dispatch(&p_in, &.{ try t.put(f32, emb), try t.put(f32, hid), d_res, try t.put(f32, nw), prm, en, hn }, bytesOf(&dh.InputPush{ .eps = eps }), .{ n, 1, 1 });
    t.cmd.sync();
    try t.cmd.dispatch(&p_join, &.{ d_res, en, nul, nul, xn, try t.put(f32, gamma) }, bytesOf(&hyper.Push{ .n_tok = n, .eps = eps }), .{ n, 1, 1 });
    try t.cmd.finishAndRun();
    const we = try t.alloc(f32, n * 2048);
    const wh = try t.alloc(f32, n * 8192);
    const wx = try t.alloc(f32, n * 8192);
    for (0..n) |i| {
        rmsNorm(emb[i * 2048 ..][0..2048], nw[0..2048], we[i * 2048 ..][0..2048]);
        rmsNorm(if (before[i]) |b| hid[b * 8192 ..][0..8192] else res[(i - 1) * 8192 ..][0..8192], nw[2048..], wh[i * 8192 ..][0..8192]);
        for (0..4) |s| {
            var sum: [2048]f32 = undefined;
            for (&sum, res[(i * 4 + s) * 2048 ..][0..2048], we[i * 2048 ..][0..2048]) |*o, a, b| o.* = a + b;
            rmsNorm(&sum, gamma[s * 2048 ..][0..2048], wx[(i * 4 + s) * 2048 ..][0..2048]);
        }
    }
    try t.check(en, we, 1e-5, 1e-5);
    try t.check(hn, wh, 1e-5, 1e-5);
    try t.check(xn, wx, 1e-4, 1e-4);

    const rows = 1024;
    const v = try t.randn(n * rows + 4);
    v[n * rows] = 9; // outside
    const o = try t.zeros(n * dh.PICK);
    try t.cmd.begin();
    try t.cmd.dispatch(&p_pick, &.{ try t.put(f32, v), o }, bytesOf(&dh.PickPush{ .rows = rows }), .{ n, 1, 1 });
    try t.cmd.finishAndRun();
    for (0..n) |i| {
        const got = (try t.get(o, n * dh.PICK))[i * dh.PICK ..][0..3];
        const mine = v[i * rows ..][0..rows];
        const best = std.mem.indexOfMax(f32, mine);
        var sum: f32 = 0;
        for (mine) |x| sum += @exp(x - mine[best]);
        if (got[0] != mine[best] or @as(u32, @bitCast(got[1])) != best or @abs(got[2] - sum) > 1e-4 * sum) return error.Mismatch;
    }

    // Results go to the rows that the table names, here for all tokens but the first.
    const p_keep = try t.pipe("keep", br.keep, .{ .subgroup = sg }, &.{});
    const p_emit = try t.pipe("emit", br.emit, .{ .subgroup = sg }, &.{});
    const half = 520;
    const lead = 256;
    const d_kept = try t.zeros(n * 8192);
    const d_logits = try t.zeros(n * 2 * half);
    const mine = [2][]f32{ try t.randn(n * half), try t.randn(n * half) };
    try t.cmd.begin();
    try t.cmd.dispatch(&p_keep, &.{ try t.put(f32, res), d_kept, prm }, bytesOf(&@as(u32, 1)), .{ br.KEEP_GROUPS, n - 1, 1 });
    for (mine, 0..) |x, g| try t.cmd.dispatch(&p_emit, &.{ try t.put(f32, x), d_logits, prm }, bytesOf(&br.EmitPush{ .t0 = 1, .half = half, .lead = lead, .me = @intCast(g) }), .{ half / 256 + 1, n - 1, 1 });
    try t.cmd.finishAndRun();
    const w_kept = try t.alloc(f32, n * 8192);
    const w_logits = try t.alloc(f32, n * 2 * half);
    @memset(w_kept, 0);
    @memset(w_logits, 0);
    for (1..n) |i| {
        const to = table[i].store;
        @memcpy(w_kept[to * 8192 ..][0..8192], res[i * 8192 ..][0..8192]);
        const line = w_logits[to * 2 * half ..][0 .. 2 * half];
        for (mine, 0..) |x, g| {
            const from = x[(i - 1) * half ..][0..half];
            @memcpy(line[g * lead ..][0..lead], from[0..lead]);
            @memcpy(line[2 * lead + g * (half - lead) ..][0 .. half - lead], from[lead..]);
        }
    }
    try t.check(d_kept, w_kept, 0, 0);
    try t.check(d_logits, w_logits, 0, 0);
    try t.done("draft_head");
}
