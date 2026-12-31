//! Live CUDA checks. Each PTX kernel runs on the device and is compared with a scalar CPU reference.
const std = @import("std");
const spindle = @import("spindle");
const rt = spindle.cuda.runtime;
const ptx = spindle.cuda.ptx;
const quant = spindle.format.quant;
const Allocator = std.mem.Allocator;
const Dims = rt.Dims;
const seed = 0x5eed_c0da;
const guard = 16;
const guard_value: f32 = -12345.5;

pub fn run(gpa: Allocator, out: *std.Io.Writer, index: ?usize) !void {
    var ctx = rt.Context.init(index) catch |err| {
        if (err == error.CudaUnavailable) try out.writeAll("CUDA unavailable: no NVIDIA driver library\n");
        return err;
    };
    defer ctx.deinit();
    const version = try ctx.driverVersion();
    try out.print("cuda-test [{d}] {s} sm_{d}{d}, {d} SMs, {d} MiB, driver CUDA {d}.{d}, seed=0x{x}\n", .{
        ctx.info.index,    ctx.deviceName(),   ctx.info.compute_major, ctx.info.compute_minor,
        ctx.info.sm_count, ctx.info.vramMib(), version / 1000,         version % 1000 / 10,
        @as(u32, seed),
    });
    try out.flush();
    if (!ctx.info.supported()) return error.UnsupportedDevice;

    for (0..3) |_| {
        var other = try rt.Context.init(index);
        defer other.deinit();
        var b = try other.createBuffer(4);
        defer b.deinit(&other);
        try b.upload(&other, 0, "spin");
        // The first context has to stay usable next to another one.
        try ctx.synchronize();
    }
    try rejections(gpa, &ctx);
    try out.writeAll("PASS 3 nested contexts, rejected PTX with JIT log, wrong block size and wrong arguments\n");
    try streaming(&ctx, out);

    const text = try ptx.emit(gpa, &ptx.all);
    defer gpa.free(text);
    var module = ctx.createModule(text) catch |err| {
        try out.print("PTX rejected: {s}\n{s}\n", .{ @errorName(err), ctx.jitLog() });
        return err;
    };
    defer module.deinit(&ctx);
    var stream = try ctx.createStream();
    defer stream.deinit(&ctx);

    var prng = std.Random.DefaultPrng.init(seed);
    inline for (ptx.all) |kernel| {
        const function = try module.function(&ctx, kernel);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var c = Case{ .arena = arena.allocator(), .ctx = &ctx, .stream = &stream, .function = &function, .random = prng.random() };
        defer c.release();
        @field(Tests, kernel.name)(&c) catch |err| {
            try out.print("{s} FAIL after {d} checks: {s}\n", .{ kernel.name, c.checks, @errorName(err) });
            return err;
        };
        if (c.checks == 0) return error.NoComparison;
        try out.print("{s} PASS (checks={d}, values={d}, max_abs={d:.8})\n", .{ kernel.name, c.checks, c.values, c.largest });
        try out.flush();
    }
    try out.print("PASS {d} CUDA kernels\n", .{ptx.all.len});
}

fn rejections(gpa: Allocator, ctx: *rt.Context) !void {
    const bad = ".version 6.4\n.target sm_75\n.address_size 64\n.visible .entry bad() { no_such_instruction; }\n";
    if (ctx.createModule(bad)) |module| {
        var m = module;
        m.deinit(ctx);
        return error.InvalidPtxAccepted;
    } else |err| if (err != error.InvalidPtx) return err;
    if (ctx.jitLog().len == 0) return error.NoJitLog;

    const text = try ptx.emit(gpa, &.{&ptx.copy_f32});
    defer gpa.free(text);
    var module = try ctx.createModule(text);
    defer module.deinit(ctx);
    try expectError(error.SymbolNotFound, module.function(ctx, &ptx.softmax_f32));
    const function = try module.function(ctx, &ptx.copy_f32);
    const one = @as(u32, 1);
    // n = 0 keeps the kernel from touching memory if the driver accepts the launch.
    const args = .{ rt.Buffer{}, rt.Buffer{}, @as(u32, 0), one, one };
    try expectError(error.InvalidValue, ctx.launch(&.{}, &function, .{ .grid = .{ 1, 1, 1 }, .block = .{ 64, 1, 1 } }, args));
    try expectError(error.InvalidArguments, ctx.launch(&.{}, &function, Dims.threads(1), .{ one, one }));
    try ctx.launch(&.{}, &function, Dims.threads(1), args);
    try ctx.synchronize();
}

fn expectError(expected: anyerror, result: anytype) !void {
    if (result) |_| return error.ExpectedFailure else |err| if (err != expected) return err;
}

/// Pinned memory goes to the device and back in one stream, without the CPU.
fn streaming(ctx: *rt.Context, out: *std.Io.Writer) !void {
    const n = 64 * 1024 * 1024;
    const mb = @as(f32, n) / 1e6;
    var src = try ctx.createHostBuffer(n, .{ .write_combined = true });
    defer src.deinit(ctx);
    var dst = try ctx.createHostBuffer(n, .{});
    defer dst.deinit(ctx);
    var buf = try ctx.createBuffer(n);
    defer buf.deinit(ctx);
    var stream = try ctx.createStream();
    defer stream.deinit(ctx);
    var events: [3]rt.Event = @splat(.{});
    defer for (&events) |*e| e.deinit(ctx);
    for (&events) |*e| e.* = try ctx.createEvent();

    const words = std.mem.bytesAsSlice(u32, src.bytes);
    for (words, 0..) |*w, i| w.* = pattern(i);
    @memset(dst.bytes, 0);
    try events[0].record(ctx, &stream);
    try stream.upload(ctx, &buf, 0, &src, 0, n);
    try events[1].record(ctx, &stream);
    // Swapped halves show that both offsets are used.
    try stream.download(ctx, &dst, n / 2, &buf, 0, n / 2);
    try stream.download(ctx, &dst, 0, &buf, n / 2, n / 2);
    try events[2].record(ctx, &stream);
    try events[2].synchronize(ctx);
    const total = n / 4;
    for (std.mem.bytesAsSlice(u32, dst.bytes), 0..) |w, i| {
        if (w != pattern((i + total / 2) % total)) return error.Mismatch;
    }
    const up = try events[1].millisecondsSince(ctx, &events[0]);
    const down = try events[2].millisecondsSince(ctx, &events[1]);
    try out.print("PASS 64 MiB pinned round trip in a stream: up {d:.1} GB/s, down {d:.1} GB/s\n", .{ mb / up, mb / down });
    try out.flush();
}

fn pattern(i: usize) u32 {
    return @as(u32, @truncate(i)) *% 0x9e3779b9 +% seed;
}

const Case = struct {
    arena: Allocator,
    ctx: *rt.Context,
    stream: *const rt.Stream,
    function: *const rt.Function,
    random: std.Random,
    buffers: std.ArrayList(rt.Buffer) = .empty,
    checks: usize = 0,
    values: usize = 0,
    largest: f32 = 0,

    fn release(c: *Case) void {
        for (c.buffers.items) |*b| b.deinit(c.ctx);
    }

    fn alloc(c: *Case, n: usize) ![]f32 {
        return c.arena.alloc(f32, n);
    }

    fn uniform(c: *Case, n: usize, scale: f32) ![]f32 {
        const v = try c.alloc(n);
        for (v) |*x| x.* = (c.random.float(f32) * 2 - 1) * scale;
        return v;
    }

    fn input(c: *Case, bytes: []const u8) !rt.Buffer {
        try c.buffers.ensureUnusedCapacity(c.arena, 1);
        const b = try c.ctx.createBuffer(bytes.len);
        c.buffers.appendAssumeCapacity(b);
        try c.buffers.items[c.buffers.items.len - 1].upload(c.ctx, 0, bytes);
        return b;
    }

    fn floats(c: *Case, v: []const f32) !rt.Buffer {
        return c.input(std.mem.sliceAsBytes(v));
    }

    /// Room for `n` results, followed by values that the kernel must leave alone.
    fn output(c: *Case, n: usize) !rt.Buffer {
        const v = try c.alloc(n + guard);
        @memset(v, guard_value);
        return c.floats(v);
    }

    fn launch(c: *Case, dims: Dims, args: anytype) !void {
        try c.ctx.launch(c.stream, c.function, dims, args);
        try c.stream.synchronize(c.ctx);
    }

    fn check(c: *Case, buf: rt.Buffer, expected: []const f32, atol: f32, rtol: f32) !void {
        const got = try c.alloc(@intCast(buf.size / 4));
        try buf.download(c.ctx, 0, std.mem.sliceAsBytes(got));
        for (got[expected.len..]) |x| if (x != guard_value) return error.GuardOverwritten;
        c.largest = @max(c.largest, try spindle.compare(got[0..expected.len], expected, atol, rtol));
        c.checks += 1;
        c.values += expected.len;
    }
};

/// Row lengths around the block size of 256 threads, and shapes `{ rows, d }`.
const lengths = [_]u32{ 1, 255, 256, 257, 4096, 100_003 };
const shapes = [_][2]u32{ .{ 1, 1 }, .{ 3, 7 }, .{ 2, 256 }, .{ 5, 257 }, .{ 17, 4096 }, .{ 1, 100_003 } };

const Tests = struct {
    fn copy_f32(c: *Case) !void {
        for (lengths) |n| {
            for ([_][2]u32{ .{ 1, 1 }, .{ 1, 3 }, .{ 2, 1 } }) |stride| {
                const src = try c.uniform(n * stride[1], 100);
                const expected = try c.alloc(n * stride[0]);
                @memset(expected, guard_value);
                for (0..n) |i| expected[i * stride[0]] = src[i * stride[1]];
                const dst = try c.output(expected.len);
                try c.launch(Dims.threads(n), .{ dst, try c.floats(src), n, stride[0], stride[1] });
                try c.check(dst, expected, 0, 0);
            }
        }
    }

    fn rmsnorm_f32(c: *Case) !void {
        const eps: f32 = 1e-5;
        for (shapes) |s| {
            const rows, const d = s;
            const x = try c.uniform(rows * d, 4);
            const w = try c.uniform(d, 2);
            const expected = try c.alloc(x.len);
            for (0..rows) |r| {
                const row = x[r * d ..][0..d];
                var sum: f64 = 0;
                for (row) |v| sum += @as(f64, v) * v;
                const inv = 1 / @sqrt(sum / @as(f64, @floatFromInt(d)) + eps);
                for (row, w, expected[r * d ..][0..d]) |v, g, *e| e.* = @floatCast(v * inv * g);
            }
            const y = try c.output(x.len);
            const xb = try c.floats(x);
            const wb = try c.floats(w);
            try c.launch(Dims.rows(rows), .{ y, xb, wb, rows, d, eps });
            try c.check(y, expected, 0, 2e-6);
            // In place. The input has no guard, so check only the result.
            try c.launch(Dims.rows(rows), .{ xb, xb, wb, rows, d, eps });
            try c.check(xb, expected, 0, 2e-6);
        }
        // A zero row divides by sqrt(eps), not by zero.
        const zero = try c.alloc(300);
        @memset(zero, 0);
        const y = try c.output(300);
        const zb = try c.floats(zero);
        try c.launch(Dims.rows(1), .{ y, zb, zb, @as(u32, 1), @as(u32, 300), eps });
        try c.check(y, zero, 0, 0);
    }

    fn silu_mul_f32(c: *Case) !void {
        for (lengths) |n| {
            const gate = try c.uniform(n, 20);
            // Both tails: exp overflows on one side and vanishes on the other.
            const tails = [_]f32{ 0, -0.0, -80, 80, -150, 150, -1000, 1000 };
            if (n > tails.len) @memcpy(gate[0..tails.len], &tails);
            const up = try c.uniform(n, 3);
            const expected = try c.alloc(n);
            for (expected, gate, up) |*e, g, u| {
                e.* = @floatCast(@as(f64, g) / (1 + @exp(-@as(f64, g))) * u);
            }
            const y = try c.output(n);
            try c.launch(Dims.threads(n), .{ y, try c.floats(gate), try c.floats(up), n });
            try c.check(y, expected, 1e-30, 2e-6);
        }
    }

    fn softmax_f32(c: *Case) !void {
        for (shapes) |s| {
            const rows, const d = s;
            // Nearly even rows, where every element adds to the sum, a wide range, and masked next to very large logits.
            for ([_]f32{ 1, 30, 10 }, 0..) |scale, case| {
                const x = try c.uniform(rows * d, scale);
                if (case == 2 and d > 4) for (0..rows) |r| {
                    x[r * d + 1] = -std.math.inf(f32);
                    x[r * d + 3] += 1000;
                    x[r * d + d - 1] = x[r * d + 3] - 0.5;
                };
                const expected = try c.alloc(x.len);
                for (0..rows) |r| {
                    const row = x[r * d ..][0..d];
                    var sum: f64 = 0;
                    const top: f64 = std.mem.max(f32, row);
                    for (row) |v| sum += @exp(v - top);
                    for (row, expected[r * d ..][0..d]) |v, *e| e.* = @floatCast(@exp(v - top) / sum);
                }
                const y = try c.output(x.len);
                const xb = try c.floats(x);
                try c.launch(Dims.rows(rows), .{ y, xb, rows, d });
                try c.check(y, expected, 1e-30, 4e-6);
                try c.launch(Dims.rows(rows), .{ xb, xb, rows, d });
                try c.check(xb, expected, 1e-30, 4e-6);
            }
        }
        // A NaN anywhere in the row must not be hidden by the maximum.
        const x = try c.uniform(600, 1);
        x[299] = std.math.nan(f32);
        const y = try c.output(600);
        try c.launch(Dims.rows(2), .{ y, try c.floats(x), @as(u32, 2), @as(u32, 300) });
        const got = try c.alloc(600);
        try y.download(c.ctx, 0, std.mem.sliceAsBytes(got));
        for (got[0..300]) |v| if (!std.math.isNan(v)) return error.HiddenNan;
        for (got[300..]) |v| if (!std.math.isFinite(v)) return error.NonFinite;
    }

    fn rope_f32(c: *Case) !void {
        const n_head = 3;
        // The last shape leaves elements behind the rotated part of each head.
        for ([_][2]u32{ .{ 2, 1 }, .{ 64, 32 }, .{ 1024, 512 }, .{ 96, 16 } }) |s| {
            const head_dim, const half = s;
            const inv_freq = try c.alloc(half);
            for (inv_freq, 0..) |*f, i| {
                f.* = @floatCast(std.math.pow(f64, 10000, -@as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(half))));
            }
            const table = try c.floats(inv_freq);
            for ([_]u32{ 0, 1, 4097, 1_000_003 }) |pos| {
                const x = try c.uniform(n_head * head_dim + guard, 2);
                @memset(x[x.len - guard ..], guard_value);
                const expected = try c.arena.dupe(f32, x[0 .. x.len - guard]);
                for (0..n_head) |h| for (inv_freq, 0..) |f, i| {
                    const angle = @as(f64, f) * @as(f64, @floatFromInt(pos));
                    const a = h * head_dim + i;
                    const b = a + half;
                    expected[a] = @floatCast(x[a] * @cos(angle) - x[b] * @sin(angle));
                    expected[b] = @floatCast(x[a] * @sin(angle) + x[b] * @cos(angle));
                };
                const buf = try c.floats(x);
                try c.launch(Dims.rope(half, n_head), .{ buf, table, @as(u32, n_head), head_dim, half, pos });
                try c.check(buf, expected, 3e-6, 0);
            }
        }
    }

    fn q8_0_matvec(c: *Case) !void {
        try matvec(c, quant.Q8_0Block, .q8_0, &.{ 32, 96, 256, 288, 4096 });
    }

    fn q4_k_matvec(c: *Case) !void {
        try matvec(c, quant.Q4_KBlock, .q4_k, &.{ 256, 512, 4096 });
    }

    fn q3_k_matvec(c: *Case) !void {
        try matvec(c, quant.Q3_KBlock, .q3_k, &.{ 256, 512, 4096 });
    }

    fn q2_k_matvec(c: *Case) !void {
        try matvec(c, quant.Q2_KBlock, .q2_k, &.{ 256, 512, 4096 });
    }

    /// Random blocks against `quant.dequantRow`.
    fn matvec(c: *Case, comptime Block: type, comptime ty: spindle.format.gguf.GgmlType, widths: []const u32) !void {
        const block_len = if (Block == quant.Q8_0Block) 32 else 256;
        const n = 37;
        for (widths) |k| {
            const w = try c.arena.alloc(Block, n * k / block_len);
            c.random.bytes(std.mem.sliceAsBytes(w));
            for (w) |*b| {
                b.d = @floatCast(0.001 + 0.01 * c.random.float(f32));
                if (@hasField(Block, "dmin")) b.dmin = @floatCast(0.02 * c.random.float(f32) - 0.01);
            }
            const dense = try c.alloc(n * k);
            try quant.dequantRow(ty, std.mem.sliceAsBytes(w), dense);
            const wb = try c.input(std.mem.sliceAsBytes(w));
            // Unit vectors show each weight alone, so that a wrong bit position cannot cancel out.
            const x = try c.alloc(k);
            const expected = try c.alloc(n);
            const units = if (k <= 288) k else 0;
            for (0..units + 1) |unit| {
                if (unit < units) {
                    @memset(x, 0);
                    x[unit] = 1;
                } else for (x) |*v| {
                    v.* = c.random.float(f32) * 2 - 1;
                }
                var magnitude: f64 = 0;
                for (expected, 0..) |*e, r| {
                    var sum: f64 = 0;
                    var size: f64 = 0;
                    for (dense[r * k ..][0..k], x) |a, b| {
                        sum += @as(f64, a) * b;
                        size += @abs(@as(f64, a) * b);
                    }
                    e.* = @floatCast(sum);
                    magnitude = @max(magnitude, size);
                }
                const y = try c.output(n);
                try c.launch(Dims.rows(n), .{ y, wb, try c.floats(x), @as(u32, n), k });
                // Rounding grows with the sum of the magnitudes, not with the result.
                try c.check(y, expected, @floatCast(magnitude * 5e-7), 0);
            }
        }
    }
};
