//! Pure-Zig 128-bin log-Mel spectrogram extractor.
//!
//! Audio preprocessing for the encoder
//!  - 16 kHz mono PCM padded to 30 s, longer input rejected (480,000 samples)
//!  - `N_FFT = 400`, `HOP = 160`, reflect-padded by `N_FFT / 2 = 200` on each side → 3,000 frames
//!  - Periodic Hann window: `0.5 * (1 - cos(2*pi*i / N_FFT))`
//!  - Power spectrum (`201` bins) × model's exact `[n_mel, 201]` filterbank
//!  - `log10(max(val, 1e-10))`, clamp to `max_val - 8.0`, scale `(val + 4.0) / 4.0`
//!  - Output layout: `[n_mel, 3000]` row-major `f32` (matches `encoder.conv1`).
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const N_BINS: usize = N_FFT / 2 + 1; // 201
pub const HOP: usize = 160;
pub const CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE; // 480,000
pub const N_FRAMES: usize = 3000;

/// Precomputed Hann window and real DFT cos/sin tables reused across calls.
pub const Plan = struct {
    hann: [N_FFT]f32,
    cos_tab: []f32,
    sin_tab: []f32,

    pub fn init(gpa: Allocator) !Plan {
        var hann: [N_FFT]f32 = undefined;
        for (0..N_FFT) |i| {
            const angle = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(N_FFT));
            hann[i] = @floatCast(0.5 * (1.0 - @cos(angle)));
        }
        const cos_tab = try gpa.alloc(f32, N_BINS * N_FFT);
        errdefer gpa.free(cos_tab);
        const sin_tab = try gpa.alloc(f32, N_BINS * N_FFT);
        errdefer gpa.free(sin_tab);
        for (0..N_BINS) |k| {
            for (0..N_FFT) |n| {
                const angle = -2.0 * std.math.pi * @as(f64, @floatFromInt(k * n)) / @as(f64, @floatFromInt(N_FFT));
                cos_tab[k * N_FFT + n] = @floatCast(@cos(angle));
                sin_tab[k * N_FFT + n] = @floatCast(@sin(angle));
            }
        }
        return .{ .hann = hann, .cos_tab = cos_tab, .sin_tab = sin_tab };
    }

    pub fn deinit(self: *Plan, gpa: Allocator) void {
        gpa.free(self.cos_tab);
        gpa.free(self.sin_tab);
        self.* = undefined;
    }
};

/// Computes `[n_mel, N_FRAMES]` row-major log-Mel spectrogram.
pub fn compute(gpa: Allocator, pcm: []const f32, mel_filters: []const f32, n_mel: usize) ![]f32 {
    var plan = try Plan.init(gpa);
    defer plan.deinit(gpa);
    return computeWithPlan(gpa, &plan, pcm, mel_filters, n_mel);
}

/// Computes `[n_mel, N_FRAMES]` row-major log-Mel spectrogram using a precomputed `Plan`.
pub fn computeWithPlan(gpa: Allocator, plan: *const Plan, pcm: []const f32, mel_filters: []const f32, n_mel: usize) ![]f32 {
    if (pcm.len > CHUNK_SAMPLES) return error.AudioTooLong;
    if (n_mel == 0 or mel_filters.len % N_BINS != 0 or mel_filters.len / N_BINS != n_mel) return error.InvalidFilters;
    const out = try gpa.alloc(f32, n_mel * N_FRAMES);
    errdefer gpa.free(out);
    @memset(out, 0);

    const hann = &plan.hann;
    const cos_tab = plan.cos_tab;
    const sin_tab = plan.sin_tab;

    // Only compute active frames (+ small margin); silent padded tail stays at floor.
    const active_samples = pcm.len;
    const pad = N_FFT / 2;
    var win_buf: [N_FFT]f32 = undefined;
    var power: [N_BINS]f32 = undefined;

    var max_log: f32 = -1.0e20;
    const active_frames = @min(N_FRAMES, (active_samples + HOP - 1) / HOP + 2);

    for (0..N_FRAMES) |t| {
        if (t >= active_frames) {
            for (0..n_mel) |m| out[m * N_FRAMES + t] = -10.0;
            continue;
        }
        // Gather reflect-padded windowed frame.
        const base: isize = @as(isize, @intCast(t * HOP)) - @as(isize, @intCast(pad));
        for (0..N_FFT) |i| {
            var idx = base + @as(isize, @intCast(i));
            if (idx < 0) idx = -idx;
            const s: f32 = if (idx < @as(isize, @intCast(active_samples))) pcm[@intCast(idx)] else 0.0;
            win_buf[i] = s * hann[i];
        }

        // Exact 400-point real DFT power spectrum (`re^2 + im^2`).
        for (0..N_BINS) |k| {
            const row = k * N_FFT;
            var re: f32 = 0;
            var im: f32 = 0;
            var n: usize = 0;
            while (n + 4 <= N_FFT) : (n += 4) {
                const x: @Vector(4, f32) = win_buf[n..][0..4].*;
                const c: @Vector(4, f32) = cos_tab[row + n ..][0..4].*;
                const s: @Vector(4, f32) = sin_tab[row + n ..][0..4].*;
                re += @reduce(.Add, x * c);
                im += @reduce(.Add, x * s);
            }
            power[k] = re * re + im * im;
        }

        // Mel filterbank projection + log10 floor.
        for (0..n_mel) |m| {
            const frow = m * N_BINS;
            var acc: f32 = 0;
            for (0..N_BINS) |k| acc += mel_filters[frow + k] * power[k];
            const lg = @log10(@max(acc, 1.0e-10));
            out[m * N_FRAMES + t] = lg;
            if (lg > max_log) max_log = lg;
        }
    }

    // Clamp to max - 8.0 and scale (x + 4.0) / 4.0.
    const floor = max_log - 8.0;
    for (out) |*v| {
        const c = @max(v.*, floor);
        v.* = (c + 4.0) / 4.0;
    }
    return out;
}

test "mel spectrogram produces finite normalized [n_mel, 3000] output" {
    const gpa = std.testing.allocator;
    const n_mel: usize = 8;
    const filters = try gpa.alloc(f32, n_mel * N_BINS);
    defer gpa.free(filters);
    @memset(filters, 0.01);
    var pcm: [1600]f32 = undefined;
    for (&pcm, 0..) |*s, i| s.* = 0.2 * @sin(@as(f32, @floatFromInt(i)) * 0.2);

    const mel = try compute(gpa, &pcm, filters, n_mel);
    defer gpa.free(mel);
    try std.testing.expectEqual(n_mel * N_FRAMES, mel.len);
    for (mel) |v| try std.testing.expect(std.math.isFinite(v));
}

test "silence, 1 kHz sine and centered impulse have finite expected spectra" {
    const t = std.testing;
    var filters: [2 * N_BINS]f32 = @splat(0);
    filters[25] = 1;
    filters[N_BINS + 100] = 1;
    var pcm: [800]f32 = @splat(0);
    const silence = try compute(t.allocator, &pcm, &filters, 2);
    defer t.allocator.free(silence);
    for (silence) |v| try t.expectEqual(@as(f32, -1.5), v);
    pcm[320] = 1;
    const pulse = try compute(t.allocator, &pcm, &filters, 2);
    defer t.allocator.free(pulse);
    try t.expectApproxEqAbs(@as(f32, 1), pulse[2], 1e-5);
    try t.expectApproxEqAbs(pulse[2], pulse[N_FRAMES + 2], 1e-5);
    for (&pcm, 0..) |*x, i| x.* = @sin(2 * std.math.pi * @as(f32, @floatFromInt(i)) / 16);
    const tone = try compute(t.allocator, &pcm, &filters, 2);
    defer t.allocator.free(tone);
    try t.expect(tone[2] > tone[N_FRAMES + 2] + 1);
    for (pulse, tone) |x, y| try t.expect(std.math.isFinite(x) and std.math.isFinite(y));
}

test "audio beyond one 30 second window must be segmented explicitly" {
    const pcm = try std.testing.allocator.alloc(f32, CHUNK_SAMPLES + 1);
    defer std.testing.allocator.free(pcm);
    try std.testing.expectError(error.AudioTooLong, compute(std.testing.allocator, pcm, &.{}, 1));
    try std.testing.expectError(error.InvalidFilters, compute(std.testing.allocator, &.{}, &.{}, 1));
}
