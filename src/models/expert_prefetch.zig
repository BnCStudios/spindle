//! CPU-only MoE expert-prefetch forecaster (`0` VRAM) inspired by `xxq` (MIT).
//!
//! Predicts upcoming routed MoE experts using either:
//!   - Default: a fast online Markov / co-occurrence transition table (`O(top_k)` per token update
//!     via primary-expert tracking) with decaying `u16` counters to adapt to bursty regime shifts.
//!   - Optional: compact external learned weights (linear or 2-layer ReLU MLP) loaded from a
//!     CRC-verified binary format (`SPXP`).
//!
//! Predicted cold experts are pushed into a bounded, allocation-free-on-hot-path ring queue
//! (`PrefetchQueue`) with O(1) deduplication. Includes a cache simulator integrating directly
//! with `expert_placement.Layer` to measure hit-rate lift over static pinning and reactive LRU.
const std = @import("std");
const expert_placement = @import("expert_placement.zig");

const Allocator = std.mem.Allocator;

/// Guaranteed zero device-memory overhead for the CPU forecaster.
pub const VRAM_BYTES: usize = 0;

pub const WEIGHTS_MAGIC = [4]u8{ 'S', 'P', 'X', 'P' };
pub const WEIGHTS_VERSION: u32 = 1;
pub const WEIGHTS_HEADER_BYTES: usize = 32;

pub const Candidate = struct {
    expert: u16,
    score: u32,
};

pub const PrefetchRequest = struct {
    layer: u16,
    expert: u16,
    priority: u16,
    token_step: u32,
};

pub const PushResult = enum {
    enqueued,
    deduped,
    dropped,
};

pub const QueueStats = struct {
    enqueued: u64 = 0,
    deduped: u64 = 0,
    dropped: u64 = 0,
    dequeued: u64 = 0,
};

/// Bounded ring queue for asynchronous MoE expert prefetch requests with O(1) deduplication.
/// Zero heap allocations occur after `init`.
pub const PrefetchQueue = struct {
    buf: []PrefetchRequest,
    in_queue: []u8,
    num_layers: u16,
    num_experts: u16,
    head: usize = 0,
    tail: usize = 0,
    count: usize = 0,
    stats: QueueStats = .{},

    pub fn init(allocator: Allocator, capacity: usize, num_layers: u16, num_experts: u16) !PrefetchQueue {
        if (capacity == 0) return error.InvalidCapacity;
        if (num_layers == 0 or num_experts == 0) return error.InvalidShape;
        const flag_count = try std.math.mul(usize, num_layers, num_experts);
        const buf = try allocator.alloc(PrefetchRequest, capacity);
        errdefer allocator.free(buf);
        const in_queue = try allocator.alloc(u8, flag_count);
        @memset(in_queue, 0);
        return .{
            .buf = buf,
            .in_queue = in_queue,
            .num_layers = num_layers,
            .num_experts = num_experts,
        };
    }

    pub fn deinit(self: *PrefetchQueue, allocator: Allocator) void {
        allocator.free(self.buf);
        allocator.free(self.in_queue);
        self.* = undefined;
    }

    pub fn clear(self: *PrefetchQueue) void {
        self.head = 0;
        self.tail = 0;
        self.count = 0;
        @memset(self.in_queue, 0);
    }

    pub fn len(self: *const PrefetchQueue) usize {
        return self.count;
    }

    pub fn isFull(self: *const PrefetchQueue) bool {
        return self.count == self.buf.len;
    }

    pub fn push(self: *PrefetchQueue, req: PrefetchRequest) PushResult {
        if (req.layer >= self.num_layers or req.expert >= self.num_experts) {
            self.stats.dropped += 1;
            return .dropped;
        }
        const idx = @as(usize, req.layer) * self.num_experts + req.expert;
        if (self.in_queue[idx] != 0) {
            self.stats.deduped += 1;
            return .deduped;
        }
        if (self.count == self.buf.len) {
            self.stats.dropped += 1;
            return .dropped;
        }
        self.buf[self.tail] = req;
        self.tail = (self.tail + 1) % self.buf.len;
        self.count += 1;
        self.in_queue[idx] = 1;
        self.stats.enqueued += 1;
        return .enqueued;
    }

    pub fn pop(self: *PrefetchQueue) ?PrefetchRequest {
        if (self.count == 0) return null;
        const req = self.buf[self.head];
        self.head = (self.head + 1) % self.buf.len;
        self.count -= 1;
        const idx = @as(usize, req.layer) * self.num_experts + req.expert;
        self.in_queue[idx] = 0;
        self.stats.dequeued += 1;
        return req;
    }
};

/// Compact binary format for optional externally trained expert-routing predictors.
///
/// Layout (little-endian):
///   [0..4]   magic "SPXP"
///   [4..8]   version (1)
///   [8..10]  num_layers (u16)
///   [10..12] num_experts (u16)
///   [12..14] hidden_dim (u16, 0 = linear, >0 = 2-layer ReLU MLP)
///   [14..16] flags (u16, must be 0)
///   [16..20] payload_bytes (u32)
///   [20..24] header_crc32 (u32, CRC32 over [0..32] with [20..24] zeroed)
///   [24..28] payload_crc32 (u32)
///   [28..32] reserved (u32, 0)
///
/// Linear payload per layer:
///   W[num_experts * num_experts] (f32), b[num_experts] (f32)
/// MLP payload per layer:
///   W1[num_experts * hidden_dim] (f32), b1[hidden_dim] (f32),
///   W2[hidden_dim * num_experts] (f32), b2[num_experts] (f32)
pub const LearnedWeights = struct {
    num_layers: u16,
    num_experts: u16,
    hidden_dim: u16,
    data: []f32,
    layer_stride: usize,
    /// Scratch buffer for MLP hidden activations (length = hidden_dim, 0 for linear).
    hidden_scratch: []f32,

    pub fn payloadFloatsPerLayer(num_experts: usize, hidden_dim: usize) !usize {
        if (hidden_dim == 0) {
            const w = try std.math.mul(usize, num_experts, num_experts);
            return std.math.add(usize, w, num_experts);
        }
        const w1 = try std.math.mul(usize, num_experts, hidden_dim);
        const w2 = try std.math.mul(usize, hidden_dim, num_experts);
        const s1 = try std.math.add(usize, w1, hidden_dim);
        const s2 = try std.math.add(usize, w2, num_experts);
        return std.math.add(usize, s1, s2);
    }

    pub fn init(allocator: Allocator, num_layers: u16, num_experts: u16, hidden_dim: u16) !LearnedWeights {
        if (num_layers == 0 or num_experts == 0) return error.InvalidShape;
        const stride = try payloadFloatsPerLayer(num_experts, hidden_dim);
        const total = try std.math.mul(usize, num_layers, stride);
        const data = try allocator.alloc(f32, total);
        errdefer allocator.free(data);
        @memset(data, 0);
        const hidden_scratch = try allocator.alloc(f32, hidden_dim);
        @memset(hidden_scratch, 0);
        return .{
            .num_layers = num_layers,
            .num_experts = num_experts,
            .hidden_dim = hidden_dim,
            .data = data,
            .layer_stride = stride,
            .hidden_scratch = hidden_scratch,
        };
    }

    pub fn deinit(self: *LearnedWeights, allocator: Allocator) void {
        allocator.free(self.data);
        allocator.free(self.hidden_scratch);
        self.* = undefined;
    }

    pub fn layerSlice(self: *const LearnedWeights, layer: u16) []const f32 {
        const start = @as(usize, layer) * self.layer_stride;
        return self.data[start..][0..self.layer_stride];
    }

    pub fn layerSliceMut(self: *LearnedWeights, layer: u16) []f32 {
        const start = @as(usize, layer) * self.layer_stride;
        return self.data[start..][0..self.layer_stride];
    }

    pub fn encode(self: *const LearnedWeights, allocator: Allocator) ![]u8 {
        const payload_bytes = try std.math.mul(usize, self.data.len, @sizeOf(f32));
        if (payload_bytes > std.math.maxInt(u32)) return error.PayloadTooLarge;
        const total = try std.math.add(usize, WEIGHTS_HEADER_BYTES, payload_bytes);
        const out = try allocator.alloc(u8, total);
        errdefer allocator.free(out);
        @memset(out[0..WEIGHTS_HEADER_BYTES], 0);

        const payload = out[WEIGHTS_HEADER_BYTES..];
        for (self.data, 0..) |v, i| {
            std.mem.writeInt(u32, payload[i * 4 ..][0..4], @bitCast(v), .little);
        }

        const payload_crc = std.hash.Crc32.hash(payload);
        @memcpy(out[0..4], &WEIGHTS_MAGIC);
        std.mem.writeInt(u32, out[4..8], WEIGHTS_VERSION, .little);
        std.mem.writeInt(u16, out[8..10], self.num_layers, .little);
        std.mem.writeInt(u16, out[10..12], self.num_experts, .little);
        std.mem.writeInt(u16, out[12..14], self.hidden_dim, .little);
        std.mem.writeInt(u16, out[14..16], 0, .little);
        std.mem.writeInt(u32, out[16..20], @intCast(payload_bytes), .little);
        std.mem.writeInt(u32, out[20..24], 0, .little);
        std.mem.writeInt(u32, out[24..28], payload_crc, .little);
        std.mem.writeInt(u32, out[28..32], 0, .little);

        const header_crc = std.hash.Crc32.hash(out[0..WEIGHTS_HEADER_BYTES]);
        std.mem.writeInt(u32, out[20..24], header_crc, .little);
        return out;
    }

    pub fn decode(allocator: Allocator, bytes: []const u8) !LearnedWeights {
        if (bytes.len < WEIGHTS_HEADER_BYTES) return error.TruncatedHeader;
        if (!std.mem.eql(u8, bytes[0..4], &WEIGHTS_MAGIC)) return error.InvalidMagic;
        const version = std.mem.readInt(u32, bytes[4..8], .little);
        if (version != WEIGHTS_VERSION) return error.UnsupportedVersion;

        const num_layers = std.mem.readInt(u16, bytes[8..10], .little);
        const num_experts = std.mem.readInt(u16, bytes[10..12], .little);
        const hidden_dim = std.mem.readInt(u16, bytes[12..14], .little);
        const flags = std.mem.readInt(u16, bytes[14..16], .little);
        const payload_bytes = std.mem.readInt(u32, bytes[16..20], .little);
        const stored_header_crc = std.mem.readInt(u32, bytes[20..24], .little);
        const stored_payload_crc = std.mem.readInt(u32, bytes[24..28], .little);
        const reserved = std.mem.readInt(u32, bytes[28..32], .little);

        if (flags != 0 or reserved != 0) return error.UnsupportedFlags;
        if (num_layers == 0 or num_experts == 0) return error.InvalidShape;

        var hdr_copy: [WEIGHTS_HEADER_BYTES]u8 = undefined;
        @memcpy(&hdr_copy, bytes[0..WEIGHTS_HEADER_BYTES]);
        std.mem.writeInt(u32, hdr_copy[20..24], 0, .little);
        if (std.hash.Crc32.hash(&hdr_copy) != stored_header_crc) return error.HeaderChecksumMismatch;

        const expected_floats = try std.math.mul(usize, num_layers, try payloadFloatsPerLayer(num_experts, hidden_dim));
        const expected_bytes = try std.math.mul(usize, expected_floats, @sizeOf(f32));
        if (payload_bytes != expected_bytes) return error.SizeMismatch;
        if (bytes.len != WEIGHTS_HEADER_BYTES + expected_bytes) return error.SizeMismatch;

        const payload = bytes[WEIGHTS_HEADER_BYTES..];
        if (std.hash.Crc32.hash(payload) != stored_payload_crc) return error.PayloadChecksumMismatch;

        var w = try LearnedWeights.init(allocator, num_layers, num_experts, hidden_dim);
        errdefer w.deinit(allocator);
        for (w.data, 0..) |*dst, i| {
            dst.* = @bitCast(std.mem.readInt(u32, payload[i * 4 ..][0..4], .little));
        }
        return w;
    }

    /// Computes raw expert scores for `layer` given sparse active experts from the previous step.
    /// Zero heap allocations.
    pub fn predictScores(self: *LearnedWeights, layer: u16, active_prev: []const u16, out_scores: []f32) void {
        const e: usize = self.num_experts;
        std.debug.assert(out_scores.len >= e);
        const w = self.layerSlice(layer);

        if (self.hidden_dim == 0) {
            const b = w[e * e ..][0..e];
            @memcpy(out_scores[0..e], b);
            for (active_prev) |src| {
                if (src >= e) continue;
                const row = w[@as(usize, src) * e ..][0..e];
                for (out_scores[0..e], row) |*s, weight| s.* += weight;
            }
            return;
        }

        const h_dim: usize = self.hidden_dim;
        const w1 = w[0 .. e * h_dim];
        const b1 = w[e * h_dim ..][0..h_dim];
        const w2 = w[e * h_dim + h_dim ..][0 .. h_dim * e];
        const b2 = w[e * h_dim + h_dim + h_dim * e ..][0..e];

        const h = self.hidden_scratch[0..h_dim];
        @memcpy(h, b1);
        for (active_prev) |src| {
            if (src >= e) continue;
            const row = w1[@as(usize, src) * h_dim ..][0..h_dim];
            for (h, row) |*hv, weight| hv.* += weight;
        }
        for (h) |*hv| hv.* = @max(hv.*, 0.0);

        @memcpy(out_scores[0..e], b2);
        for (h, 0..) |hv, j| {
            if (hv == 0.0) continue;
            const row = w2[j * e ..][0..e];
            for (out_scores[0..e], row) |*s, weight| s.* += hv * weight;
        }
    }
};

pub const ForecasterConfig = struct {
    num_layers: u16,
    num_experts: u16,
    /// Decay counters by right-shifting when an update pushes a counter above this threshold.
    decay_threshold: u16 = 4096,
    /// Also decay a layer's counters every `decay_interval` updates to track bursty regime shifts.
    decay_interval: u32 = 128,
    /// Weight multiplier for temporal same-layer Markov transitions (`t-1 -> t`).
    temporal_weight: u32 = 8,
    /// Weight multiplier for cross-layer transitions (`L-1 -> L`).
    cross_layer_weight: u32 = 12,
    /// Weight multiplier for unigram frequency prior (tie-breaker / cold start).
    freq_weight: u32 = 1,
};

/// Online Markov / co-occurrence expert-routing forecaster with optional learned weights.
/// Zero VRAM overhead; all state lives in compact CPU arrays.
pub const Forecaster = struct {
    cfg: ForecasterConfig,
    /// Per-layer temporal transition counts: `[layer][prev_expert][next_expert]`.
    temporal: []u16,
    /// Per-layer cross-layer transition counts: `[layer][prev_layer_expert][cur_layer_expert]`.
    cross_layer: []u16,
    /// Per-layer unigram frequencies: `[layer][expert]`.
    freq: []u16,
    /// Last primary routed expert observed at each layer (for `O(top_k)` updates).
    last_primary: []u16,
    has_last: []u8,
    updates: []u32,
    score_scratch: []u32,
    fscore_scratch: []f32,
    learned: ?LearnedWeights = null,

    pub const NO_EXPERT: u16 = std.math.maxInt(u16);

    pub fn init(allocator: Allocator, cfg: ForecasterConfig) !Forecaster {
        if (cfg.num_layers == 0 or cfg.num_experts == 0) return error.InvalidShape;
        const l: usize = cfg.num_layers;
        const e: usize = cfg.num_experts;
        const matrix_size = try std.math.mul(usize, l, try std.math.mul(usize, e, e));
        const vec_size = try std.math.mul(usize, l, e);

        const temporal = try allocator.alloc(u16, matrix_size);
        errdefer allocator.free(temporal);
        @memset(temporal, 0);

        const cross_layer = try allocator.alloc(u16, matrix_size);
        errdefer allocator.free(cross_layer);
        @memset(cross_layer, 0);

        const freq = try allocator.alloc(u16, vec_size);
        errdefer allocator.free(freq);
        @memset(freq, 0);

        const last_primary = try allocator.alloc(u16, l);
        errdefer allocator.free(last_primary);
        @memset(last_primary, NO_EXPERT);

        const has_last = try allocator.alloc(u8, l);
        errdefer allocator.free(has_last);
        @memset(has_last, 0);

        const updates = try allocator.alloc(u32, l);
        errdefer allocator.free(updates);
        @memset(updates, 0);

        const score_scratch = try allocator.alloc(u32, e);
        errdefer allocator.free(score_scratch);
        @memset(score_scratch, 0);

        const fscore_scratch = try allocator.alloc(f32, e);
        errdefer allocator.free(fscore_scratch);
        @memset(fscore_scratch, 0);

        return .{
            .cfg = cfg,
            .temporal = temporal,
            .cross_layer = cross_layer,
            .freq = freq,
            .last_primary = last_primary,
            .has_last = has_last,
            .updates = updates,
            .score_scratch = score_scratch,
            .fscore_scratch = fscore_scratch,
        };
    }

    pub fn deinit(self: *Forecaster, allocator: Allocator) void {
        allocator.free(self.temporal);
        allocator.free(self.cross_layer);
        allocator.free(self.freq);
        allocator.free(self.last_primary);
        allocator.free(self.has_last);
        allocator.free(self.updates);
        allocator.free(self.score_scratch);
        allocator.free(self.fscore_scratch);
        if (self.learned) |*w| w.deinit(allocator);
        self.* = undefined;
    }

    pub fn attachLearnedWeights(self: *Forecaster, allocator: Allocator, weights: LearnedWeights) !void {
        if (weights.num_layers != self.cfg.num_layers or weights.num_experts != self.cfg.num_experts) {
            return error.ShapeMismatch;
        }
        if (self.learned) |*old| old.deinit(allocator);
        self.learned = weights;
    }

    pub fn vramBytes(_: *const Forecaster) usize {
        return VRAM_BYTES;
    }

    pub fn cpuBytes(self: *const Forecaster) usize {
        var bytes = (self.temporal.len + self.cross_layer.len + self.freq.len) * @sizeOf(u16);
        bytes += self.last_primary.len * @sizeOf(u16) + self.has_last.len + self.updates.len * @sizeOf(u32);
        bytes += self.score_scratch.len * @sizeOf(u32) + self.fscore_scratch.len * @sizeOf(f32);
        if (self.learned) |w| bytes += (w.data.len + w.hidden_scratch.len) * @sizeOf(f32);
        return bytes;
    }

    pub fn resetState(self: *Forecaster) void {
        @memset(self.last_primary, NO_EXPERT);
        @memset(self.has_last, 0);
    }

    fn matrixRow(self: *Forecaster, mat: []u16, layer: u16, src_expert: u16) []u16 {
        const e: usize = self.cfg.num_experts;
        const base = (@as(usize, layer) * e + src_expert) * e;
        return mat[base..][0..e];
    }

    fn matrixRowConst(self: *const Forecaster, mat: []const u16, layer: u16, src_expert: u16) []const u16 {
        const e: usize = self.cfg.num_experts;
        const base = (@as(usize, layer) * e + src_expert) * e;
        return mat[base..][0..e];
    }

    fn decayLayer(self: *Forecaster, layer: u16) void {
        const e: usize = self.cfg.num_experts;
        const layer_base = @as(usize, layer) * e * e;
        for (self.temporal[layer_base..][0 .. e * e]) |*c| c.* >>= 1;
        for (self.cross_layer[layer_base..][0 .. e * e]) |*c| c.* >>= 1;
        const f_base = @as(usize, layer) * e;
        for (self.freq[f_base..][0..e]) |*c| c.* >>= 1;
    }

    fn bumpCounter(self: *Forecaster, layer: u16, counter: *u16) void {
        const next = counter.* +| 1;
        counter.* = next;
        if (next >= self.cfg.decay_threshold) self.decayLayer(layer);
    }

    /// Updates transition tables in `O(active.len)` time using the primary previous expert
    /// for same-layer temporal tracking and the previous layer's primary expert for cross-layer lookahead.
    pub fn observe(self: *Forecaster, layer: u16, active: []const u16) void {
        if (layer >= self.cfg.num_layers or active.len == 0) return;
        const e: usize = self.cfg.num_experts;
        const f_row = self.freq[@as(usize, layer) * e ..][0..e];

        const prev_same: ?u16 = if (self.has_last[layer] != 0) self.last_primary[layer] else null;
        const prev_layer: ?u16 = if (layer > 0 and self.has_last[layer - 1] != 0) self.last_primary[layer - 1] else null;

        for (active) |dst| {
            if (dst >= e) continue;
            self.bumpCounter(layer, &f_row[dst]);
            if (prev_same) |ps| {
                const row = self.matrixRow(self.temporal, layer, ps);
                self.bumpCounter(layer, &row[dst]);
            }
            if (prev_layer) |pl| {
                const row = self.matrixRow(self.cross_layer, layer, pl);
                self.bumpCounter(layer, &row[dst]);
            }
        }

        const primary = active[0];
        if (primary < e) {
            self.last_primary[layer] = primary;
            self.has_last[layer] = 1;
        }

        self.updates[layer] += 1;
        if (self.cfg.decay_interval > 0 and self.updates[layer] % self.cfg.decay_interval == 0) {
            self.decayLayer(layer);
        }
    }

    /// Predicts top-`out.len` experts for `layer` using:
    ///   - external `LearnedWeights` if attached, OR
    ///   - online temporal + cross-layer Markov transition counts + frequency prior.
    /// When `pinned` > 0, experts below `pinned` (already resident in device memory) are skipped
    /// so prefetch bandwidth targets only streamed host experts.
    pub fn predict(
        self: *Forecaster,
        layer: u16,
        pinned: u32,
        out: []Candidate,
    ) usize {
        if (layer >= self.cfg.num_layers or out.len == 0) return 0;
        const e: usize = self.cfg.num_experts;

        if (self.learned) |*lw| {
            var active_buf: [2]u16 = undefined;
            var n_active: usize = 0;
            if (self.has_last[layer] != 0) {
                active_buf[n_active] = self.last_primary[layer];
                n_active += 1;
            } else if (layer > 0 and self.has_last[layer - 1] != 0) {
                active_buf[n_active] = self.last_primary[layer - 1];
                n_active += 1;
            }
            lw.predictScores(layer, active_buf[0..n_active], self.fscore_scratch[0..e]);
            for (self.score_scratch[0..e], self.fscore_scratch[0..e]) |*dst, f| {
                const clamped = std.math.clamp(f * 1024.0, 0.0, @as(f32, @floatFromInt(std.math.maxInt(u32))));
                dst.* = @intFromFloat(clamped);
            }
        } else {
            const scores = self.score_scratch[0..e];
            const f_row = self.freq[@as(usize, layer) * e ..][0..e];
            for (scores, f_row) |*s, fc| {
                s.* = @as(u32, fc) * self.cfg.freq_weight;
            }
            if (self.has_last[layer] != 0) {
                const t_row = self.matrixRowConst(self.temporal, layer, self.last_primary[layer]);
                for (scores, t_row) |*s, tc| {
                    s.* +|= @as(u32, tc) * self.cfg.temporal_weight;
                }
            }
            if (layer > 0 and self.has_last[layer - 1] != 0) {
                const c_row = self.matrixRowConst(self.cross_layer, layer, self.last_primary[layer - 1]);
                for (scores, c_row) |*s, cc| {
                    s.* +|= @as(u32, cc) * self.cfg.cross_layer_weight;
                }
            }
        }

        // Select top-K deterministically (higher score wins; lower expert index breaks ties).
        var found: usize = 0;
        const scores = self.score_scratch[0..e];
        const start_expert: usize = @min(@as(usize, pinned), e);
        for (start_expert..e) |exp| {
            const sc = scores[exp];
            if (sc == 0) continue;
            if (found < out.len) {
                out[found] = .{ .expert = @intCast(exp), .score = sc };
                found += 1;
                // Insertion sort downward.
                var j = found - 1;
                while (j > 0 and out[j].score > out[j - 1].score) : (j -= 1) {
                    const tmp = out[j - 1];
                    out[j - 1] = out[j];
                    out[j] = tmp;
                }
            } else if (sc > out[found - 1].score) {
                out[found - 1] = .{ .expert = @intCast(exp), .score = sc };
                var j = found - 1;
                while (j > 0 and out[j].score > out[j - 1].score) : (j -= 1) {
                    const tmp = out[j - 1];
                    out[j - 1] = out[j];
                    out[j] = tmp;
                }
            }
        }
        return found;
    }

    /// Predicts upcoming cold experts for `layer` and enqueues them into `queue`.
    pub fn enqueuePrefetch(
        self: *Forecaster,
        layer: u16,
        pinned: u32,
        token_step: u32,
        budget: usize,
        queue: *PrefetchQueue,
        scratch: []Candidate,
    ) usize {
        const k = @min(budget, scratch.len);
        const n = self.predict(layer, pinned, scratch[0..k]);
        var queued: usize = 0;
        for (scratch[0..n]) |cand| {
            const prio: u16 = @intCast(@min(cand.score, std.math.maxInt(u16)));
            if (queue.push(.{
                .layer = layer,
                .expert = cand.expert,
                .priority = prio,
                .token_step = token_step,
            }) == .enqueued) {
                queued += 1;
            }
        }
        return queued;
    }
};

pub const Policy = enum {
    static_pin,
    reactive_lru,
    forecaster_prefetch,
};

pub const SimStats = struct {
    total_accesses: u64 = 0,
    pinned_hits: u64 = 0,
    cache_hits: u64 = 0,
    misses: u64 = 0,
    prefetches_issued: u64 = 0,
    prefetches_useful: u64 = 0,
    prefetches_wasted: u64 = 0,

    pub fn totalHits(self: SimStats) u64 {
        return self.pinned_hits + self.cache_hits;
    }

    pub fn hitRate(self: SimStats) f64 {
        if (self.total_accesses == 0) return 0.0;
        return @as(f64, @floatFromInt(self.totalHits())) / @as(f64, @floatFromInt(self.total_accesses));
    }

    pub fn missRate(self: SimStats) f64 {
        if (self.total_accesses == 0) return 0.0;
        return @as(f64, @floatFromInt(self.misses)) / @as(f64, @floatFromInt(self.total_accesses));
    }

    pub fn liftOver(self: SimStats, baseline: SimStats) f64 {
        return self.hitRate() - baseline.hitRate();
    }

    pub fn missReductionRatio(self: SimStats, baseline: SimStats) f64 {
        if (baseline.misses == 0) return 0.0;
        const delta = @as(f64, @floatFromInt(baseline.misses)) - @as(f64, @floatFromInt(self.misses));
        return delta / @as(f64, @floatFromInt(baseline.misses));
    }
};

const CacheSlot = struct {
    valid: bool = false,
    expert: u16 = 0,
    last_used: u64 = 0,
    prefetched_unused: bool = false,
};

/// Simulates a single-GPU hot-expert pinning + bounded LRU cache + optional prefetch queue
/// over a trace of `(layer, active_experts)` routing decisions.
pub fn simulateTrace(
    allocator: Allocator,
    layers: []const expert_placement.Layer,
    num_experts: u16,
    cache_slots_per_layer: usize,
    prefetch_budget: usize,
    policy: Policy,
    trace_layers: []const u16,
    trace_experts: []const []const u16,
) !SimStats {
    if (trace_layers.len != trace_experts.len) return error.TraceMismatch;
    if (layers.len == 0 or num_experts == 0) return error.InvalidShape;

    var stats = SimStats{};
    const total_slots = try std.math.mul(usize, layers.len, cache_slots_per_layer);
    const cache = try allocator.alloc(CacheSlot, total_slots);
    defer allocator.free(cache);
    @memset(cache, .{});

    var forecaster = try Forecaster.init(allocator, .{
        .num_layers = @intCast(layers.len),
        .num_experts = num_experts,
    });
    defer forecaster.deinit(allocator);

    var queue = try PrefetchQueue.init(
        allocator,
        @max(prefetch_budget * 2, 1),
        @intCast(layers.len),
        num_experts,
    );
    defer queue.deinit(allocator);

    const cand_buf = try allocator.alloc(Candidate, @max(prefetch_budget, 1));
    defer allocator.free(cand_buf);

    var tick: u64 = 1;
    for (trace_layers, trace_experts, 0..) |layer, active, step| {
        const l_info = layers[layer];
        const slots = cache[@as(usize, layer) * cache_slots_per_layer ..][0..cache_slots_per_layer];

        // Prefetch stage: drain predicted cold experts into cache slots ahead of layer execution.
        if (policy == .forecaster_prefetch and cache_slots_per_layer > 0 and prefetch_budget > 0) {
            _ = forecaster.enqueuePrefetch(
                layer,
                l_info.pinned,
                @intCast(step),
                prefetch_budget,
                &queue,
                cand_buf,
            );
            while (queue.pop()) |req| {
                if (req.layer != layer) continue;
                if (l_info.home(req.expert) == .device) continue;
                stats.prefetches_issued += 1;
                if (findSlot(slots, req.expert)) |s| {
                    s.last_used = tick;
                    continue;
                }
                const victim = pickVictim(slots);
                if (victim.valid and victim.prefetched_unused) stats.prefetches_wasted += 1;
                victim.* = .{
                    .valid = true,
                    .expert = req.expert,
                    .last_used = tick,
                    .prefetched_unused = true,
                };
            }
        }

        // Execution stage: check each active expert against static pin and cache.
        for (active) |exp| {
            stats.total_accesses += 1;
            tick += 1;
            if (l_info.home(exp) == .device) {
                stats.pinned_hits += 1;
                continue;
            }
            if (policy == .static_pin or cache_slots_per_layer == 0) {
                stats.misses += 1;
                continue;
            }
            if (findSlot(slots, exp)) |s| {
                stats.cache_hits += 1;
                if (s.prefetched_unused) {
                    stats.prefetches_useful += 1;
                    s.prefetched_unused = false;
                }
                s.last_used = tick;
            } else {
                stats.misses += 1;
                const victim = pickVictim(slots);
                if (victim.valid and victim.prefetched_unused) stats.prefetches_wasted += 1;
                victim.* = .{
                    .valid = true,
                    .expert = exp,
                    .last_used = tick,
                    .prefetched_unused = false,
                };
            }
        }

        if (policy == .forecaster_prefetch) {
            forecaster.observe(layer, active);
        }
    }

    return stats;
}

fn findSlot(slots: []CacheSlot, expert: u16) ?*CacheSlot {
    for (slots) |*s| {
        if (s.valid and s.expert == expert) return s;
    }
    return null;
}

fn pickVictim(slots: []CacheSlot) *CacheSlot {
    var best = &slots[0];
    for (slots[1..]) |*s| {
        if (!s.valid) return s;
        if (!best.valid or s.last_used < best.last_used) best = s;
    }
    return best;
}

// ============================================================================
// Tests
// ============================================================================

test "forecaster uses zero VRAM and PrefetchQueue deduplicates and bounds cleanly" {
    const t = std.testing;
    var q = try PrefetchQueue.init(t.allocator, 2, 2, 8);
    defer q.deinit(t.allocator);

    try t.expectEqual(@as(usize, 0), VRAM_BYTES);
    try t.expectEqual(PushResult.enqueued, q.push(.{ .layer = 0, .expert = 3, .priority = 10, .token_step = 1 }));
    try t.expectEqual(PushResult.deduped, q.push(.{ .layer = 0, .expert = 3, .priority = 20, .token_step = 1 }));
    try t.expectEqual(PushResult.enqueued, q.push(.{ .layer = 0, .expert = 5, .priority = 9, .token_step = 1 }));
    try t.expectEqual(PushResult.dropped, q.push(.{ .layer = 0, .expert = 6, .priority = 8, .token_step = 1 }));
    try t.expectEqual(PushResult.dropped, q.push(.{ .layer = 9, .expert = 0, .priority = 8, .token_step = 1 }));

    try t.expectEqual(@as(usize, 2), q.len());
    const p1 = q.pop().?;
    try t.expectEqual(@as(u16, 3), p1.expert);
    try t.expectEqual(PushResult.enqueued, q.push(.{ .layer = 0, .expert = 3, .priority = 12, .token_step = 2 }));
    try t.expectEqual(@as(u64, 3), q.stats.enqueued);
    try t.expectEqual(@as(u64, 1), q.stats.deduped);
    try t.expectEqual(@as(u64, 2), q.stats.dropped);
    try t.expectEqual(@as(u64, 1), q.stats.dequeued);
}

test "forecaster lifts hit rate on sequential routing trace vs static pin and reactive LRU" {
    const t = std.testing;
    const num_experts: u16 = 32;
    const layers = [_]expert_placement.Layer{.{ .expert_bytes = 1024, .pinned = 4 }};

    // Deterministic repeating sequence of cold experts 4..27 in steps of 2 (LRU with 4 slots always thrashes).
    const steps = 240;
    var trace_layers: [steps]u16 = undefined;
    var trace_storage: [steps][2]u16 = undefined;
    var trace_experts: [steps][]const u16 = undefined;
    for (0..steps) |s| {
        trace_layers[s] = 0;
        const base: u16 = @intCast(4 + (s * 2) % 24);
        trace_storage[s] = .{ base, base + 1 };
        trace_experts[s] = &trace_storage[s];
    }

    const static_stats = try simulateTrace(t.allocator, &layers, num_experts, 4, 2, .static_pin, &trace_layers, &trace_experts);
    const lru_stats = try simulateTrace(t.allocator, &layers, num_experts, 4, 2, .reactive_lru, &trace_layers, &trace_experts);
    const pred_stats = try simulateTrace(t.allocator, &layers, num_experts, 4, 2, .forecaster_prefetch, &trace_layers, &trace_experts);

    try t.expectEqual(@as(f64, 0.0), static_stats.hitRate());
    try t.expectEqual(@as(f64, 0.0), lru_stats.hitRate());
    try t.expect(pred_stats.hitRate() > 0.70);
    try t.expect(pred_stats.liftOver(lru_stats) > 0.70);
    try t.expect(pred_stats.missReductionRatio(lru_stats) > 0.70);
}

test "forecaster adapts to bursty regime shifts and lifts hit rate on skewed traces" {
    const t = std.testing;
    const num_experts: u16 = 48;
    const layers = [_]expert_placement.Layer{.{ .expert_bytes = 1024, .pinned = 4 }};

    // 3 distinct bursty regimes cycling through disjoint cold expert rings of size 10 (> cache_slots = 4).
    const steps = 360;
    var trace_layers: [steps]u16 = undefined;
    var trace_storage: [steps][2]u16 = undefined;
    var trace_experts: [steps][]const u16 = undefined;
    for (0..steps) |s| {
        trace_layers[s] = 0;
        const regime: u16 = @intCast(s / 120);
        const offset = 4 + regime * 12;
        const a: u16 = @intCast(offset + (s * 2) % 10);
        const b: u16 = @intCast(offset + (s * 2 + 1) % 10);
        trace_storage[s] = .{ a, b };
        trace_experts[s] = &trace_storage[s];
    }

    const lru_stats = try simulateTrace(t.allocator, &layers, num_experts, 4, 2, .reactive_lru, &trace_layers, &trace_experts);
    const pred_stats = try simulateTrace(t.allocator, &layers, num_experts, 4, 2, .forecaster_prefetch, &trace_layers, &trace_experts);

    try t.expect(pred_stats.hitRate() > 0.65);
    try t.expect(pred_stats.liftOver(lru_stats) > 0.60);
    try t.expect(pred_stats.prefetches_useful > 0);
}

test "cross-layer lookahead predicts layer L+1 cold experts from layer L" {
    const t = std.testing;
    const num_experts: u16 = 32;
    const layers = [_]expert_placement.Layer{
        .{ .expert_bytes = 1024, .pinned = 4 },
        .{ .expert_bytes = 1024, .pinned = 4 },
    };

    const tokens = 160;
    const steps = tokens * 2;
    var trace_layers: [steps]u16 = undefined;
    var trace_storage: [steps][2]u16 = undefined;
    var trace_experts: [steps][]const u16 = undefined;
    var prng = std.Random.DefaultPrng.init(0x5EED_1234);
    const rng = prng.random();
    for (0..tokens) |tok| {
        // Layer 0 picks a pseudo-random cold expert pair; Layer 1 is deterministically shifted by +4.
        const base: u16 = 4 + rng.uintLessThan(u16, 12);
        trace_layers[tok * 2] = 0;
        trace_storage[tok * 2] = .{ base, base + 1 };
        trace_experts[tok * 2] = &trace_storage[tok * 2];

        trace_layers[tok * 2 + 1] = 1;
        trace_storage[tok * 2 + 1] = .{ base + 4, base + 5 };
        trace_experts[tok * 2 + 1] = &trace_storage[tok * 2 + 1];
    }

    const lru_stats = try simulateTrace(t.allocator, &layers, num_experts, 4, 2, .reactive_lru, &trace_layers, &trace_experts);
    const pred_stats = try simulateTrace(t.allocator, &layers, num_experts, 4, 2, .forecaster_prefetch, &trace_layers, &trace_experts);

    // Layer 1 is strongly predictable from layer 0 even when layer 0 itself is random.
    try t.expect(pred_stats.hitRate() > lru_stats.hitRate() + 0.25);
}

test "LearnedWeights linear and MLP round-trip, inference, and corruption rejection" {
    const t = std.testing;

    // 1. Linear weights round-trip & inference.
    var lin = try LearnedWeights.init(t.allocator, 1, 4, 0);
    defer lin.deinit(t.allocator);
    const lw = lin.layerSliceMut(0);
    // Row 1 -> strongly favors expert 3.
    lw[1 * 4 + 3] = 5.0;
    // Bias favors expert 2 slightly.
    lw[4 * 4 + 2] = 0.5;

    const encoded = try lin.encode(t.allocator);
    defer t.allocator.free(encoded);

    var decoded = try LearnedWeights.decode(t.allocator, encoded);
    defer decoded.deinit(t.allocator);

    var scores: [4]f32 = undefined;
    decoded.predictScores(0, &.{1}, &scores);
    try t.expectApproxEqAbs(@as(f32, 5.0), scores[3], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.5), scores[2], 1e-6);

    // Corrupt magic.
    const bad_magic = try t.allocator.dupe(u8, encoded);
    defer t.allocator.free(bad_magic);
    bad_magic[0] = 'X';
    try t.expectError(error.InvalidMagic, LearnedWeights.decode(t.allocator, bad_magic));

    // Corrupt payload byte without updating CRC.
    const bad_payload = try t.allocator.dupe(u8, encoded);
    defer t.allocator.free(bad_payload);
    bad_payload[WEIGHTS_HEADER_BYTES] ^= 0xFF;
    try t.expectError(error.PayloadChecksumMismatch, LearnedWeights.decode(t.allocator, bad_payload));

    // 2. MLP weights round-trip & integration with Forecaster.
    var mlp = try LearnedWeights.init(t.allocator, 1, 4, 2);
    defer mlp.deinit(t.allocator);
    const mw = mlp.layerSliceMut(0);
    // W1: expert 0 activates hidden unit 0.
    mw[0 * 2 + 0] = 2.0;
    // W2: hidden unit 0 activates expert 2.
    const w2_off = 4 * 2 + 2;
    mw[w2_off + 0 * 4 + 2] = 3.0;

    const mlp_bytes = try mlp.encode(t.allocator);
    defer t.allocator.free(mlp_bytes);
    const mlp_decoded = try LearnedWeights.decode(t.allocator, mlp_bytes);

    var fc = try Forecaster.init(t.allocator, .{ .num_layers = 1, .num_experts = 4 });
    defer fc.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), fc.vramBytes());
    try fc.attachLearnedWeights(t.allocator, mlp_decoded);
    fc.last_primary[0] = 0;
    fc.has_last[0] = 1;
    var cands: [2]Candidate = undefined;
    const n = fc.predict(0, 0, &cands);
    try t.expect(n >= 1);
    try t.expectEqual(@as(u16, 2), cands[0].expert);
}
