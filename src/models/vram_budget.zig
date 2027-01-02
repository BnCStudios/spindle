//! VRAM budget planner, driver headroom reserve, `--ctx auto` solver,
//! dry-run memory estimator, and speculative draft head context gate.
//!
//! Pure arithmetic with zero GPU allocations so limits and reports can be
//! computed before opening buffers or running weights.
const std = @import("std");

pub const MiB: u64 = 1024 * 1024;
pub const GiB: u64 = 1024 * MiB;

/// Minimum driver headroom reserve when VRAM is small.
pub const DEFAULT_MIN_RESERVE_BYTES: u64 = 256 * MiB;
/// Upper cap on the percentage-based driver headroom reserve.
pub const MAX_RESERVE_BYTES: u64 = 500 * MiB;
/// Share of VRAM reserved for the driver, pipelines, and command buffers (5%).
pub const RESERVE_PERCENT: u64 = 5;

/// Above this context length, speculative draft heads are automatically shed
/// so long-context sessions keep VRAM headroom for KV cache.
pub const DRAFT_MAX_CONTEXT: u32 = 32_768;

/// Default deterministic block/page granularity for `--ctx auto`.
pub const DEFAULT_CTX_BLOCK: u32 = 64;

/// Computes the driver headroom reserve:
/// `max(min_reserve, min(5% of vram, 500 MiB))`, clamped to `vram` so callers
/// never underflow on tiny synthetic budgets.
pub fn driverReserve(vram_bytes: u64, min_reserve_bytes: u64) u64 {
    const pct = (vram_bytes / 100) * RESERVE_PERCENT + ((vram_bytes % 100) * RESERVE_PERCENT) / 100;
    const capped = @min(pct, MAX_RESERVE_BYTES);
    return @min(vram_bytes, @max(min_reserve_bytes, capped));
}

/// Usable VRAM after subtracting the driver headroom reserve.
pub fn usableVram(vram_bytes: u64, min_reserve_bytes: u64) u64 {
    return vram_bytes -| driverReserve(vram_bytes, min_reserve_bytes);
}

/// Returns true when the speculative draft head must be auto-disabled for the
/// given context length (strictly above 32,768 tokens).
pub fn shouldDisableDraft(context: u32) bool {
    return context > DRAFT_MAX_CONTEXT;
}

/// Parsed value for `--ctx <N|auto>`.
pub const ContextRequest = union(enum) {
    auto,
    fixed: u32,
};

pub fn parseContextArg(s: []const u8) error{InvalidContext}!ContextRequest {
    if (std.mem.eql(u8, s, "auto")) return .auto;
    const n = std.fmt.parseInt(u32, s, 10) catch return error.InvalidContext;
    if (n == 0) return error.InvalidContext;
    return .{ .fixed = n };
}

pub const BudgetSource = enum {
    flag,
    detected_device,
    unknown,

    pub fn label(self: BudgetSource) []const u8 {
        return switch (self) {
            .flag => "--vram-budget",
            .detected_device => "detected GPU",
            .unknown => "unspecified",
        };
    }
};

/// Input parameters describing a model's memory footprint and constraints.
pub const PlanInput = struct {
    /// Total VRAM cap from `--vram-budget` or detected free GPU memory.
    vram_bytes: u64,
    budget_source: BudgetSource = .flag,
    min_reserve_bytes: u64 = DEFAULT_MIN_RESERVE_BYTES,

    /// GPU weights (non-expert / fixed trunk weights, or all weights for dense).
    weights_bytes: u64,
    /// Speculative draft head weights and draft-only buffers (0 if none).
    draft_bytes: u64 = 0,
    /// Fixed activation/scratch workspace independent of context length.
    workspace_bytes: u64 = 0,
    /// Saved recurrent checkpoints.
    checkpoint_bytes: u64 = 0,
    /// Live recurrent state slots and per-slot buffers.
    recurrent_state_bytes: u64 = 0,
    /// Fixed KV memory (e.g. sliding-window ring buffers or attention tails).
    fixed_kv_bytes: u64 = 0,
    /// Marginal KV cache bytes per context token **per sequence**.
    kv_bytes_per_token: u64,
    /// Marginal non-sequence bytes per context token (e.g. RoPE table).
    rope_bytes_per_token: u64 = 0,

    /// Number of sequences sharing the VRAM budget.
    sequences: u32 = 1,
    /// Whether the caller wants the draft head enabled when context <= 32K.
    draft_requested: bool = false,
    /// Requested context (`auto` or explicit fixed token count).
    ctx_request: ContextRequest = .auto,
    /// Smallest valid context length that the engine can run.
    min_ctx: u32 = 1024,
    /// Model's maximum supported context length.
    max_ctx: u32 = 65_536,
    /// Deterministic rounding granularity (power-of-two or block size >= 1).
    block_size: u32 = DEFAULT_CTX_BLOCK,
};

/// Computed VRAM plan and fit/no-fit verdict.
pub const Plan = struct {
    budget_bytes: u64,
    budget_source: BudgetSource,
    reserve_bytes: u64,
    min_reserve_bytes: u64,
    usable_bytes: u64,

    weights_bytes: u64,
    draft_bytes: u64,
    draft_enabled: bool,
    draft_auto_disabled: bool,
    draft_disable_reason: ?[]const u8,
    workspace_bytes: u64,
    state_and_ckpt_bytes: u64,
    fixed_kv_bytes: u64,
    sequences: u32,

    /// Marginal bytes per context token across all sequences (+ RoPE).
    bytes_per_ctx_token: u64,
    /// Marginal KV bytes per context token across all sequences.
    kv_bytes_per_token_total: u64,
    /// Marginal KV bytes per context token for a single sequence.
    kv_bytes_per_token_per_seq: u64,

    ctx_is_auto: bool,
    requested_ctx: ?u32,
    recommended_ctx: u32,
    max_ctx: u32,
    block_size: u32,

    kv_total_bytes: u64,
    planned_total_bytes: u64,
    fits: bool,
    margin_bytes: u64,
    deficit_bytes: u64,

    pub fn formatReport(self: Plan, w: *std.Io.Writer) !void {
        try w.writeAll("memory estimate (dry-run):\n");
        try w.print("  budget:        {d} MiB ({s})\n", .{ toMiB(self.budget_bytes), self.budget_source.label() });
        try w.print("  headroom:      {d} MiB (max({d}, min({d}%, {d})) MiB rule)\n", .{
            toMiB(self.reserve_bytes),
            toMiB(self.min_reserve_bytes),
            RESERVE_PERCENT,
            toMiB(MAX_RESERVE_BYTES),
        });
        try w.print("  usable:        {d} MiB\n", .{toMiB(self.usable_bytes)});
        try w.print("  weights:       {d} MiB\n", .{toMiB(self.weights_bytes)});
        if (self.draft_auto_disabled) {
            try w.print("  draft head:    0 MiB (auto-disabled: {s})\n", .{
                self.draft_disable_reason orelse "context > 32768",
            });
        } else if (self.draft_enabled) {
            try w.print("  draft head:    {d} MiB (enabled)\n", .{toMiB(self.draft_bytes)});
        } else {
            try w.writeAll("  draft head:    0 MiB (disabled)\n");
        }
        try w.print("  workspace:     {d} MiB\n", .{toMiB(self.workspace_bytes)});
        try w.print("  state/ckpts:   {d} MiB\n", .{toMiB(self.state_and_ckpt_bytes)});
        try w.print("  fixed KV:      {d} MiB\n", .{toMiB(self.fixed_kv_bytes)});
        const kv_mib_per_tok: f64 = @as(f64, @floatFromInt(self.kv_bytes_per_token_total)) / @as(f64, @floatFromInt(MiB));
        try w.print("  KV per token:  {d:.5} MiB/tok ({d} B/tok, {d} seq)\n", .{
            kv_mib_per_tok,
            self.kv_bytes_per_token_total,
            self.sequences,
        });
        if (self.ctx_is_auto) {
            try w.print("  ctx:           auto -> {d} (aligned to {d}, max {d})\n", .{
                self.recommended_ctx,
                self.block_size,
                self.max_ctx,
            });
        } else {
            try w.print("  ctx:           {d} (requested, max {d})\n", .{
                self.requested_ctx orelse self.recommended_ctx,
                self.max_ctx,
            });
        }
        try w.print("  KV total:      {d} MiB\n", .{toMiB(self.kv_total_bytes)});
        try w.print("  planned total: {d} MiB / {d} MiB usable", .{
            toMiB(self.planned_total_bytes),
            toMiB(self.usable_bytes),
        });
        if (self.fits) {
            try w.print(" (margin: {d} MiB)\n", .{toMiB(self.margin_bytes)});
            try w.writeAll("  verdict:       FIT\n");
        } else {
            try w.print(" (deficit: {d} MiB)\n", .{toMiB(self.deficit_bytes)});
            try w.writeAll("  verdict:       NO FIT\n");
        }
    }
};

/// Rounds `ctx` down to a deterministic multiple of `block_size`.
pub fn alignDown(ctx: u32, block_size: u32) u32 {
    const b = if (block_size == 0) 1 else block_size;
    return (ctx / b) * b;
}

/// Saturating conversion to MiB (rounds up when `bytes > 0` for shortfall readability? No, floor for budgets/totals).
pub fn toMiB(bytes: u64) u64 {
    return bytes / MiB;
}

fn solveMaxCtx(
    usable: u64,
    fixed: u64,
    per_tok: u64,
    max_ctx: u32,
    block_size: u32,
) u32 {
    if (fixed > usable) return 0;
    const avail = usable - fixed;
    const raw: u64 = if (per_tok == 0) max_ctx else avail / per_tok;
    const clamped: u32 = @intCast(@min(raw, max_ctx));
    return alignDown(clamped, block_size);
}

fn satAdd(a: u64, b: u64) u64 {
    return a +| b;
}

fn satMul(a: u64, b: u64) u64 {
    return a *| b;
}

/// Solves for the complete VRAM plan, applying:
/// 1. Driver headroom reserve (`max(min_reserve, min(5%, 500 MiB))`)
/// 2. `--ctx auto` solver with deterministic rounding to `block_size`
/// 3. Auto-disable draft head when planned/requested context > 32,768
pub fn plan(in: PlanInput) Plan {
    const seqs: u32 = @max(1, in.sequences);
    const block: u32 = @max(1, in.block_size);
    const reserve = driverReserve(in.vram_bytes, in.min_reserve_bytes);
    const usable = in.vram_bytes -| reserve;

    const state_and_ckpt = satAdd(in.recurrent_state_bytes, in.checkpoint_bytes);
    const kv_per_tok_total = satMul(in.kv_bytes_per_token, seqs);
    const per_tok = satAdd(kv_per_tok_total, in.rope_bytes_per_token);

    const base_fixed = satAdd(
        satAdd(in.weights_bytes, in.workspace_bytes),
        satAdd(state_and_ckpt, in.fixed_kv_bytes),
    );

    const want_draft = in.draft_requested and in.draft_bytes > 0;
    var draft_enabled = want_draft;
    var draft_auto_disabled = false;
    var draft_disable_reason: ?[]const u8 = null;
    var effective_ctx: u32 = 0;

    switch (in.ctx_request) {
        .fixed => |req_ctx| {
            effective_ctx = req_ctx;
            if (want_draft and shouldDisableDraft(req_ctx)) {
                draft_enabled = false;
                draft_auto_disabled = true;
                draft_disable_reason = "context > 32768";
            }
        },
        .auto => {
            if (want_draft) {
                const fixed_with_draft = satAdd(base_fixed, in.draft_bytes);
                const ctx_with_draft = solveMaxCtx(usable, fixed_with_draft, per_tok, in.max_ctx, block);
                if (shouldDisableDraft(ctx_with_draft)) {
                    // Long context (>32K): shed draft head and re-solve with reclaimed VRAM.
                    draft_enabled = false;
                    draft_auto_disabled = true;
                    draft_disable_reason = "planned context > 32768";
                    effective_ctx = solveMaxCtx(usable, base_fixed, per_tok, in.max_ctx, block);
                } else {
                    effective_ctx = ctx_with_draft;
                }
            } else {
                effective_ctx = solveMaxCtx(usable, base_fixed, per_tok, in.max_ctx, block);
            }
        },
    }

    const draft_used = if (draft_enabled) in.draft_bytes else 0;
    const fixed_total = satAdd(base_fixed, draft_used);
    const kv_total = satMul(kv_per_tok_total, effective_ctx);
    const rope_total = satMul(in.rope_bytes_per_token, effective_ctx);
    const planned_total = satAdd(satAdd(fixed_total, kv_total), rope_total);

    const within_budget = planned_total <= usable;
    const meets_min_ctx = switch (in.ctx_request) {
        .auto => effective_ctx >= in.min_ctx,
        .fixed => |req_ctx| req_ctx <= in.max_ctx,
    };
    const fits = within_budget and meets_min_ctx;
    const margin = if (within_budget) usable - planned_total else 0;
    const deficit = if (!within_budget)
        planned_total - usable
    else if (!meets_min_ctx and in.ctx_request == .auto) blk: {
        const min_total = satAdd(fixed_total, satMul(per_tok, in.min_ctx));
        break :blk min_total -| usable;
    } else 0;

    return .{
        .budget_bytes = in.vram_bytes,
        .budget_source = in.budget_source,
        .reserve_bytes = reserve,
        .min_reserve_bytes = in.min_reserve_bytes,
        .usable_bytes = usable,
        .weights_bytes = in.weights_bytes,
        .draft_bytes = draft_used,
        .draft_enabled = draft_enabled,
        .draft_auto_disabled = draft_auto_disabled,
        .draft_disable_reason = draft_disable_reason,
        .workspace_bytes = in.workspace_bytes,
        .state_and_ckpt_bytes = state_and_ckpt,
        .fixed_kv_bytes = in.fixed_kv_bytes,
        .sequences = seqs,
        .bytes_per_ctx_token = per_tok,
        .kv_bytes_per_token_total = kv_per_tok_total,
        .kv_bytes_per_token_per_seq = in.kv_bytes_per_token,
        .ctx_is_auto = in.ctx_request == .auto,
        .requested_ctx = switch (in.ctx_request) {
            .fixed => |n| n,
            .auto => null,
        },
        .recommended_ctx = effective_ctx,
        .max_ctx = in.max_ctx,
        .block_size = block,
        .kv_total_bytes = kv_total,
        .planned_total_bytes = planned_total,
        .fits = fits,
        .margin_bytes = margin,
        .deficit_bytes = deficit,
    };
}

// ============================================================================
// Shift-left unit tests
// ============================================================================

test "driverReserve follows max(min_reserve, min(5% of VRAM, 500 MiB))" {
    const t = std.testing;
    // Small GPU (2 GiB): 5% = 102.4 MiB -> floored to min_reserve (256 MiB).
    try t.expectEqual(256 * MiB, driverReserve(2 * GiB, DEFAULT_MIN_RESERVE_BYTES));
    // 4 GiB: 5% = 204.8 MiB -> floored to min_reserve (256 MiB).
    try t.expectEqual(256 * MiB, driverReserve(4 * GiB, DEFAULT_MIN_RESERVE_BYTES));
    // 8 GiB: 5% = 409.6 MiB -> between 256 and 500 MiB.
    try t.expectEqual((8 * GiB) / 20, driverReserve(8 * GiB, DEFAULT_MIN_RESERVE_BYTES));
    // 10 GiB: 5% = 512 MiB -> capped at 500 MiB.
    try t.expectEqual(500 * MiB, driverReserve(10 * GiB, DEFAULT_MIN_RESERVE_BYTES));
    // 11 GiB (RTX 2080 Ti / GTX 1080 Ti): 5% = 563.2 MiB -> capped at 500 MiB.
    try t.expectEqual(500 * MiB, driverReserve(11 * GiB, DEFAULT_MIN_RESERVE_BYTES));
    // 24 GiB (RTX 4090) & 80 GiB (H100): capped at 500 MiB.
    try t.expectEqual(500 * MiB, driverReserve(24 * GiB, DEFAULT_MIN_RESERVE_BYTES));
    try t.expectEqual(500 * MiB, driverReserve(80 * GiB, DEFAULT_MIN_RESERVE_BYTES));
    // Custom lower min_reserve lets 5% take effect on 4 GiB.
    try t.expectEqual((4 * GiB) / 20, driverReserve(4 * GiB, 128 * MiB));
    // Tiny synthetic budget never underflows.
    try t.expectEqual(100 * MiB, driverReserve(100 * MiB, DEFAULT_MIN_RESERVE_BYTES));
    try t.expectEqual(0, usableVram(100 * MiB, DEFAULT_MIN_RESERVE_BYTES));
}

test "bnc-gpu-01 170 MiB OOM regression prevented by headroom reserve" {
    const t = std.testing;
    // Suppose a 11 GiB card has weights + workspace + KV totaling 11 GiB - 100 MiB:
    // without reserve it looks like it fits, but driver overhead causes OOM by ~170 MiB.
    const vram = 11 * GiB;
    const p = plan(.{
        .vram_bytes = vram,
        .weights_bytes = 10 * GiB,
        .workspace_bytes = 512 * MiB,
        .kv_bytes_per_token = 16 * 1024,
        .ctx_request = .{ .fixed = 26_214 }, // ~409 MiB KV -> 10.90 GiB total
        .min_ctx = 1024,
        .max_ctx = 65_536,
    });
    // Usable is 11 GiB - 500 MiB = 10,764 MiB; planned is ~10,952 MiB -> NO FIT caught early!
    try t.expectEqual(500 * MiB, p.reserve_bytes);
    try t.expect(!p.fits);
    try t.expect(p.deficit_bytes > 0);
}

test "ctx auto solver finds exact boundary and rounds down to block granularity" {
    const t = std.testing;
    // Give exactly enough usable VRAM for weights + 1000 tokens of KV (with 1024 B/tok)
    // With block_size = 64, 1000 must deterministically round down to 960 (15 * 64).
    const reserve: u64 = 500 * MiB;
    const weights: u64 = 10 * GiB;
    const per_tok: u64 = 1024;
    const p = plan(.{
        .vram_bytes = weights + reserve + 1000 * per_tok,
        .weights_bytes = weights,
        .kv_bytes_per_token = per_tok,
        .ctx_request = .auto,
        .min_ctx = 64,
        .max_ctx = 65_536,
        .block_size = 64,
    });
    try t.expect(p.fits);
    try t.expectEqual(@as(u32, 960), p.recommended_ctx);
    try t.expectEqual(@as(u64, 40 * per_tok), p.margin_bytes);

    // Exact multiple fits with zero margin.
    const exact = plan(.{
        .vram_bytes = weights + reserve + 1024 * per_tok,
        .weights_bytes = weights,
        .kv_bytes_per_token = per_tok,
        .ctx_request = .auto,
        .min_ctx = 64,
        .max_ctx = 65_536,
        .block_size = 64,
    });
    try t.expect(exact.fits);
    try t.expectEqual(@as(u32, 1024), exact.recommended_ctx);
    try t.expectEqual(@as(u64, 0), exact.margin_bytes);

    // One byte less drops cleanly by one full block (64 tokens).
    const one_short = plan(.{
        .vram_bytes = weights + reserve + 1024 * per_tok - 1,
        .weights_bytes = weights,
        .kv_bytes_per_token = per_tok,
        .ctx_request = .auto,
        .min_ctx = 64,
        .max_ctx = 65_536,
        .block_size = 64,
    });
    try t.expect(one_short.fits);
    try t.expectEqual(@as(u32, 960), one_short.recommended_ctx);
}

test "ctx auto tight 11 GiB RTX 2080 Ti / GTX 1080 Ti case" {
    const t = std.testing;
    // 11 GiB card (11,264 MiB), 500 MiB reserve -> 10,764 MiB usable.
    // Model: 9,200 MiB weights + 300 MiB workspace + 200 MiB state/ckpts + 64 MiB fixed KV = 9,764 MiB fixed.
    // Remaining for KV: exactly 1,000 MiB.
    // At 32 KiB/tok per sequence (2 sequences = 64 KiB/tok -> 16,000 tokens exact).
    const p = plan(.{
        .vram_bytes = 11 * GiB,
        .weights_bytes = 9200 * MiB,
        .workspace_bytes = 300 * MiB,
        .checkpoint_bytes = 120 * MiB,
        .recurrent_state_bytes = 80 * MiB,
        .fixed_kv_bytes = 64 * MiB,
        .kv_bytes_per_token = 32 * 1024,
        .sequences = 2,
        .ctx_request = .auto,
        .min_ctx = 1024,
        .max_ctx = 131_072,
        .block_size = 64,
    });
    try t.expect(p.fits);
    try t.expectEqual(@as(u64, 500 * MiB), p.reserve_bytes);
    try t.expectEqual(@as(u64, 10_764 * MiB), p.usable_bytes);
    try t.expectEqual(@as(u32, 16_000), p.recommended_ctx);
    try t.expectEqual(@as(u64, 1000 * MiB), p.kv_total_bytes);
    try t.expectEqual(@as(u64, 0), p.margin_bytes);
}

test "ctx auto clamps to model max_ctx and reports NO FIT when min_ctx fails" {
    const t = std.testing;
    const roomy = plan(.{
        .vram_bytes = 80 * GiB,
        .weights_bytes = 4 * GiB,
        .kv_bytes_per_token = 1024,
        .ctx_request = .auto,
        .min_ctx = 1024,
        .max_ctx = 32_768,
        .block_size = 64,
    });
    try t.expect(roomy.fits);
    try t.expectEqual(@as(u32, 32_768), roomy.recommended_ctx);

    const tiny = plan(.{
        .vram_bytes = 4 * GiB,
        .weights_bytes = 4 * GiB,
        .kv_bytes_per_token = 1024,
        .ctx_request = .auto,
        .min_ctx = 1024,
        .max_ctx = 32_768,
        .block_size = 64,
    });
    try t.expect(!tiny.fits);
    try t.expectEqual(@as(u32, 0), tiny.recommended_ctx);
    try t.expectEqual(@as(u64, 256 * MiB), tiny.deficit_bytes);
}

test "speculative draft head auto-disables strictly above 32,768 tokens" {
    const t = std.testing;
    try t.expect(!shouldDisableDraft(16_384));
    try t.expect(!shouldDisableDraft(32_768));
    try t.expect(shouldDisableDraft(32_769));
    try t.expect(shouldDisableDraft(65_536));

    // Fixed 32,768 keeps draft enabled.
    const at_limit = plan(.{
        .vram_bytes = 24 * GiB,
        .weights_bytes = 8 * GiB,
        .draft_bytes = 512 * MiB,
        .draft_requested = true,
        .kv_bytes_per_token = 16 * 1024,
        .ctx_request = .{ .fixed = 32_768 },
    });
    try t.expect(at_limit.draft_enabled);
    try t.expect(!at_limit.draft_auto_disabled);
    try t.expectEqual(@as(u64, 512 * MiB), at_limit.draft_bytes);

    // Fixed 32,769 sheds draft head.
    const over_limit = plan(.{
        .vram_bytes = 24 * GiB,
        .weights_bytes = 8 * GiB,
        .draft_bytes = 512 * MiB,
        .draft_requested = true,
        .kv_bytes_per_token = 16 * 1024,
        .ctx_request = .{ .fixed = 32_769 },
    });
    try t.expect(!over_limit.draft_enabled);
    try t.expect(over_limit.draft_auto_disabled);
    try t.expectEqual(@as(u64, 0), over_limit.draft_bytes);

    // --ctx auto that exceeds 32K sheds draft head and reclaims its VRAM for context.
    const auto_long = plan(.{
        .vram_bytes = 12 * GiB,
        .weights_bytes = 8 * GiB,
        .draft_bytes = 512 * MiB,
        .draft_requested = true,
        .kv_bytes_per_token = 32 * 1024,
        .ctx_request = .auto,
        .max_ctx = 131_072,
        .block_size = 64,
    });
    try t.expect(auto_long.fits);
    try t.expect(auto_long.recommended_ctx > DRAFT_MAX_CONTEXT);
    try t.expect(!auto_long.draft_enabled);
    try t.expect(auto_long.draft_auto_disabled);
    try t.expectEqual(@as(u64, 0), auto_long.draft_bytes);
}

test "formatReport produces exact breakdown for FIT, auto-disabled draft, and NO FIT" {
    const t = std.testing;
    var buf: [2048]u8 = undefined;

    // 1) FIT with draft auto-disabled above 32K
    var w = std.Io.Writer.fixed(&buf);
    const p1 = plan(.{
        .vram_bytes = 24 * GiB,
        .budget_source = .flag,
        .weights_bytes = 8 * GiB,
        .draft_bytes = 512 * MiB,
        .draft_requested = true,
        .workspace_bytes = 256 * MiB,
        .checkpoint_bytes = 128 * MiB,
        .recurrent_state_bytes = 64 * MiB,
        .fixed_kv_bytes = 32 * MiB,
        .kv_bytes_per_token = 16 * 1024,
        .ctx_request = .{ .fixed = 65_536 },
        .max_ctx = 131_072,
    });
    try p1.formatReport(&w);
    const s1 = w.buffered();
    try t.expect(std.mem.indexOf(u8, s1, "budget:        24576 MiB (--vram-budget)") != null);
    try t.expect(std.mem.indexOf(u8, s1, "headroom:      500 MiB") != null);
    try t.expect(std.mem.indexOf(u8, s1, "usable:        24076 MiB") != null);
    try t.expect(std.mem.indexOf(u8, s1, "draft head:    0 MiB (auto-disabled: context > 32768)") != null);
    try t.expect(std.mem.indexOf(u8, s1, "KV per token:") != null);
    try t.expect(std.mem.indexOf(u8, s1, "verdict:       FIT") != null);

    // 2) NO FIT report
    var w2 = std.Io.Writer.fixed(&buf);
    const p2 = plan(.{
        .vram_bytes = 8 * GiB,
        .budget_source = .detected_device,
        .weights_bytes = 9 * GiB,
        .kv_bytes_per_token = 16 * 1024,
        .ctx_request = .auto,
        .min_ctx = 1024,
        .max_ctx = 65_536,
    });
    try p2.formatReport(&w2);
    const s2 = w2.buffered();
    try t.expect(std.mem.indexOf(u8, s2, "detected GPU") != null);
    try t.expect(std.mem.indexOf(u8, s2, "verdict:       NO FIT") != null);
    try t.expect(std.mem.indexOf(u8, s2, "deficit:") != null);
}

test "parseContextArg handles auto and positive integers" {
    const t = std.testing;
    try t.expectEqual(ContextRequest.auto, try parseContextArg("auto"));
    try t.expectEqual(ContextRequest{ .fixed = 16384 }, try parseContextArg("16384"));
    try t.expectError(error.InvalidContext, parseContextArg("0"));
    try t.expectError(error.InvalidContext, parseContextArg("-1"));
    try t.expectError(error.InvalidContext, parseContextArg("abc"));
}
