//! PTX text for the CUDA backend. The driver compiles it for the installed GPU, so no `nvcc` is involved.
//!
//! A `Kernel` is a name, a parameter list and a body. `emit` adds the module header, the entry declaration and the code that
//! loads each parameter `name` into a register `%name`. Pointers become global addresses. All bodies can also use:
//! `%row` (block index in x), `%t` (thread index in the block) and `%i` (thread index in a row of blocks).
//!
//! Row-wise kernels use one block of `block_threads` threads per row. Thread `t` handles the elements `t`, `t + 256`, ... and
//! the threads combine their partial results in shared memory.
const std = @import("std");
const quant = @import("../format/quant.zig");
const Allocator = std.mem.Allocator;
const fmt = std.fmt.comptimePrint;

/// Compute capability 7.5 (Turing). PTX runs on this and every later one.
pub const target_sm = 75;
pub const version = "6.4";
/// Every kernel requires this block size. A launch with another one fails.
pub const block_threads = 256;

pub const Param = struct {
    name: []const u8,
    kind: Kind,

    pub const Kind = enum { ptr, u32, f32 };
};

pub const Kernel = struct {
    name: [:0]const u8,
    params: []const Param,
    body: []const u8,
    /// Reserves `red`, one 32-bit word of shared memory per thread, for `reduce`.
    reduces: bool = false,
};

fn ptr(name: []const u8) Param {
    return .{ .name = name, .kind = .ptr };
}

fn int(name: []const u8) Param {
    return .{ .name = name, .kind = .u32 };
}

fn float(name: []const u8) Param {
    return .{ .name = name, .kind = .f32 };
}

/// `dst[i * dst_stride] = src[i * src_stride]` for `i < n`. Dims: `threads(n)`.
pub const copy_f32 = Kernel{
    .name = "copy_f32",
    .params = &.{ ptr("dst"), ptr("src"), int("n"), int("dst_stride"), int("src_stride") },
    .body = skipUnless("%i", "%n") ++
        \\    .reg .u64 %from, %to;
        \\    .reg .f32 %v;
        \\    mul.wide.u32 %from, %i, %src_stride;
        \\    shl.b64 %from, %from, 2;
        \\    add.u64 %from, %from, %src;
        \\    ld.global.f32 %v, [%from];
        \\    mul.wide.u32 %to, %i, %dst_stride;
        \\    shl.b64 %to, %to, 2;
        \\    add.u64 %to, %to, %dst;
        \\    st.global.f32 [%to], %v;
        \\
    ,
};

/// `y[r, i] = x[r, i] / sqrt(mean(x[r]^2) + eps) * w[i]`, with `x` and `y` of shape `[rows, d]`. `y` may be `x`.
/// Dims: `rows(rows)`.
pub const rmsnorm_f32 = Kernel{
    .name = "rmsnorm_f32",
    .params = &.{ ptr("y"), ptr("x"), ptr("w"), int("rows"), int("d"), float("eps") },
    .reduces = true,
    .body = skipUnless("%row", "%rows") ++ row_offset ++
        \\    .reg .f32 %sum, %v, %g, %len;
        \\
    ++ "    mov.f32 %sum, " ++ f32Bits(0) ++ ";\n" ++
        eachElement("SUM", at("%a", "%x", "%base", "%e") ++
            \\    ld.global.f32 %v, [%a];
            \\    fma.rn.f32 %sum, %v, %v, %sum;
            \\
        ) ++
        reduce("add.f32", "%sum") ++
        \\    cvt.rn.f32.u32 %len, %d;
        \\    div.rn.f32 %sum, %sum, %len;
        \\    add.f32 %sum, %sum, %eps;
        \\    sqrt.rn.f32 %sum, %sum;
        \\
    ++ "    div.rn.f32 %sum, " ++ f32Bits(1) ++ ", %sum;\n" ++
        eachElement("SCALE", at("%a", "%x", "%base", "%e") ++ at("%b", "%w", null, "%e") ++ at("%c", "%y", "%base", "%e") ++
            \\    ld.global.f32 %v, [%a];
            \\    ld.global.f32 %g, [%b];
            \\    mul.rn.f32 %v, %v, %sum;
            \\    mul.rn.f32 %v, %v, %g;
            \\    st.global.f32 [%c], %v;
            \\
        ),
};

/// `out[i] = gate[i] * sigmoid(gate[i]) * up[i]` for `i < n`. `out` may be `gate` or `up`. Dims: `threads(n)`.
pub const silu_mul_f32 = Kernel{
    .name = "silu_mul_f32",
    .params = &.{ ptr("out"), ptr("gate"), ptr("up"), int("n") },
    .body = skipUnless("%i", "%n") ++
        \\    .reg .u64 %a, %b, %c;
        \\    .reg .f32 %g, %u, %z;
        \\
    ++ at("%a", "%gate", null, "%i") ++ at("%b", "%up", null, "%i") ++ at("%c", "%out", null, "%i") ++
        \\    ld.global.f32 %g, [%a];
        \\    ld.global.f32 %u, [%b];
        \\    neg.f32 %z, %g;
        \\
    ++ exp("%z") ++
        "    add.rn.f32 %z, %z, " ++ f32Bits(1) ++ ";\n" ++
        \\    div.rn.f32 %g, %g, %z;
        \\    mul.rn.f32 %g, %g, %u;
        \\    st.global.f32 [%c], %g;
        \\
    ,
};

/// `y[r] = softmax(x[r])` over rows of `d` elements. An element of minus infinity gets probability 0, and a row with a NaN
/// becomes NaN. `y` may be `x`. Dims: `rows(rows)`.
pub const softmax_f32 = Kernel{
    .name = "softmax_f32",
    .params = &.{ ptr("y"), ptr("x"), int("rows"), int("d") },
    .reduces = true,
    .body = skipUnless("%row", "%rows") ++ row_offset ++
        \\    .reg .f32 %top, %sum, %v;
        \\
    ++ "    mov.f32 %top, " ++ f32Bits(-std.math.inf(f32)) ++ ";\n" ++
        eachElement("MAX", at("%a", "%x", "%base", "%e") ++
            \\    ld.global.f32 %v, [%a];
            \\    max.f32 %top, %top, %v;
            \\
        ) ++
        reduce("max.f32", "%top") ++
        "    mov.f32 %sum, " ++ f32Bits(0) ++ ";\n" ++
        eachElement("SUM", at("%a", "%x", "%base", "%e") ++
            \\    ld.global.f32 %v, [%a];
            \\    sub.rn.f32 %v, %v, %top;
            \\
        ++ exp("%v") ++
            \\    add.rn.f32 %sum, %sum, %v;
            \\
        ) ++
        reduce("add.f32", "%sum") ++
        eachElement("DIVIDE", at("%a", "%x", "%base", "%e") ++ at("%c", "%y", "%base", "%e") ++
            \\    ld.global.f32 %v, [%a];
            \\    sub.rn.f32 %v, %v, %top;
            \\
        ++ exp("%v") ++
            \\    div.rn.f32 %v, %v, %sum;
            \\    st.global.f32 [%c], %v;
            \\
        ),
};

/// Rotates the pairs `(buf[h, i], buf[h, i + half])` of each head in place by `pos * inv_freq[i]`, for `i < half`. Heads are
/// `head_dim` apart, and elements from `2 * half` on stay unchanged. Dims: `rope(half, n_head)`.
///
/// `inv_freq` is a table because PTX has no accurate power function. The angle is reduced in FP64, so it stays accurate at
/// large positions.
pub const rope_f32 = Kernel{
    .name = "rope_f32",
    .params = &.{ ptr("buf"), ptr("inv_freq"), int("n_head"), int("head_dim"), int("half"), int("pos") },
    .body =
    \\    .reg .u32 %h;
    \\    mov.u32 %h, %ctaid.y;
    \\
    ++ skipUnless("%h", "%n_head") ++ skipUnless("%i", "%half") ++
        \\    .reg .u64 %base, %a, %b, %f;
        \\    .reg .f64 %turns, %whole, %freq;
        \\    .reg .f32 %f32, %angle, %sn, %cs, %x0, %x1, %y0, %y1;
        \\    mul.wide.u32 %base, %h, %head_dim;
        \\
    ++ at("%a", "%buf", "%base", "%i") ++ at("%b", "%a", null, "%half") ++ at("%f", "%inv_freq", null, "%i") ++
        \\    ld.global.f32 %f32, [%f];
        \\    cvt.f64.f32 %freq, %f32;
        \\    cvt.rn.f64.u32 %turns, %pos;
        \\    mul.rn.f64 %turns, %turns, %freq;
        \\
    ++ "    mul.rn.f64 %turns, %turns, " ++ f64Bits(1.0 / (2.0 * std.math.pi)) ++ ";\n" ++
        \\    cvt.rni.f64.f64 %whole, %turns;
        \\    sub.rn.f64 %turns, %turns, %whole;
        \\
    ++ "    mul.rn.f64 %turns, %turns, " ++ f64Bits(2.0 * std.math.pi) ++ ";\n" ++
        \\    cvt.rn.f32.f64 %angle, %turns;
        \\    sin.approx.f32 %sn, %angle;
        \\    cos.approx.f32 %cs, %angle;
        \\    ld.global.f32 %x0, [%a];
        \\    ld.global.f32 %x1, [%b];
        \\    mul.rn.f32 %y0, %x1, %sn;
        \\    neg.f32 %y0, %y0;
        \\    fma.rn.f32 %y0, %x0, %cs, %y0;
        \\    mul.rn.f32 %y1, %x1, %cs;
        \\    fma.rn.f32 %y1, %x0, %sn, %y1;
        \\    st.global.f32 [%a], %y0;
        \\    st.global.f32 [%b], %y1;
        \\
    ,
};

/// Reference matrix-vector products `y[r] = dot(w[r], x)` for `r < n`, with rows of `k` quantized weights stored exactly as in
/// a GGUF file. `k` is a multiple of the format's block length. Scales are used as stored, as in `quant.dequantRow`.
/// Dims: `rows(n)`.
///
/// Thread `t` decodes element `t` of every group of 256 weights, so all shifts and byte positions are constant in its loop.
///
/// `Q8_0`: 32 weights in 34 bytes.
///   0   f16      d
///   2   [32]i8   q          weight = d * q[e]
pub const q8_0_matvec = matvec(
    "q8_0_matvec",
    quant.Q8_0Block,
    32,
    \\    .reg .u64 %code_at;
    \\    .reg .s32 %q;
    \\    shr.u32 %u, %t, 5;
    \\
++ fmt("    mul.wide.u32 %off, %u, {d};\n", .{@sizeOf(quant.Q8_0Block)}) ++
    \\    add.u64 %block, %block, %off;
    \\    and.b32 %u, %t, 31;
    \\    cvt.u64.u32 %code_at, %u;
    \\
,
    "    add.u64 %a, %block, %code_at;\n" ++
        fmt("    ld.global.s8 %q, [%a+{d}];\n", .{@offsetOf(quant.Q8_0Block, "qs")}) ++
        half("%scale", @offsetOf(quant.Q8_0Block, "d")) ++
        \\    cvt.rn.f32.s32 %weight, %q;
        \\    mul.rn.f32 %weight, %weight, %scale;
        \\
    ,
);

/// `Q4_K`: 256 weights in 144 bytes, 8 groups `j` of 32.
///   0   f16      d
///   2   f16      dmin
///   4   [12]u8   scales     6-bit scale and minimum of each group. With a = scales[j % 4], b = scales[4 + j % 4] and
///                           c = scales[8 + j % 4]:
///                           j < 4:  scale = a & 63                  min = b & 63
///                           j >= 4: scale = c & 15 | (a >> 6) << 4  min = c >> 4 | (b >> 6) << 4
///   16  [128]u8  q          element e is in byte e / 64 * 32 + e % 32, low nibble if j is even, high nibble if odd
///                           weight = d * scale * q - dmin * min
pub const q4_k_matvec = matvec(
    "q4_k_matvec",
    quant.Q4_KBlock,
    256,
    \\    .reg .u64 %code_at, %scale_at;
    \\    .reg .u32 %code_shift, %s0, %s1, %s2, %lo, %hi, %min;
    \\    .reg .pred %late;
    \\    shr.u32 %u, %t, 6;
    \\    shl.b32 %u, %u, 5;
    \\    and.b32 %s0, %t, 31;
    \\    add.u32 %u, %u, %s0;
    \\    cvt.u64.u32 %code_at, %u;
    \\    shr.u32 %u, %t, 5;
    \\    setp.ge.u32 %late, %u, 4;
    \\    and.b32 %code_shift, %u, 1;
    \\    shl.b32 %code_shift, %code_shift, 2;
    \\    and.b32 %u, %u, 3;
    \\    cvt.u64.u32 %scale_at, %u;
    \\
,
    "    add.u64 %a, %block, %scale_at;\n" ++
        fmt("    ld.global.u8 %s0, [%a+{d}];\n    ld.global.u8 %s1, [%a+{d}];\n    ld.global.u8 %s2, [%a+{d}];\n", .{
            @offsetOf(quant.Q4_KBlock, "scales"),
            @offsetOf(quant.Q4_KBlock, "scales") + 4,
            @offsetOf(quant.Q4_KBlock, "scales") + 8,
        }) ++
        \\    and.b32 %lo, %s2, 15;
        \\    shr.u32 %hi, %s0, 6;
        \\    shl.b32 %hi, %hi, 4;
        \\    or.b32 %lo, %lo, %hi;
        \\    and.b32 %u, %s0, 63;
        \\    selp.b32 %u, %lo, %u, %late;
        \\    shr.u32 %lo, %s2, 4;
        \\    shr.u32 %hi, %s1, 6;
        \\    shl.b32 %hi, %hi, 4;
        \\    or.b32 %lo, %lo, %hi;
        \\    and.b32 %min, %s1, 63;
        \\    selp.b32 %min, %lo, %min, %late;
        \\    cvt.rn.f32.u32 %scale, %u;
        \\    cvt.rn.f32.u32 %offset, %min;
        \\
    ++ half("%weight", @offsetOf(quant.Q4_KBlock, "d")) ++
        "    mul.rn.f32 %scale, %scale, %weight;\n" ++
        half("%weight", @offsetOf(quant.Q4_KBlock, "dmin")) ++
        "    mul.rn.f32 %offset, %offset, %weight;\n" ++
        "    add.u64 %a, %block, %code_at;\n" ++
        fmt("    ld.global.u8 %u, [%a+{d}];\n", .{@offsetOf(quant.Q4_KBlock, "qs")}) ++
        \\    shr.u32 %u, %u, %code_shift;
        \\    and.b32 %u, %u, 15;
        \\    cvt.rn.f32.u32 %weight, %u;
        \\    neg.f32 %offset, %offset;
        \\    fma.rn.f32 %weight, %weight, %scale, %offset;
        \\
    ,
);

/// `Q3_K`: 256 weights in 110 bytes, 16 groups `j` of 16.
///   0   [32]u8   hmask      bit 2 of code e is bit e / 32 of byte e % 32
///   32  [64]u8   q          bits 0 and 1 of code e, see `crumb`
///   96  [12]u8   scales     6-bit scale: low nibble of scales[j] for j < 8, high nibble of scales[j - 8] for j >= 8, and
///                           above it the two bits at 2 * (j / 4) of scales[8 + j % 4]
///   108 f16      d          weight = d * (scale - 32) * (code - 4)
pub const q3_k_matvec = matvec(
    "q3_k_matvec",
    quant.Q3_KBlock,
    256,
    crumb_setup ++
        \\    .reg .u64 %mask_at, %low_at, %high_at;
        \\    .reg .u32 %mask_shift, %low_shift, %high_shift, %bits, %j;
        \\    .reg .s32 %q;
        \\    and.b32 %u, %t, 31;
        \\    cvt.u64.u32 %mask_at, %u;
        \\    shr.u32 %mask_shift, %t, 5;
        \\    shr.u32 %j, %t, 4;
        \\    and.b32 %u, %j, 7;
        \\    cvt.u64.u32 %low_at, %u;
        \\    shr.u32 %low_shift, %j, 3;
        \\    shl.b32 %low_shift, %low_shift, 2;
        \\    and.b32 %u, %j, 3;
        \\    cvt.u64.u32 %high_at, %u;
        \\    shr.u32 %high_shift, %j, 2;
        \\    shl.b32 %high_shift, %high_shift, 1;
        \\
    ,
    "    add.u64 %a, %block, %low_at;\n" ++
        fmt("    ld.global.u8 %u, [%a+{d}];\n", .{@offsetOf(quant.Q3_KBlock, "scales")}) ++
        \\    shr.u32 %u, %u, %low_shift;
        \\    and.b32 %u, %u, 15;
        \\    add.u64 %a, %block, %high_at;
        \\
    ++ fmt("    ld.global.u8 %bits, [%a+{d}];\n", .{@offsetOf(quant.Q3_KBlock, "scales") + 8}) ++
        \\    shr.u32 %bits, %bits, %high_shift;
        \\    and.b32 %bits, %bits, 3;
        \\    shl.b32 %bits, %bits, 4;
        \\    or.b32 %u, %u, %bits;
        \\    sub.s32 %q, %u, 32;
        \\    cvt.rn.f32.s32 %scale, %q;
        \\
    ++ half("%weight", @offsetOf(quant.Q3_KBlock, "d")) ++
        "    mul.rn.f32 %scale, %scale, %weight;\n" ++
        crumb(@offsetOf(quant.Q3_KBlock, "qs")) ++
        "    add.u64 %a, %block, %mask_at;\n" ++
        fmt("    ld.global.u8 %bits, [%a+{d}];\n", .{@offsetOf(quant.Q3_KBlock, "hmask")}) ++
        \\    shr.u32 %bits, %bits, %mask_shift;
        \\    and.b32 %bits, %bits, 1;
        \\    shl.b32 %bits, %bits, 2;
        \\    or.b32 %u, %u, %bits;
        \\    sub.s32 %q, %u, 4;
        \\    cvt.rn.f32.s32 %weight, %q;
        \\    mul.rn.f32 %weight, %weight, %scale;
        \\
    ,
);

/// `Q2_K`: 256 weights in 84 bytes, 16 groups `j` of 16.
///   0   [16]u8   scales     scale in the low nibble of scales[j], minimum in the high nibble
///   16  [64]u8   q          code e, see `crumb`
///   80  f16      d
///   82  f16      dmin       weight = d * scale * code - dmin * min
pub const q2_k_matvec = matvec(
    "q2_k_matvec",
    quant.Q2_KBlock,
    256,
    crumb_setup ++
        \\    .reg .u64 %scale_at;
        \\    .reg .u32 %min;
        \\    shr.u32 %u, %t, 4;
        \\    cvt.u64.u32 %scale_at, %u;
        \\
    ,
    "    add.u64 %a, %block, %scale_at;\n" ++
        fmt("    ld.global.u8 %u, [%a+{d}];\n", .{@offsetOf(quant.Q2_KBlock, "scales")}) ++
        \\    shr.u32 %min, %u, 4;
        \\    and.b32 %u, %u, 15;
        \\    cvt.rn.f32.u32 %scale, %u;
        \\    cvt.rn.f32.u32 %offset, %min;
        \\
    ++ half("%weight", @offsetOf(quant.Q2_KBlock, "d")) ++
        "    mul.rn.f32 %scale, %scale, %weight;\n" ++
        half("%weight", @offsetOf(quant.Q2_KBlock, "dmin")) ++
        "    mul.rn.f32 %offset, %offset, %weight;\n" ++
        crumb(@offsetOf(quant.Q2_KBlock, "qs")) ++
        \\    cvt.rn.f32.u32 %weight, %u;
        \\    neg.f32 %offset, %offset;
        \\    fma.rn.f32 %weight, %weight, %scale, %offset;
        \\
    ,
);

pub const all = [_]*const Kernel{
    &copy_f32,    &rmsnorm_f32, &silu_mul_f32, &softmax_f32, &rope_f32,
    &q8_0_matvec, &q4_k_matvec, &q3_k_matvec,  &q2_k_matvec,
};

/// `setup` runs once per thread, `decode` once per group of 256 weights. `decode` leaves the weight of element `%e` in
/// `%weight`, reading from `%block`, the start of the group. `setup` may move `%block` within the group.
fn matvec(comptime name: [:0]const u8, comptime Block: type, comptime block_len: u32, comptime setup: []const u8, comptime decode: []const u8) Kernel {
    return .{
        .name = name,
        .params = &.{ ptr("y"), ptr("w"), ptr("x"), int("n"), int("k") },
        .reduces = true,
        .body = skipUnless("%row", "%n") ++
            \\    .reg .u64 %block, %off, %a, %b;
            \\    .reg .u32 %u, %e;
            \\    .reg .b16 %h16;
            \\    .reg .f32 %sum, %weight, %scale, %offset, %v;
            \\    .reg .pred %done;
            \\
        ++ fmt("    div.u32 %u, %k, {d};\n    mul.lo.u32 %u, %u, {d};\n", .{ block_len, @sizeOf(Block) }) ++
            \\    mul.wide.u32 %block, %row, %u;
            \\    add.u64 %block, %block, %w;
            \\
        ++ setup ++
            "    mov.f32 %sum, " ++ f32Bits(0) ++ ";\n" ++
            \\    mov.u32 %e, %t;
            \\GROUP:
            \\    setp.ge.u32 %done, %e, %k;
            \\    @%done bra GROUPS_DONE;
            \\
        ++ decode ++ at("%b", "%x", null, "%e") ++
            \\    ld.global.f32 %v, [%b];
            \\    fma.rn.f32 %sum, %weight, %v, %sum;
            \\
        ++ fmt("    add.u64 %block, %block, {d};\n    add.u32 %e, %e, 256;\n", .{256 / block_len * @sizeOf(Block)}) ++
            \\    bra GROUP;
            \\GROUPS_DONE:
            \\
        ++ reduce("add.f32", "%sum") ++ skipUnless("%t", "1") ++ at("%a", "%y", null, "%row") ++
            "    st.global.f32 [%a], %sum;\n",
    };
}

/// Position of the two-bit code of element `t`, in 64 bytes laid out as in `quant.crumb`: byte `t / 128 * 32 + t % 32`, shifted
/// by `t % 128 / 32 * 2`.
const crumb_setup =
    \\    .reg .u64 %code_at;
    \\    .reg .u32 %code_shift, %tmp;
    \\    shr.u32 %u, %t, 7;
    \\    shl.b32 %u, %u, 5;
    \\    and.b32 %tmp, %t, 31;
    \\    add.u32 %u, %u, %tmp;
    \\    cvt.u64.u32 %code_at, %u;
    \\    shr.u32 %code_shift, %t, 5;
    \\    and.b32 %code_shift, %code_shift, 3;
    \\    shl.b32 %code_shift, %code_shift, 1;
    \\
;

/// Loads the two-bit code into `%u`.
fn crumb(comptime offset: usize) []const u8 {
    return "    add.u64 %a, %block, %code_at;\n" ++ fmt("    ld.global.u8 %u, [%a+{d}];\n", .{offset}) ++
        \\    shr.u32 %u, %u, %code_shift;
        \\    and.b32 %u, %u, 3;
        \\
    ;
}

/// Loads the FP16 value at a byte offset of `%block`.
fn half(comptime dst: []const u8, comptime offset: usize) []const u8 {
    return fmt("    ld.global.b16 %h16, [%block+{d}];\n    cvt.f32.f16 {s}, %h16;\n", .{ offset, dst });
}

fn f32Bits(comptime x: f32) []const u8 {
    return fmt("0f{X:0>8}", .{@as(u32, @bitCast(x))});
}

fn f64Bits(comptime x: f64) []const u8 {
    return fmt("0d{X:0>16}", .{@as(u64, @bitCast(x))});
}

/// Ends the thread unless `a < b`.
fn skipUnless(comptime a: []const u8, comptime b: []const u8) []const u8 {
    return fmt(
        \\    {{
        \\        .reg .pred %out_of_range;
        \\        setp.ge.u32 %out_of_range, {s}, {s};
        \\        @%out_of_range ret;
        \\    }}
        \\
    , .{ a, b });
}

/// `dst = &base[offset + index]` for 32-bit elements. `offset` is a 64-bit register, `index` a 32-bit one.
fn at(comptime dst: []const u8, comptime base: []const u8, comptime offset: ?[]const u8, comptime index: []const u8) []const u8 {
    return fmt("    cvt.u64.u32 {s}, {s};\n", .{ dst, index }) ++
        (if (offset) |o| fmt("    add.u64 {0s}, {0s}, {1s};\n", .{ dst, o }) else "") ++
        fmt("    shl.b64 {0s}, {0s}, 2;\n    add.u64 {0s}, {0s}, {1s};\n", .{ dst, base });
}

/// `%base = row * d` and the registers of `eachElement`.
const row_offset =
    \\    .reg .u64 %base, %a, %b, %c;
    \\    .reg .u32 %e;
    \\    .reg .pred %done;
    \\    mul.wide.u32 %base, %row, %d;
    \\
;

/// Runs `body` for the elements `%e` of a row that belong to this thread.
fn eachElement(comptime label: []const u8, comptime body: []const u8) []const u8 {
    return fmt(
        \\    mov.u32 %e, %t;
        \\{0s}:
        \\    setp.ge.u32 %done, %e, %d;
        \\    @%done bra {0s}_DONE;
        \\
    , .{label}) ++ body ++ fmt(
        \\    add.u32 %e, %e, 256;
        \\    bra {0s};
        \\{0s}_DONE:
        \\
    , .{label});
}

/// `reg = e^reg`. PTX only has an approximate `2^x`, so the exponent is split into an integer and a fraction that a fused
/// multiply computes without rounding the product. Arguments below -200, including minus infinity, give 0. NaN stays NaN.
fn exp(comptime reg: []const u8) []const u8 {
    return fmt(
        \\    {{
        \\        .reg .f32 %whole, %part;
        \\        .reg .pred %tiny;
        \\        setp.lt.f32 %tiny, {0s}, {1s};
        \\        selp.f32 {0s}, {1s}, {0s}, %tiny;
        \\        mul.rn.f32 %whole, {0s}, {2s};
        \\        cvt.rni.f32.f32 %whole, %whole;
        \\        neg.f32 %part, %whole;
        \\        fma.rn.f32 %part, {0s}, {2s}, %part;
        \\        fma.rn.f32 %part, {0s}, {3s}, %part;
        \\        ex2.approx.f32 %part, %part;
        \\        ex2.approx.f32 %whole, %whole;
        \\        mul.rn.f32 {0s}, %part, %whole;
        \\    }}
        \\
    , .{ reg, f32Bits(-200), f32Bits(log2e), f32Bits(@floatCast(std.math.log2e - @as(comptime_float, log2e))) });
}
const log2e: f32 = std.math.log2e;

/// Combines `reg` over all threads of the block with `op` and gives every thread the result. In each step the lower half of
/// the remaining threads adds the values of the upper half.
fn reduce(comptime op: []const u8, comptime reg: []const u8) []const u8 {
    comptime var text: []const u8 = fmt(
        \\    {{
        \\        .reg .u64 %slot, %red;
        \\        .reg .f32 %other;
        \\        .reg .pred %lower;
        \\        mov.u64 %red, red;
        \\        mul.wide.u32 %slot, %t, 4;
        \\        add.u64 %slot, %slot, %red;
        \\        st.shared.f32 [%slot], {s};
        \\
    , .{reg});
    comptime var n = block_threads / 2;
    inline while (n > 0) : (n /= 2) {
        text = text ++ fmt(
            \\        bar.sync 0;
            \\        setp.lt.u32 %lower, %t, {0d};
            \\        @%lower ld.shared.f32 %other, [%slot+{1d}];
            \\        @%lower {2s} {3s}, {3s}, %other;
            \\        @%lower st.shared.f32 [%slot], {3s};
            \\
        , .{ n, n * 4, op, reg });
    }
    // The last barrier keeps a following reduction from overwriting slot 0 before every thread has read it.
    return text ++ fmt(
        \\        bar.sync 0;
        \\        ld.shared.f32 {s}, [red];
        \\        bar.sync 0;
        \\    }}
        \\
    , .{reg});
}

/// Writes a module with the given kernels.
pub fn write(out: *std.Io.Writer, kernels: []const *const Kernel) std.Io.Writer.Error!void {
    try out.print(".version {s}\n.target sm_{d}\n.address_size 64\n", .{ version, target_sm });
    for (kernels) |k| {
        try out.print("\n.visible .entry {s}(\n", .{k.name});
        for (k.params, 0..) |p, i| {
            const ty = if (p.kind == .ptr) "u64" else @tagName(p.kind);
            try out.print("    .param .{s} {s}_{s}{s}\n", .{ ty, k.name, p.name, if (i + 1 < k.params.len) "," else "" });
        }
        try out.print(")\n.reqntid {d}, 1, 1\n{{\n", .{block_threads});
        if (k.reduces) try out.print("    .shared .align 4 .b8 red[{d}];\n", .{block_threads * 4});
        for (k.params) |p| {
            const ty = if (p.kind == .ptr) "u64" else @tagName(p.kind);
            try out.print("    .reg .{0s} %{1s};\n    ld.param.{0s} %{1s}, [{2s}_{1s}];\n", .{ ty, p.name, k.name });
            if (p.kind == .ptr) try out.print("    cvta.to.global.u64 %{0s}, %{0s};\n", .{p.name});
        }
        try out.writeAll(
            \\    .reg .u32 %t, %row, %i;
            \\    mov.u32 %t, %tid.x;
            \\    mov.u32 %row, %ctaid.x;
            \\
        );
        try out.print("    mad.lo.u32 %i, %row, {d}, %t;\n", .{block_threads});
        try out.writeAll(k.body);
        try out.writeAll("    ret;\n}\n");
    }
}

/// A module as text for `runtime.Context.createModule`.
pub fn emit(gpa: Allocator, kernels: []const *const Kernel) Allocator.Error![:0]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    write(&out.writer, kernels) catch return error.OutOfMemory;
    return out.toOwnedSliceSentinel(0);
}

fn count(text: []const u8, needle: []const u8) usize {
    return std.mem.count(u8, text, needle);
}

test "module header, entry names and parameters" {
    const t = std.testing;
    const text = try emit(t.allocator, &all);
    defer t.allocator.free(text);
    try t.expect(std.mem.startsWith(u8, text, ".version 6.4\n.target sm_75\n.address_size 64\n"));
    try t.expectEqual(1, count(text, ".version"));
    try t.expectEqual(1, count(text, ".target"));
    try t.expectEqual(all.len, count(text, ".visible .entry "));
    try t.expectEqual(all.len, count(text, ".reqntid 256, 1, 1\n"));
    inline for (.{ "copy_f32", "rmsnorm_f32", "silu_mul_f32", "softmax_f32", "rope_f32", "q8_0_matvec", "q4_k_matvec", "q3_k_matvec", "q2_k_matvec" }) |name| {
        try t.expectEqual(1, count(text, ".visible .entry " ++ name ++ "(\n"));
    }
    try t.expectEqual(1, count(text, "    .param .f32 rmsnorm_f32_eps\n)"));
    try t.expectEqual(1, count(text, "    ld.param.f32 %eps, [rmsnorm_f32_eps];\n"));
}

test "each kernel is balanced ASCII without leftover format strings" {
    const t = std.testing;
    for (all) |k| {
        const text = try emit(t.allocator, &.{k});
        defer t.allocator.free(text);
        for ([_][2]u8{ "{}".*, "()".*, "[]".* }) |pair| {
            var depth: usize = 0;
            for (text) |c| {
                if (c == pair[0]) depth += 1;
                if (c == pair[1]) {
                    try t.expect(depth > 0);
                    depth -= 1;
                }
            }
            try t.expectEqual(0, depth);
        }
        for (text) |c| try t.expect(c == '\n' or (c >= ' ' and c < 127));
        // Statements end with a semicolon, and only labels, braces and the declaration lines before the body do not.
        const body = text[std.mem.indexOf(u8, text, "\n{\n").? + 3 ..];
        var lines = std.mem.tokenizeScalar(u8, body, '\n');
        while (lines.next()) |line| {
            const last = line[line.len - 1];
            try t.expect(last == ';' or last == ':' or last == '{' or last == '}');
        }
        try t.expectEqual(k.reduces, count(text, "red[1024]") == 1);
    }
}

test "every branch target and register is declared" {
    const t = std.testing;
    const special = [_][]const u8{ "%tid", "%ctaid" };
    for (all) |k| {
        const text = try emit(t.allocator, &.{k});
        defer t.allocator.free(text);
        var declared: std.StringHashMapUnmanaged(void) = .empty;
        defer declared.deinit(t.allocator);
        for (special) |name| try declared.put(t.allocator, name, {});
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " ");
            const declares = std.mem.startsWith(u8, line, ".reg ");
            var rest = line;
            while (std.mem.indexOfScalar(u8, rest, '%')) |start| {
                var end = start + 1;
                while (end < rest.len and (std.ascii.isAlphanumeric(rest[end]) or rest[end] == '_')) end += 1;
                const name = rest[start..end];
                if (declares) try declared.put(t.allocator, name, {}) else try t.expect(declared.contains(name));
                rest = rest[end..];
            }
            if (std.mem.indexOf(u8, line, "bra ")) |b| {
                const label = std.mem.trimEnd(u8, line[b + 4 ..], ";");
                var buf: [64]u8 = undefined;
                try t.expectEqual(1, count(text, try std.fmt.bufPrint(&buf, "\n{s}:\n", .{label})));
            }
        }
    }
}

test "float literals are exact bit patterns" {
    try std.testing.expectEqualStrings("0f3F800000", f32Bits(1));
    try std.testing.expectEqualStrings("0fFF800000", f32Bits(-std.math.inf(f32)));
    try std.testing.expectEqualStrings("0d3FF0000000000000", f64Bits(1));
}
