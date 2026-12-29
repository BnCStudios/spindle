//! `sl`: a small pure-Zig GLSL-subset -> SPIR-V 1.5 compute-shader compiler.
//!
//! Kernels are written as text and compiled in memory at startup (no glslc/shaderc/SDK). Supported:
//!   - `local N;`, `push { type name; ... };`, `buffer(B) [readonly] [coherent] type name[];`, `shared type name[N];`, `private type name[N];`
//!   - scalar/vector `bool int uint float` types, 16-bit floats (`half hvec2 hvec4`, converted explicitly), fixed-size local arrays, user functions (value params)
//!   - `exact` before a declaration or assignment: its float operations are neither reordered nor fused
//!   - `if/else`, `for`, `while`, `break`, `continue`, `return`, `unroll for`
//!   - GLSL.std.450 math, half packing, bitfield ops, subgroup reductions, atomics and barriers
//!   - 16x16 cooperative matrices of the subgroup: `mat_a` and `mat_b` hold halves, `mat_c` floats. `loadA(array[i], stride)`
//!     reads rows, `loadB` columns; `matZero()`, `matMulAdd(a, b, c)` and `storeC(array[i], stride, c)`, which writes columns
//!   - `#if NAME [==|!=|>|< N]`, `#else`, `#endif`, and caller-supplied token defines
//!   - `#rep v N` ... `#end`: repeats the lines N times with `$v` replaced by 0..N-1, also inside identifiers
//! Differences from GLSL: `&&`, `||` and `?:` evaluate every operand.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Id = u32;

pub const Def = struct { []const u8, []const u8 };
pub const Error = error{ OutOfMemory, ShaderCompile };

const Base = enum(u8) { void, bool, int, uint, float, half, mat_a, mat_b, mat_c };
const Ty = struct {
    b: Base = .void,
    n: u8 = 1,
    fn eq(a: Ty, o: Ty) bool {
        return a.b == o.b and a.n == o.n;
    }
    fn scalar(a: Ty) Ty {
        return .{ .b = a.b, .n = 1 };
    }
};
const Sc = enum(u32) { input = 1, workgroup = 4, private = 6, function = 7, push = 9, ssbo = 12 };

const V = struct { id: Id = 0, ty: Ty = .{}, lit: ?i64 = null };
const Ptr = struct { id: Id, ty: Ty, sc: Sc };
const Arr = struct { id: Id, elem: Ty, sc: Sc };
const Func = struct { id: Id, ret: Ty, params: []const Ty };
const Sym = union(enum) { val: V, ptr: Ptr, arr: Arr, push: struct { idx: u32, ty: Ty }, func: Func };
const Ref = union(enum) { val: V, ptr: Ptr, arr: Arr };

const Tok = struct {
    k: enum { ident, int, float, punct, eof },
    s: []const u8,
    line: u32,
};

const puncts3 = [_][]const u8{ "<<=", ">>=" };
const puncts2 = [_][]const u8{ "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+=", "-=", "*=", "/=", "|=", "&=", "^=", "++", "--" };

const Compiler = struct {
    a: Allocator,
    name: []const u8,
    toks: std.ArrayList(Tok) = .empty,
    p: usize = 0,

    next: Id = 1,
    decs: std.ArrayList(u32) = .empty,
    types: std.ArrayList(u32) = .empty,
    funcs: std.ArrayList(u32) = .empty,
    locals: std.ArrayList(u32) = .empty,
    body: std.ArrayList(u32) = .empty,
    ifaces: std.ArrayList(Id) = .empty,
    cache: std.StringHashMapUnmanaged(Id) = .empty,
    syms: std.ArrayList(struct { name: []const u8, sym: Sym }) = .empty,
    glsl: Id = 0,
    main_id: Id = 0,
    local: [3]u32 = .{ 64, 1, 1 },
    push_id: Id = 0,
    push_tys: std.ArrayList(Ty) = .empty,
    ret_ty: Ty = .{},
    terminated: bool = false,
    brk: Id = 0,
    cont: Id = 0,
    n_bindings: u32 = 0,
    clustered: bool = false,
    matrices: bool = false,
    halves: bool = false,
    /// Inside an `exact` statement.
    exact: bool = false,

    fn fail(c: *Compiler, comptime fmt: []const u8, args: anytype) Error {
        const t = if (c.p < c.toks.items.len) c.toks.items[c.p] else Tok{ .k = .eof, .s = "", .line = 0 };
        std.debug.print("sl: {s}:{d} near '{s}': " ++ fmt ++ "\n", .{ c.name, t.line, t.s } ++ args);
        return error.ShaderCompile;
    }

    // ---------------------------------------------------------------- lexing
    /// Expands `#rep` blocks. `v` is a single letter, so `x$k_$j` is unambiguous.
    fn expand(c: *Compiler, lines: []const []const u8, defs: []const Def, out: *std.ArrayList(u8)) Error!void {
        var i: usize = 0;
        while (i < lines.len) : (i += 1) {
            const line = std.mem.trim(u8, lines[i], " \t\r");
            if (!std.mem.startsWith(u8, line, "#rep ")) {
                try out.appendSlice(c.a, line);
                try out.append(c.a, '\n');
                continue;
            }
            var w = std.mem.tokenizeAny(u8, line[5..], " \t");
            const v = w.next() orelse return error.ShaderCompile;
            const n = numOf(w.next() orelse return error.ShaderCompile, defs) orelse {
                std.debug.print("sl: {s}: bad repeat count in '{s}'\n", .{ c.name, line });
                return error.ShaderCompile;
            };
            var depth: usize = 1;
            var j = i + 1;
            while (j < lines.len) : (j += 1) {
                const l = std.mem.trim(u8, lines[j], " \t\r");
                if (std.mem.startsWith(u8, l, "#rep ")) depth += 1;
                if (std.mem.eql(u8, l, "#end")) {
                    depth -= 1;
                    if (depth == 0) break;
                }
            }
            if (depth != 0) return error.ShaderCompile;
            const needle = [2]u8{ '$', v[0] };
            for (0..@intCast(n)) |k| {
                const num = try std.fmt.allocPrint(c.a, "{d}", .{k});
                const body = try c.a.alloc([]const u8, j - i - 1);
                for (body, lines[i + 1 .. j]) |*b, l| b.* = try std.mem.replaceOwned(u8, c.a, l, &needle, num);
                try c.expand(body, defs, out);
            }
            i = j;
        }
    }

    fn lex(c: *Compiler, raw_src: []const u8, defs: []const Def) Error!void {
        var in_lines: std.ArrayList([]const u8) = .empty;
        var split = std.mem.splitScalar(u8, raw_src, '\n');
        while (split.next()) |l| try in_lines.append(c.a, l);
        var text: std.ArrayList(u8) = .empty;
        try c.expand(in_lines.items, defs, &text);
        const src = text.items;
        var skip: [16]bool = @splat(false);
        var depth: usize = 0;
        var line_no: u32 = 0;
        var it = std.mem.splitScalar(u8, src, '\n');
        while (it.next()) |raw| {
            line_no += 1;
            const cut = std.mem.indexOf(u8, raw, "//") orelse raw.len;
            const line = std.mem.trim(u8, raw[0..cut], " \t\r");
            if (line.len == 0) continue;
            if (line[0] == '#') {
                var w = std.mem.tokenizeAny(u8, line, " \t");
                const d = w.next().?;
                if (std.mem.eql(u8, d, "#if")) {
                    const on = evalIf(&w, defs) orelse {
                        std.debug.print("sl: {s}:{d}: bad #if\n", .{ c.name, line_no });
                        return error.ShaderCompile;
                    };
                    depth += 1;
                    skip[depth] = skip[depth - 1] or !on;
                } else if (std.mem.eql(u8, d, "#else")) {
                    skip[depth] = skip[depth - 1] or !skip[depth];
                } else if (std.mem.eql(u8, d, "#endif")) {
                    depth -= 1;
                } else return error.ShaderCompile;
                continue;
            }
            if (!skip[depth]) try c.lexLine(line, line_no, defs, 0);
        }
        try c.toks.append(c.a, .{ .k = .eof, .s = "<eof>", .line = line_no });
    }

    fn evalIf(w: anytype, defs: []const Def) ?bool {
        const lhs = numOf(w.next() orelse return null, defs) orelse return null;
        const op = w.next() orelse return lhs != 0;
        const rhs = numOf(w.next() orelse return null, defs) orelse return null;
        if (std.mem.eql(u8, op, "==")) return lhs == rhs;
        if (std.mem.eql(u8, op, "!=")) return lhs != rhs;
        if (std.mem.eql(u8, op, ">")) return lhs > rhs;
        if (std.mem.eql(u8, op, "<")) return lhs < rhs;
        return null;
    }

    fn numOf(s: []const u8, defs: []const Def) ?i64 {
        for (defs) |d| if (std.mem.eql(u8, d[0], s)) return std.fmt.parseInt(i64, d[1], 0) catch null;
        return std.fmt.parseInt(i64, s, 0) catch null;
    }

    fn lexLine(c: *Compiler, line: []const u8, ln: u32, defs: []const Def, rec: u32) Error!void {
        if (rec > 8) return error.ShaderCompile;
        var i: usize = 0;
        while (i < line.len) {
            const ch = line[i];
            if (ch == ' ' or ch == '\t') {
                i += 1;
            } else if (std.ascii.isAlphabetic(ch) or ch == '_') {
                const s = i;
                while (i < line.len and (std.ascii.isAlphanumeric(line[i]) or line[i] == '_')) i += 1;
                const word = line[s..i];
                const repl: ?[]const u8 = for (defs) |d| {
                    if (std.mem.eql(u8, d[0], word)) break d[1];
                } else null;
                if (repl) |r| try c.lexLine(r, ln, defs, rec + 1) else try c.toks.append(c.a, .{ .k = .ident, .s = word, .line = ln });
            } else if (std.ascii.isDigit(ch) or (ch == '.' and i + 1 < line.len and std.ascii.isDigit(line[i + 1]))) {
                const s = i;
                var is_f = false;
                const hex = ch == '0' and i + 1 < line.len and (line[i + 1] == 'x' or line[i + 1] == 'X');
                if (hex) i += 2;
                while (i < line.len) : (i += 1) {
                    const d = line[i];
                    if (hex and std.ascii.isHex(d)) continue;
                    if (std.ascii.isDigit(d)) continue;
                    if (!hex and d == '.') {
                        is_f = true;
                        continue;
                    }
                    if (!hex and (d == 'e' or d == 'E')) {
                        is_f = true;
                        if (i + 1 < line.len and (line[i + 1] == '-' or line[i + 1] == '+')) i += 1;
                        continue;
                    }
                    break;
                }
                try c.toks.append(c.a, .{ .k = if (is_f) .float else .int, .s = line[s..i], .line = ln });
                if (i < line.len and line[i] == 'u') i += 1;
            } else {
                const rest = line[i..];
                const n: usize = blk: {
                    for (puncts3) |q| if (std.mem.startsWith(u8, rest, q)) break :blk 3;
                    for (puncts2) |q| if (std.mem.startsWith(u8, rest, q)) break :blk 2;
                    break :blk 1;
                };
                try c.toks.append(c.a, .{ .k = .punct, .s = rest[0..n], .line = ln });
                i += n;
            }
        }
    }

    fn peek(c: *Compiler) []const u8 {
        return c.toks.items[c.p].s;
    }
    fn is(c: *Compiler, s: []const u8) bool {
        const t = c.toks.items[c.p];
        return t.k != .eof and std.mem.eql(u8, t.s, s);
    }
    fn accept(c: *Compiler, s: []const u8) bool {
        if (!c.is(s)) return false;
        c.p += 1;
        return true;
    }
    fn expect(c: *Compiler, s: []const u8) Error!void {
        if (!c.accept(s)) return c.fail("expected '{s}'", .{s});
    }
    fn ident(c: *Compiler) Error![]const u8 {
        const t = c.toks.items[c.p];
        if (t.k != .ident) return c.fail("expected identifier", .{});
        c.p += 1;
        return t.s;
    }

    // ------------------------------------------------------------- emission
    fn fresh(c: *Compiler) Id {
        defer c.next += 1;
        return c.next;
    }
    fn put(c: *Compiler, list: *std.ArrayList(u32), op: u16, ops: []const u32) Error!void {
        try list.append(c.a, (@as(u32, @intCast(1 + ops.len)) << 16) | op);
        try list.appendSlice(c.a, ops);
    }
    fn ins(c: *Compiler, op: u16, ops: []const u32) Error!void {
        try c.put(&c.body, op, ops);
    }
    /// Emits a body instruction `op type result args...`.
    fn res(c: *Compiler, op: u16, ty: Ty, args: []const u32) Error!V {
        const id = c.fresh();
        const t = try c.typeId(ty);
        try c.body.append(c.a, (@as(u32, @intCast(3 + args.len)) << 16) | op);
        try c.body.appendSlice(c.a, &.{ t, id });
        try c.body.appendSlice(c.a, args);
        // NoContraction; only negations, sums, differences, products, quotients and dot products may be fused.
        if (c.exact) switch (op) {
            127, 129, 131, 133, 136, 148 => try c.put(&c.decs, 71, &.{ id, 42 }),
            else => {},
        };
        return .{ .id = id, .ty = ty };
    }
    fn cached(c: *Compiler, comptime fmt: []const u8, args: anytype) Error!struct { gop: *Id, new: bool } {
        const key = try std.fmt.allocPrint(c.a, fmt, args);
        const g = try c.cache.getOrPut(c.a, key);
        return .{ .gop = g.value_ptr, .new = !g.found_existing };
    }
    fn typeId(c: *Compiler, ty: Ty) Error!Id {
        const e = try c.cached("t{d}.{d}", .{ @backingInt(ty.b), ty.n });
        if (!e.new) return e.gop.*;
        if (ty.n > 1) {
            const s = try c.typeId(ty.scalar());
            const id = c.fresh();
            try c.put(&c.types, 23, &.{ id, s, ty.n });
            (try c.cached("t{d}.{d}", .{ @backingInt(ty.b), ty.n })).gop.* = id;
            return id;
        }
        const id = c.fresh();
        e.gop.* = id;
        switch (ty.b) {
            .void => try c.put(&c.types, 19, &.{id}),
            .bool => try c.put(&c.types, 20, &.{id}),
            .int => try c.put(&c.types, 21, &.{ id, 32, 1 }),
            .uint => try c.put(&c.types, 21, &.{ id, 32, 0 }),
            .float => try c.put(&c.types, 22, &.{ id, 32 }),
            .half => {
                c.halves = true;
                try c.put(&c.types, 22, &.{ id, 16 });
            },
            .mat_a, .mat_b, .mat_c => {
                c.matrices = true;
                const elem = try c.typeId(.{ .b = if (ty.b == .mat_c) .float else .half });
                const size = try c.cu(16);
                const use = try c.cu(@backingInt(ty.b) - @backingInt(Base.mat_a));
                // The parts must be declared first.
                const real = c.fresh();
                try c.put(&c.types, 4456, &.{ real, elem, try c.cu(3), size, size, use });
                (try c.cached("t{d}.{d}", .{ @backingInt(ty.b), ty.n })).gop.* = real;
                return real;
            },
        }
        return id;
    }
    fn ptrTy(c: *Compiler, sc: Sc, pointee: Id) Error!Id {
        const e = try c.cached("p{d}.{d}", .{ @backingInt(sc), pointee });
        if (e.new) {
            e.gop.* = c.fresh();
            try c.put(&c.types, 32, &.{ e.gop.*, @backingInt(sc), pointee });
        }
        return e.gop.*;
    }
    fn arrTy(c: *Compiler, elem: Id, len: u32) Error!Id {
        const n = try c.constBits(.uint, len);
        const e = try c.cached("a{d}.{d}", .{ elem, len });
        if (e.new) {
            e.gop.* = c.fresh();
            try c.put(&c.types, 28, &.{ e.gop.*, elem, n });
        }
        return e.gop.*;
    }
    fn constBits(c: *Compiler, b: Base, bits: u32) Error!Id {
        const t = try c.typeId(.{ .b = b });
        const e = try c.cached("c{d}.{d}", .{ @backingInt(b), bits });
        if (e.new) {
            e.gop.* = c.fresh();
            if (b == .bool)
                try c.put(&c.types, if (bits != 0) 41 else 42, &.{ t, e.gop.* })
            else
                try c.put(&c.types, 43, &.{ t, e.gop.*, bits });
        }
        return e.gop.*;
    }
    fn cu(c: *Compiler, v: u32) Error!Id {
        return c.constBits(.uint, v);
    }
    fn litV(n: i64) V {
        return .{ .lit = n, .ty = .{ .b = .int } };
    }
    fn litAs(c: *Compiler, n: i64, b: Base) Error!V {
        const bits: u32 = switch (b) {
            .int, .uint => @truncate(@as(u64, @bitCast(n))),
            .float => @bitCast(@as(f32, @floatFromInt(n))),
            .half => @as(u16, @bitCast(@as(f16, @floatFromInt(n)))),
            else => return c.fail("integer literal in bool/void context", .{}),
        };
        return .{ .id = try c.constBits(b, bits), .ty = .{ .b = b } };
    }
    /// Gives an untyped integer literal a concrete type.
    fn mat(c: *Compiler, v: V) Error!V {
        if (v.lit) |n| return c.litAs(n, if (n < 0) .int else .uint);
        return v;
    }
    fn splat(c: *Compiler, v: V, n: u8) Error!V {
        if (v.ty.n == n) return v;
        const ids: [4]u32 = @splat(v.id);
        return c.res(80, .{ .b = v.ty.b, .n = n }, ids[0..n]);
    }
    fn coerce(c: *Compiler, v0: V, ty: Ty) Error!V {
        var v = v0;
        if (v.lit) |n| v = try c.litAs(n, ty.b);
        if (v.ty.b != ty.b) {
            if ((v.ty.b == .int and ty.b == .uint) or (v.ty.b == .uint and ty.b == .int))
                v = try c.res(124, .{ .b = ty.b, .n = v.ty.n }, &.{v.id})
            else
                return c.fail("cannot convert {s}{d} to {s}{d}", .{ @tagName(v.ty.b), v.ty.n, @tagName(ty.b), ty.n });
        }
        if (v.ty.n == 1 and ty.n > 1) return c.splat(v, ty.n);
        if (v.ty.n != ty.n) return c.fail("vector size mismatch {d} vs {d}", .{ v.ty.n, ty.n });
        return v;
    }
    fn load(c: *Compiler, r: Ref) Error!V {
        return switch (r) {
            .val => |v| v,
            .ptr => |q| c.res(61, q.ty, &.{q.id}),
            .arr => c.fail("array used as value", .{}),
        };
    }
    fn label(c: *Compiler, id: Id) Error!void {
        try c.ins(248, &.{id});
        c.terminated = false;
    }
    fn br(c: *Compiler, id: Id) Error!void {
        if (!c.terminated) try c.ins(249, &.{id});
        c.terminated = true;
    }

    // ---------------------------------------------------------- expressions
    fn parseTy(s: []const u8) ?Ty {
        const map = .{
            .{ "void", Ty{} },
            .{ "bool", Ty{ .b = .bool } },
            .{ "int", Ty{ .b = .int } },
            .{ "uint", Ty{ .b = .uint } },
            .{ "float", Ty{ .b = .float } },
            .{ "half", Ty{ .b = .half } },
            .{ "mat_a", Ty{ .b = .mat_a } },
            .{ "mat_b", Ty{ .b = .mat_b } },
            .{ "mat_c", Ty{ .b = .mat_c } },
        };
        inline for (map) |m| if (std.mem.eql(u8, s, m[0])) return m[1];
        const pre = .{ .{ "vec", Base.float }, .{ "uvec", Base.uint }, .{ "ivec", Base.int }, .{ "bvec", Base.bool }, .{ "hvec", Base.half } };
        inline for (pre) |m| {
            if (s.len == m[0].len + 1 and std.mem.startsWith(u8, s, m[0]) and s[s.len - 1] >= '2' and s[s.len - 1] <= '4')
                return .{ .b = m[1], .n = s[s.len - 1] - '0' };
        }
        return null;
    }

    fn expr(c: *Compiler) Error!V {
        const cond = try c.bin(0);
        if (!c.accept("?")) return cond;
        const x = try c.expr();
        try c.expect(":");
        const y = try c.expr();
        const xy = try c.unify(x, y);
        return c.res(169, xy[0].ty, &.{ cond.id, xy[0].id, xy[1].id });
    }

    fn unify(c: *Compiler, x: V, y: V) Error![2]V {
        const b: Base = if (x.lit != null and y.lit != null)
            (if (x.lit.? < 0 or y.lit.? < 0) .int else .uint)
        else if (x.lit != null) y.ty.b else if (y.lit != null) x.ty.b else if (x.ty.b != y.ty.b and (x.ty.b == .uint or y.ty.b == .uint)) .uint else x.ty.b;
        const n = @max(x.ty.n, y.ty.n);
        return .{ try c.coerce(x, .{ .b = b, .n = n }), try c.coerce(y, .{ .b = b, .n = n }) };
    }

    const levels = [_][]const []const u8{
        &.{"||"}, &.{"&&"}, &.{"|"}, &.{"^"}, &.{"&"}, &.{ "==", "!=" }, &.{ "<", ">", "<=", ">=" }, &.{ "<<", ">>" }, &.{ "+", "-" }, &.{ "*", "/", "%" },
    };

    fn bin(c: *Compiler, lvl: usize) Error!V {
        if (lvl == levels.len) return c.unary();
        var l = try c.bin(lvl + 1);
        while (true) {
            const op: []const u8 = for (levels[lvl]) |o| {
                if (c.toks.items[c.p].k == .punct and c.is(o)) break o;
            } else return l;
            c.p += 1;
            const r = try c.bin(lvl + 1);
            l = try c.binary(op, l, r);
        }
    }

    fn binary(c: *Compiler, op: []const u8, l: V, r: V) Error!V {
        if (l.lit != null and r.lit != null) {
            const x = l.lit.?;
            const y = r.lit.?;
            const eql = std.mem.eql;
            const v: ?i64 = if (eql(u8, op, "+")) x + y else if (eql(u8, op, "-")) x - y else if (eql(u8, op, "*")) x * y else if (eql(u8, op, "/")) @divTrunc(x, y) else if (eql(u8, op, "%")) @rem(x, y) else if (eql(u8, op, "<<")) x << @intCast(y) else if (eql(u8, op, ">>")) x >> @intCast(y) else if (eql(u8, op, "|")) x | y else if (eql(u8, op, "&")) x & y else null;
            if (v) |n| return litV(n);
        }
        const xy = try c.unify(l, r);
        const b = xy[0].ty.b;
        const n = xy[0].ty.n;
        const T = struct { []const u8, u16, u16, u16, u16, bool }; // op, float, uint, int, bool, is-comparison
        const table = [_]T{
            .{ "+", 129, 128, 128, 0, false },   .{ "-", 131, 130, 130, 0, false },   .{ "*", 133, 132, 132, 0, false },
            .{ "/", 136, 134, 135, 0, false },   .{ "%", 140, 137, 138, 0, false },   .{ "<<", 0, 196, 196, 0, false },
            .{ ">>", 0, 194, 195, 0, false },    .{ "|", 0, 197, 197, 0, false },     .{ "&", 0, 199, 199, 0, false },
            .{ "^", 0, 198, 198, 0, false },     .{ "||", 0, 0, 0, 166, false },      .{ "&&", 0, 0, 0, 167, false },
            .{ "==", 180, 170, 170, 164, true }, .{ "!=", 183, 171, 171, 165, true }, .{ "<", 184, 176, 177, 0, true },
            .{ ">", 186, 172, 173, 0, true },    .{ "<=", 188, 178, 179, 0, true },   .{ ">=", 190, 174, 175, 0, true },
        };
        for (table) |t| if (std.mem.eql(u8, t[0], op)) {
            const code = switch (b) {
                .float, .half => t[1],
                .uint => t[2],
                .int => t[3],
                .bool => t[4],
                else => 0,
            };
            if (code == 0) return c.fail("operator {s} not defined for {s}", .{ op, @tagName(b) });
            return c.res(code, .{ .b = if (t[5]) .bool else b, .n = n }, &.{ xy[0].id, xy[1].id });
        };
        return c.fail("unknown operator {s}", .{op});
    }

    fn unary(c: *Compiler) Error!V {
        if (c.accept("-")) {
            const v = try c.unary();
            if (v.lit) |n| return litV(-n);
            return c.res(if (v.ty.b == .float or v.ty.b == .half) 127 else 126, v.ty, &.{v.id});
        }
        if (c.accept("!")) {
            const v = try c.unary();
            return c.res(168, v.ty, &.{v.id});
        }
        if (c.accept("~")) {
            const v = try c.mat(try c.unary());
            return c.res(200, v.ty, &.{v.id});
        }
        return c.load(try c.postfix());
    }

    fn swz(ch: u8) ?u32 {
        return switch (ch) {
            'x', 'r' => 0,
            'y', 'g' => 1,
            'z', 'b' => 2,
            'w', 'a' => 3,
            else => null,
        };
    }

    fn postfix(c: *Compiler) Error!Ref {
        var r = try c.primary();
        while (true) {
            if (c.accept("[")) {
                const idx = try c.mat(try c.expr());
                try c.expect("]");
                switch (r) {
                    .arr => |a| {
                        const pt = try c.ptrTy(a.sc, try c.typeId(a.elem));
                        const id = c.fresh();
                        if (a.sc == .ssbo)
                            try c.ins(65, &.{ pt, id, a.id, try c.cu(0), idx.id })
                        else
                            try c.ins(65, &.{ pt, id, a.id, idx.id });
                        r = .{ .ptr = .{ .id = id, .ty = a.elem, .sc = a.sc } };
                    },
                    .ptr => |q| {
                        const pt = try c.ptrTy(q.sc, try c.typeId(q.ty.scalar()));
                        const id = c.fresh();
                        try c.ins(65, &.{ pt, id, q.id, idx.id });
                        r = .{ .ptr = .{ .id = id, .ty = q.ty.scalar(), .sc = q.sc } };
                    },
                    .val => |v| r = .{ .val = try c.res(77, v.ty.scalar(), &.{ v.id, idx.id }) },
                }
            } else if (c.accept(".")) {
                const f = try c.ident();
                if (f.len == 1) {
                    const k = swz(f[0]) orelse return c.fail("bad swizzle", .{});
                    switch (r) {
                        .ptr => |q| {
                            const pt = try c.ptrTy(q.sc, try c.typeId(q.ty.scalar()));
                            const id = c.fresh();
                            try c.ins(65, &.{ pt, id, q.id, try c.cu(k) });
                            r = .{ .ptr = .{ .id = id, .ty = q.ty.scalar(), .sc = q.sc } };
                        },
                        else => {
                            const v = try c.load(r);
                            r = .{ .val = try c.res(81, v.ty.scalar(), &.{ v.id, k }) };
                        },
                    }
                } else {
                    const v = try c.load(r);
                    var ops: [6]u32 = .{ v.id, v.id, 0, 0, 0, 0 };
                    for (f, 0..) |ch, i| ops[2 + i] = swz(ch) orelse return c.fail("bad swizzle", .{});
                    r = .{ .val = try c.res(79, .{ .b = v.ty.b, .n = @intCast(f.len) }, ops[0 .. 2 + f.len]) };
                }
            } else return r;
        }
    }

    fn find(c: *Compiler, name: []const u8) ?Sym {
        var i = c.syms.items.len;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, c.syms.items[i].name, name)) return c.syms.items[i].sym;
        }
        return null;
    }

    fn builtinVar(c: *Compiler, name: []const u8) Error!?V {
        const B = struct { []const u8, u32, u8 };
        const list = [_]B{ .{ "num_wg", 24, 3 }, .{ "wid", 26, 3 }, .{ "lid", 27, 3 }, .{ "gid", 28, 3 }, .{ "lidx", 29, 1 }, .{ "sg_size", 36, 1 }, .{ "num_sg", 38, 1 }, .{ "sg_id", 40, 1 }, .{ "sg_lid", 41, 1 } };
        for (list) |b| if (std.mem.eql(u8, b[0], name)) {
            const ty: Ty = .{ .b = .uint, .n = b[2] };
            const pt = try c.ptrTy(.input, try c.typeId(ty));
            const e = try c.cached("b{d}", .{b[1]});
            if (e.new) {
                e.gop.* = c.fresh();
                try c.put(&c.types, 59, &.{ pt, e.gop.*, @backingInt(Sc.input) });
                try c.put(&c.decs, 71, &.{ e.gop.*, 11, b[1] });
                try c.ifaces.append(c.a, e.gop.*);
            }
            return try c.res(61, ty, &.{e.gop.*});
        };
        return null;
    }

    fn primary(c: *Compiler) Error!Ref {
        const t = c.toks.items[c.p];
        switch (t.k) {
            .int => {
                c.p += 1;
                return .{ .val = litV(std.fmt.parseInt(i64, t.s, 0) catch return c.fail("bad integer", .{})) };
            },
            .float => {
                c.p += 1;
                const f = std.fmt.parseFloat(f32, t.s) catch return c.fail("bad float", .{});
                return .{ .val = .{ .id = try c.constBits(.float, @bitCast(f)), .ty = .{ .b = .float } } };
            },
            .punct => {
                if (c.accept("(")) {
                    const v = try c.expr();
                    try c.expect(")");
                    return .{ .val = v };
                }
                return c.fail("unexpected token", .{});
            },
            .eof => return c.fail("unexpected end of file", .{}),
            .ident => {},
        }
        c.p += 1;
        if (c.is("(")) return .{ .val = try c.call(t.s) };
        if (std.mem.eql(u8, t.s, "true") or std.mem.eql(u8, t.s, "false"))
            return .{ .val = .{ .id = try c.constBits(.bool, @intFromBool(t.s[0] == 't')), .ty = .{ .b = .bool } } };
        if (c.find(t.s)) |s| switch (s) {
            .val => |v| return .{ .val = v },
            .ptr => |q| return .{ .ptr = q },
            .arr => |a| return .{ .arr = a },
            .push => |m| {
                const pt = try c.ptrTy(.push, try c.typeId(m.ty));
                const id = c.fresh();
                try c.ins(65, &.{ pt, id, c.push_id, try c.cu(m.idx) });
                return .{ .ptr = .{ .id = id, .ty = m.ty, .sc = .push } };
            },
            .func => return c.fail("function used as value", .{}),
        };
        if (try c.builtinVar(t.s)) |v| return .{ .val = v };
        c.p -= 1;
        return c.fail("unknown identifier", .{});
    }

    fn convert(c: *Compiler, v0: V, b: Base) Error!V {
        if (v0.lit) |n| return c.litAs(n, b);
        const v = v0;
        if (v.ty.b == b) return v;
        const to: Ty = .{ .b = b, .n = v.ty.n };
        if (v.ty.b == .bool) {
            const one = try c.splat(try c.litAs(1, b), v.ty.n);
            const zero = try c.splat(try c.litAs(0, b), v.ty.n);
            return c.res(169, to, &.{ v.id, one.id, zero.id });
        }
        const real = b == .float or b == .half;
        const was_real = v.ty.b == .float or v.ty.b == .half;
        const op: u16 = if (real and was_real) 115 else if (real) (if (v.ty.b == .int) 111 else 112) else if (was_real) (if (b == .int) 110 else 109) else 124;
        return c.res(op, to, &.{v.id});
    }

    fn ext(c: *Compiler, ty: Ty, code: u32, args: []const V) Error!V {
        var ops: [5]u32 = undefined;
        ops[0] = c.glsl;
        ops[1] = code;
        for (args, 0..) |x, i| ops[2 + i] = x.id;
        return c.res(12, ty, ops[0 .. 2 + args.len]);
    }

    fn call(c: *Compiler, name: []const u8) Error!V {
        try c.expect("(");
        const eq = struct {
            fn f(a: []const u8, b: []const u8) bool {
                return std.mem.eql(u8, a, b);
            }
        }.f;

        // Atomics take an l-value first argument.
        if (std.mem.startsWith(u8, name, "atomic")) {
            const r = try c.postfix();
            const q = switch (r) {
                .ptr => |q| q,
                else => return c.fail("atomic needs an l-value", .{}),
            };
            const scope = try c.cu(if (q.sc == .ssbo) 1 else 2);
            const mem: u32 = if (q.sc == .ssbo) 0x40 else 0x100;
            if (eq(name, "atomicLoad")) {
                try c.expect(")");
                return c.res(227, q.ty, &.{ q.id, scope, try c.cu(mem | 2) });
            }
            try c.expect(",");
            const v = try c.coerce(try c.expr(), q.ty);
            try c.expect(")");
            if (eq(name, "atomicStore")) {
                try c.ins(228, &.{ q.id, scope, try c.cu(mem | 4), v.id });
                return .{};
            }
            const op: u16 = if (eq(name, "atomicAdd")) 234 else if (eq(name, "atomicMax")) 239 else if (eq(name, "atomicOr")) 241 else return c.fail("unknown atomic {s}", .{name});
            return c.res(op, q.ty, &.{ q.id, scope, try c.cu(mem | 8), v.id });
        }

        const is_store = eq(name, "storeC");
        if (is_store or eq(name, "loadA") or eq(name, "loadB")) {
            const q = switch (try c.postfix()) {
                .ptr => |q| q,
                else => return c.fail("{s} needs an array element", .{name}),
            };
            try c.expect(",");
            const stride = try c.coerce(try c.expr(), .{ .b = .uint });
            const by_rows = try c.cu(@intFromBool(!eq(name, "loadA")));
            const v = if (is_store) blk: {
                try c.expect(",");
                const v = try c.coerce(try c.expr(), .{ .b = .mat_c });
                try c.ins(4458, &.{ q.id, v.id, by_rows, stride.id });
                break :blk V{};
            } else try c.res(4457, .{ .b = if (eq(name, "loadA")) .mat_a else .mat_b }, &.{ q.id, by_rows, stride.id });
            try c.expect(")");
            return v;
        }

        var args: [16]V = undefined;
        var n: usize = 0;
        if (!c.is(")")) while (true) {
            args[n] = try c.expr();
            n += 1;
            if (!c.accept(",")) break;
        };
        try c.expect(")");
        const u32t: Ty = .{ .b = .uint };

        if (c.find(name)) |s| switch (s) {
            .func => |f| {
                if (f.params.len != n) return c.fail("wrong argument count for {s}", .{name});
                var ops: [17]u32 = undefined;
                ops[0] = f.id;
                for (f.params, 0..) |pt, i| ops[1 + i] = (try c.coerce(args[i], pt)).id;
                return c.res(57, f.ret, ops[0 .. 1 + n]);
            },
            else => return c.fail("{s} is not a function", .{name}),
        };

        if (parseTy(name)) |ty| {
            if (n == 1) {
                const v = try c.convert(args[0], ty.b);
                if (v.ty.n == ty.n) return v;
                if (v.ty.n == 1) return c.splat(v, ty.n);
                return c.fail("bad constructor", .{});
            }
            var ids: [16]u32 = undefined;
            for (args[0..n], 0..) |x, i| ids[i] = (try c.convert(x, ty.b)).id;
            return c.res(80, ty, ids[0..n]);
        }
        if (eq(name, "matZero")) {
            const ty: Ty = .{ .b = .mat_c };
            const t = try c.typeId(ty);
            const e = try c.cached("null{d}", .{t});
            if (e.new) {
                e.gop.* = c.fresh();
                try c.put(&c.types, 46, &.{ t, e.gop.* });
            }
            return .{ .id = e.gop.*, .ty = ty };
        }
        if (eq(name, "matMulAdd")) {
            if (n != 3 or args[0].ty.b != .mat_a or args[1].ty.b != .mat_b or args[2].ty.b != .mat_c) return c.fail("matMulAdd needs (mat_a, mat_b, mat_c)", .{});
            return c.res(4459, args[2].ty, &.{ args[0].id, args[1].id, args[2].id });
        }
        if (eq(name, "barrier")) {
            const wg = try c.cu(2);
            try c.ins(224, &.{ wg, wg, try c.cu(0x108) });
            return .{};
        }
        if (eq(name, "subgroupBarrier")) { // the same for shared memory within a subgroup
            const sg = try c.cu(3);
            try c.ins(224, &.{ sg, sg, try c.cu(0x108) });
            return .{};
        }
        if (eq(name, "memoryBarrierBuffer")) {
            try c.ins(225, &.{ try c.cu(1), try c.cu(0x48) });
            return .{};
        }
        for (args[0..n]) |*x| x.* = if (x.lit != null and n == 1) try c.mat(x.*) else x.*;

        // Unify arguments of the generic n-ary functions.
        const Gen = struct { []const u8, u32, u32, u32, u8 };
        const gens = [_]Gen{ .{ "min", 37, 38, 39, 2 }, .{ "max", 40, 41, 42, 2 }, .{ "clamp", 43, 44, 45, 3 }, .{ "mix", 46, 0, 0, 3 }, .{ "fma", 50, 0, 0, 3 }, .{ "pow", 26, 0, 0, 2 }, .{ "abs", 4, 0, 5, 1 }, .{ "sign", 6, 0, 7, 1 } };
        for (gens) |g| if (eq(g[0], name)) {
            if (n != g[4]) return c.fail("wrong argument count for {s}", .{name});
            var acc = args[0];
            for (args[1..n]) |x| acc = (try c.unify(acc, x))[0];
            for (args[0..n]) |*x| x.* = try c.coerce(x.*, acc.ty);
            const code = switch (acc.ty.b) {
                .float, .half => g[1],
                .uint => g[2],
                .int => g[3],
                else => 0,
            };
            if (code == 0) return c.fail("{s} not defined for {s}", .{ name, @tagName(acc.ty.b) });
            return c.ext(acc.ty, code, args[0..n]);
        };
        const un = [_]struct { []const u8, u32 }{ .{ "floor", 8 }, .{ "fract", 10 }, .{ "sin", 13 }, .{ "cos", 14 }, .{ "tanh", 21 }, .{ "exp", 27 }, .{ "log", 28 }, .{ "sqrt", 31 }, .{ "inversesqrt", 32 } };
        for (un) |u| if (eq(u[0], name)) return c.ext(args[0].ty, u[1], args[0..1]);

        if (eq(name, "packHalf2x16")) return c.ext(u32t, 58, args[0..1]);
        if (eq(name, "unpackHalf2x16")) return c.ext(.{ .b = .float, .n = 2 }, 62, args[0..1]);
        if (eq(name, "unpackSnorm4x8")) return c.ext(.{ .b = .float, .n = 4 }, 63, args[0..1]);
        if (eq(name, "unpackUnorm4x8")) return c.ext(.{ .b = .float, .n = 4 }, 64, args[0..1]);
        if (eq(name, "findMSB")) return c.ext(u32t, 75, args[0..1]);
        if (eq(name, "floatBitsToUint")) return c.res(124, .{ .b = .uint, .n = args[0].ty.n }, &.{args[0].id});
        if (eq(name, "uintBitsToFloat")) return c.res(124, .{ .b = .float, .n = args[0].ty.n }, &.{args[0].id});
        if (eq(name, "bitCount")) return c.res(205, args[0].ty, &.{args[0].id});
        if (eq(name, "dot")) return c.res(148, args[0].ty.scalar(), &.{ args[0].id, args[1].id });
        if (eq(name, "isinf")) return c.res(157, .{ .b = .bool, .n = args[0].ty.n }, &.{args[0].id});
        if (eq(name, "isnan")) return c.res(156, .{ .b = .bool, .n = args[0].ty.n }, &.{args[0].id});
        if (eq(name, "bitfieldExtract")) {
            const off = try c.coerce(args[1], u32t);
            const cnt = try c.coerce(args[2], u32t);
            return c.res(if (args[0].ty.b == .int) 202 else 203, args[0].ty, &.{ args[0].id, off.id, cnt.id });
        }
        if (eq(name, "subgroupClusteredAdd2") or eq(name, "subgroupClusteredAdd8")) {
            const v = try c.mat(args[0]);
            c.clustered = true;
            return c.res(if (v.ty.b == .float) 350 else 349, v.ty, &.{ try c.cu(3), 3, v.id, try c.cu(name[name.len - 1] - '0') });
        }
        const sg = [_]struct { []const u8, u16, u16, u16, u32 }{ .{ "subgroupAdd", 350, 349, 349, 0 }, .{ "subgroupMax", 358, 357, 356, 0 }, .{ "subgroupMin", 355, 354, 353, 0 }, .{ "subgroupExclusiveAdd", 350, 349, 349, 2 } };
        for (sg) |g| if (eq(g[0], name)) {
            const v = try c.mat(args[0]);
            return c.res(switch (v.ty.b) {
                .float => g[1],
                .uint => g[2],
                else => g[3],
            }, v.ty, &.{ try c.cu(3), g[4], v.id });
        };
        return c.fail("unknown function {s}", .{name});
    }

    // ----------------------------------------------------------- statements
    fn block(c: *Compiler) Error!void {
        const mark = c.syms.items.len;
        while (!c.accept("}")) try c.stmt();
        c.syms.shrinkRetainingCapacity(mark);
    }

    fn constInt(c: *Compiler) Error!u32 {
        const v = try c.expr();
        return @intCast(v.lit orelse return c.fail("expected integer constant", .{}));
    }

    fn declare(c: *Compiler, is_const: bool) Error!void {
        const ty = parseTy(try c.ident()) orelse return c.fail("expected type", .{});
        while (true) {
            const name = try c.ident();
            if (c.accept("[")) {
                const len = try c.constInt();
                try c.expect("]");
                const pt = try c.ptrTy(.function, try c.arrTy(try c.typeId(ty), len));
                const id = c.fresh();
                try c.put(&c.locals, 59, &.{ pt, id, @backingInt(Sc.function) });
                try c.syms.append(c.a, .{ .name = name, .sym = .{ .arr = .{ .id = id, .elem = ty, .sc = .function } } });
            } else if (is_const) {
                try c.expect("=");
                const v = try c.coerce(try c.expr(), ty);
                try c.syms.append(c.a, .{ .name = name, .sym = .{ .val = v } });
            } else {
                const init: ?V = if (c.accept("=")) try c.coerce(try c.expr(), ty) else null;
                const pt = try c.ptrTy(.function, try c.typeId(ty));
                const id = c.fresh();
                try c.put(&c.locals, 59, &.{ pt, id, @backingInt(Sc.function) });
                if (init) |v| try c.ins(62, &.{ id, v.id });
                try c.syms.append(c.a, .{ .name = name, .sym = .{ .ptr = .{ .id = id, .ty = ty, .sc = .function } } });
            }
            if (!c.accept(",")) break;
        }
    }

    /// Declaration, assignment, increment or bare call, without the trailing `;`.
    fn simple(c: *Compiler) Error!void {
        if (c.accept("exact")) {
            c.exact = true;
            defer c.exact = false;
            return c.simple();
        }
        if (c.accept("const")) return c.declare(true);
        const nx = c.toks.items[c.p + 1];
        if (parseTy(c.peek()) != null and nx.k == .ident) return c.declare(false);
        const lhs = try c.postfix();
        if (c.is(";") or c.is(")")) return;
        const q = switch (lhs) {
            .ptr => |q| q,
            else => return c.fail("not assignable", .{}),
        };
        const op = c.peek();
        c.p += 1;
        const v: V = if (std.mem.eql(u8, op, "=")) try c.expr() else if (std.mem.eql(u8, op, "++") or std.mem.eql(u8, op, "--"))
            try c.binary(op[0..1], try c.load(lhs), litV(1))
        else if (op.len >= 2 and op[op.len - 1] == '=')
            try c.binary(op[0 .. op.len - 1], try c.load(lhs), try c.expr())
        else
            return c.fail("expected assignment", .{});
        try c.ins(62, &.{ q.id, (try c.coerce(v, q.ty)).id });
    }

    fn stmt(c: *Compiler) Error!void {
        if (c.terminated) try c.label(c.fresh()); // unreachable code still needs a block
        if (c.accept("{")) return c.block();
        if (c.accept(";")) return;
        if (c.accept("if")) {
            try c.expect("(");
            const cond = try c.expr();
            try c.expect(")");
            const then = c.fresh();
            const els = c.fresh();
            const merge = c.fresh();
            // The else label is only needed when an else branch exists; look ahead by compiling then first.
            try c.ins(247, &.{ merge, 0 });
            try c.ins(250, &.{ cond.id, then, els });
            try c.label(then);
            try c.stmt();
            try c.br(merge);
            try c.label(els);
            if (c.accept("else")) try c.stmt();
            try c.br(merge);
            try c.label(merge);
            return;
        }
        const unroll = c.accept("unroll");
        const is_for = c.accept("for");
        if (is_for or c.accept("while")) {
            const mark = c.syms.items.len;
            try c.expect("(");
            if (is_for) {
                if (!c.is(";")) try c.simple();
                try c.expect(";");
            }
            const head = c.fresh();
            const test_l = c.fresh();
            const body_l = c.fresh();
            const cont = c.fresh();
            const merge = c.fresh();
            try c.br(head);
            try c.label(head);
            try c.ins(246, &.{ merge, cont, if (unroll) 1 else 0 });
            try c.br(test_l);
            try c.label(test_l);
            if (is_for and c.is(";")) {
                try c.br(body_l);
            } else {
                const cond = try c.expr();
                try c.ins(250, &.{ cond.id, body_l, merge });
            }
            var step_at: usize = 0;
            if (is_for) {
                try c.expect(";");
                step_at = c.p;
                var depth: usize = 0;
                while (depth > 0 or !c.is(")")) : (c.p += 1) {
                    if (c.is("(")) depth += 1;
                    if (c.is(")")) depth -= 1;
                }
            }
            try c.expect(")");
            const saved = .{ c.brk, c.cont };
            c.brk = merge;
            c.cont = cont;
            try c.label(body_l);
            try c.stmt();
            try c.br(cont);
            c.brk = saved[0];
            c.cont = saved[1];
            const after = c.p;
            try c.label(cont);
            if (is_for) {
                c.p = step_at;
                if (!c.is(")")) try c.simple();
                c.p = after;
            }
            try c.br(head);
            try c.label(merge);
            c.syms.shrinkRetainingCapacity(mark);
            return;
        }
        if (c.accept("break")) {
            if (c.brk == 0) return c.fail("break outside loop", .{});
            try c.br(c.brk);
        } else if (c.accept("continue")) {
            if (c.cont == 0) return c.fail("continue outside loop", .{});
            try c.br(c.cont);
        } else if (c.accept("return")) {
            if (c.is(";")) {
                try c.ins(253, &.{});
            } else {
                const v = try c.coerce(try c.expr(), c.ret_ty);
                try c.ins(254, &.{v.id});
            }
            c.terminated = true;
        } else try c.simple();
        try c.expect(";");
    }

    // ------------------------------------------------------------ top level
    fn elemStride(ty: Ty) u32 {
        const size: u32 = if (ty.b == .half) 2 else 4;
        return size * @as(u32, if (ty.n == 3) 4 else ty.n);
    }

    fn bufferDecl(c: *Compiler) Error!void {
        try c.expect("(");
        const binding = try c.constInt();
        try c.expect(")");
        const ro = c.accept("readonly");
        const coh = c.accept("coherent");
        const ty = parseTy(try c.ident()) orelse return c.fail("expected type", .{});
        const name = try c.ident();
        try c.expect("[");
        try c.expect("]");
        try c.expect(";");
        const et = try c.typeId(ty);
        const e = try c.cached("s{d}", .{et});
        if (e.new) {
            const ra = c.fresh();
            try c.put(&c.types, 29, &.{ ra, et });
            try c.put(&c.decs, 71, &.{ ra, 6, elemStride(ty) });
            const st = c.fresh();
            try c.put(&c.types, 30, &.{ st, ra });
            try c.put(&c.decs, 71, &.{ st, 2 });
            try c.put(&c.decs, 72, &.{ st, 0, 35, 0 });
            e.gop.* = st;
        }
        const pt = try c.ptrTy(.ssbo, e.gop.*);
        const id = c.fresh();
        try c.put(&c.types, 59, &.{ pt, id, @backingInt(Sc.ssbo) });
        try c.put(&c.decs, 71, &.{ id, 34, 0 });
        try c.put(&c.decs, 71, &.{ id, 33, binding });
        if (ro) try c.put(&c.decs, 71, &.{ id, 24 });
        if (coh) try c.put(&c.decs, 71, &.{ id, 23 });
        try c.ifaces.append(c.a, id);
        c.n_bindings = @max(c.n_bindings, binding + 1);
        try c.syms.append(c.a, .{ .name = name, .sym = .{ .arr = .{ .id = id, .elem = ty, .sc = .ssbo } } });
    }

    fn pushDecl(c: *Compiler) Error!void {
        try c.expect("{");
        while (!c.accept("}")) {
            const ty = parseTy(try c.ident()) orelse return c.fail("expected type", .{});
            if (ty.n != 1) return c.fail("push members must be scalar", .{});
            while (true) {
                try c.syms.append(c.a, .{ .name = try c.ident(), .sym = .{ .push = .{ .idx = @intCast(c.push_tys.items.len), .ty = ty } } });
                try c.push_tys.append(c.a, ty);
                if (!c.accept(",")) break;
            }
            try c.expect(";");
        }
        _ = c.accept(";");
        const n = c.push_tys.items.len;
        const ops = try c.a.alloc(u32, n + 1);
        for (c.push_tys.items, 0..) |t, i| ops[1 + i] = try c.typeId(t);
        const st = c.fresh();
        ops[0] = st;
        try c.put(&c.types, 30, ops);
        try c.put(&c.decs, 71, &.{ st, 2 });
        for (0..n) |i| try c.put(&c.decs, 72, &.{ st, @intCast(i), 35, @intCast(4 * i) });
        const pt = try c.ptrTy(.push, st);
        c.push_id = c.fresh();
        try c.put(&c.types, 59, &.{ pt, c.push_id, @backingInt(Sc.push) });
        try c.ifaces.append(c.a, c.push_id);
    }

    fn globalDecl(c: *Compiler, sc: Sc) Error!void {
        const ty = parseTy(try c.ident()) orelse return c.fail("expected type", .{});
        const name = try c.ident();
        var t = try c.typeId(ty);
        const is_arr = c.accept("[");
        if (is_arr) {
            t = try c.arrTy(t, try c.constInt());
            try c.expect("]");
        }
        try c.expect(";");
        const pt = try c.ptrTy(sc, t);
        const id = c.fresh();
        try c.put(&c.types, 59, &.{ pt, id, @backingInt(sc) });
        try c.ifaces.append(c.a, id);
        try c.syms.append(c.a, .{ .name = name, .sym = if (is_arr) .{ .arr = .{ .id = id, .elem = ty, .sc = sc } } else .{ .ptr = .{ .id = id, .ty = ty, .sc = sc } } });
    }

    fn function(c: *Compiler) Error!void {
        const ret = parseTy(try c.ident()) orelse return c.fail("expected declaration", .{});
        const name = try c.ident();
        try c.expect("(");
        const is_main = std.mem.eql(u8, name, "main");
        var params: std.ArrayList(Ty) = .empty;
        const mark = c.syms.items.len;
        var param_ins: std.ArrayList(u32) = .empty;
        while (!c.accept(")")) {
            const ty = parseTy(try c.ident()) orelse return c.fail("expected type", .{});
            const id = c.fresh();
            try c.put(&param_ins, 55, &.{ try c.typeId(ty), id });
            try c.syms.append(c.a, .{ .name = try c.ident(), .sym = .{ .val = .{ .id = id, .ty = ty } } });
            try params.append(c.a, ty);
            _ = c.accept(",");
        }
        try c.expect("{");
        const ft_ops = try c.a.alloc(u32, 2 + params.items.len);
        ft_ops[1] = try c.typeId(ret);
        for (params.items, 0..) |t, i| ft_ops[2 + i] = try c.typeId(t);
        const key = try std.fmt.allocPrint(c.a, "f{any}", .{ft_ops[1..]});
        const g = try c.cache.getOrPut(c.a, key);
        if (!g.found_existing) {
            ft_ops[0] = c.fresh();
            g.value_ptr.* = ft_ops[0];
            try c.put(&c.types, 33, ft_ops);
        }
        const fn_ty = g.value_ptr.*;
        const id = if (is_main) c.main_id else c.fresh();
        c.ret_ty = ret;
        c.locals.clearRetainingCapacity();
        c.body.clearRetainingCapacity();
        c.terminated = false;
        try c.block();
        if (!c.terminated) {
            if (ret.b == .void) try c.ins(253, &.{}) else try c.ins(255, &.{});
        }
        try c.put(&c.funcs, 54, &.{ try c.typeId(ret), id, if (is_main) 0 else 1, fn_ty });
        try c.funcs.appendSlice(c.a, param_ins.items);
        try c.put(&c.funcs, 248, &.{c.fresh()});
        try c.funcs.appendSlice(c.a, c.locals.items);
        try c.funcs.appendSlice(c.a, c.body.items);
        try c.put(&c.funcs, 56, &.{});
        c.syms.shrinkRetainingCapacity(mark);
        try c.syms.append(c.a, .{ .name = name, .sym = .{ .func = .{ .id = id, .ret = ret, .params = params.items } } });
    }

    fn str(c: *Compiler, list: *std.ArrayList(u32), s: []const u8) Error!void {
        const words = s.len / 4 + 1;
        for (0..words) |w| {
            var v: u32 = 0;
            for (0..4) |b| {
                const i = w * 4 + b;
                if (i < s.len) v |= @as(u32, s[i]) << @intCast(8 * b);
            }
            try list.append(c.a, v);
        }
    }

    fn run(c: *Compiler, out_gpa: Allocator) Error!Shader {
        c.glsl = c.fresh();
        c.main_id = c.fresh();
        while (c.toks.items[c.p].k != .eof) {
            if (c.accept("local")) {
                var i: usize = 0;
                while (true) : (i += 1) {
                    c.local[i] = try c.constInt();
                    if (!c.accept(",")) break;
                }
                try c.expect(";");
            } else if (c.accept("buffer")) try c.bufferDecl() else if (c.accept("push")) try c.pushDecl() else if (c.accept("shared")) try c.globalDecl(.workgroup) else if (c.accept("private")) try c.globalDecl(.private) else try c.function();
        }
        var o: std.ArrayList(u32) = .empty;
        try o.appendSlice(c.a, &.{ 0x07230203, 0x00010500, 0, 0, 0 });
        for ([_]u32{ 1, 61, 63 }) |cap| try c.put(&o, 17, &.{cap}); // Shader, GroupNonUniform, GroupNonUniformArithmetic
        if (c.clustered) try c.put(&o, 17, &.{67}); // GroupNonUniformClustered
        if (c.halves) for ([_]u32{ 9, 4433 }) |cap| try c.put(&o, 17, &.{cap}); // Float16, StorageBuffer16BitAccess
        if (c.matrices) {
            try c.put(&o, 17, &.{6022}); // CooperativeMatrixKHR
            var e: std.ArrayList(u32) = .empty;
            try c.str(&e, "SPV_KHR_cooperative_matrix");
            try c.put(&o, 10, e.items);
        }
        var w: std.ArrayList(u32) = .empty;
        try w.append(c.a, c.glsl);
        try c.str(&w, "GLSL.std.450");
        try c.put(&o, 11, w.items);
        try c.put(&o, 14, &.{ 0, 1 });
        w.clearRetainingCapacity();
        try w.appendSlice(c.a, &.{ 5, c.main_id });
        try c.str(&w, "main");
        try w.appendSlice(c.a, c.ifaces.items);
        try c.put(&o, 15, w.items);
        try c.put(&o, 16, &.{ c.main_id, 17, c.local[0], c.local[1], c.local[2] });
        try o.appendSlice(c.a, c.decs.items);
        try o.appendSlice(c.a, c.types.items);
        try o.appendSlice(c.a, c.funcs.items);
        o.items[3] = c.next;
        return .{ .words = try out_gpa.dupe(u32, o.items), .bindings = c.n_bindings, .push_bytes = @intCast(4 * c.push_tys.items.len) };
    }
};

pub const Shader = struct {
    words: []u32,
    bindings: u32,
    push_bytes: u32,

    pub fn deinit(self: *Shader, gpa: Allocator) void {
        gpa.free(self.words);
        self.* = undefined;
    }
};

/// Compiles one shader. `name` is only used in diagnostics.
pub fn compile(gpa: Allocator, name: []const u8, src: []const u8, defs: []const Def) Error!Shader {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var c: Compiler = .{ .a = arena.allocator(), .name = name };
    try c.lex(src, defs);
    return c.run(gpa);
}

test "sl marks the operations of exact statements" {
    const gpa = std.testing.allocator;
    const plain = "local 1; buffer(0) float x[]; void main() { x[0] = x[1] * x[2] + x[3]; x[4] = x[1] * x[2]; }";
    const exact = "local 1; buffer(0) float x[]; void main() { exact x[0] = x[1] * x[2] + x[3]; x[4] = x[1] * x[2]; }";
    var marked: [2]usize = @splat(0);
    for ([_][]const u8{ plain, exact }, &marked) |src, *n| {
        var s = try compile(gpa, "exact", src, &.{});
        defer s.deinit(gpa);
        var i: usize = 5;
        while (i < s.words.len) : (i += s.words[i] >> 16) n.* += @intFromBool(s.words[i] == (3 << 16 | 71) and s.words[i + 2] == 42);
    }
    try std.testing.expectEqual([2]usize{ 0, 2 }, marked);
}

test "sl compiles halves and cooperative matrices" {
    const src =
        \\local 64;
        \\buffer(0) readonly half x[];
        \\buffer(1) float y[];
        \\buffer(2) hvec4 z[];
        \\shared half w[256];
        \\void main() {
        \\  w[lidx] = x[lidx] * half(2.0) + half(1);
        \\  subgroupBarrier();
        \\  barrier();
        \\  mat_c c = matZero();
        \\  c = matMulAdd(loadA(w[0], 16), loadB(x[wid.x * 256], 2048), c);
        \\  storeC(y[0], 16, c);
        \\  z[lidx] = hvec4(vec4(z[lidx + 1]) * 0.5);
        \\}
    ;
    var s = try compile(std.testing.allocator, "matrices", src, &.{});
    defer s.deinit(std.testing.allocator);
    try std.testing.expectEqual(3, s.bindings);
}

test "sl compiles control flow, functions, vectors and subgroups" {
    const src =
        \\local 64;
        \\push { uint n; float eps; };
        \\buffer(0) readonly vec4 x[];
        \\buffer(1) float y[];
        \\shared float acc[64];
        \\float half2(float v, uint k) { if (k == 0) { return v * 0.5; } return v; }
        \\void main() {
        \\  const uint row = wid.x * SZ + lidx;
        \\  float s = 0.0;
        \\  unroll for (uint i = 0; i < 4; i++) { if (i == 3) { break; } s += dot(x[row + i], vec4(1.0)); }
        \\  acc[lidx] = half2(s, row & 1);
        \\  barrier();
        \\  if (row < n && !isnan(s)) { y[row] = subgroupAdd(acc[lidx]) + eps; } else { y[row] = -1.0; }
        \\  int q = bitfieldExtract(int(row), 8, 8);
        \\  y[row] += float(q) * (q < 0 ? 1.0 : 2.0);
        \\  #rep k 2
        \\  #rep j CNT
        \\  const float v$k_$j = x[$k * CNT + $j].x;
        \\  #end
        \\  #end
        \\  y[row] += subgroupClusteredAdd8(v0_2 + v1_1);
        \\}
    ;
    var s = try compile(std.testing.allocator, "selftest", src, &.{ .{ "SZ", "64" }, .{ "CNT", "3" } });
    defer s.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 0x07230203), s.words[0]);
    try std.testing.expectEqual(@as(u32, 2), s.bindings);
    try std.testing.expectEqual(@as(u32, 8), s.push_bytes);
}
