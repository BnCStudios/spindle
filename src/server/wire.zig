//! What the request formats have in common: reading fields, a request that is ready to be rendered, and the parts of an
//! answer. Nothing here depends on a loaded model.
const std = @import("std");
const chat = @import("chat.zig");
const sampler = @import("../text/sampler.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const Writer = std.Io.Writer;

pub const UNLIMITED = 1e9;
/// An empty JSON list. An empty byte array would become a string.
pub const NO_ITEMS = [0]u32{};

pub const Fields = struct {
    o: std.json.ObjectMap,
    problem: *chat.Problem,

    pub fn get(f: Fields, name: []const u8) ?Value {
        const v = f.o.get(name) orelse return null;
        return if (v == .null) null else v;
    }
    pub fn number(f: Fields, name: []const u8, fallback: f64, lo: f64, hi: f64) !f64 {
        const v = f.get(name) orelse return fallback;
        const x: f64 = switch (v) {
            .integer => |i| @floatFromInt(i),
            .float => |x| x,
            else => return f.bad(name),
        };
        if (!(x >= lo and x <= hi)) return f.bad(name);
        return x;
    }
    pub fn boolean(f: Fields, name: []const u8, fallback: bool) !bool {
        const v = f.get(name) orelse return fallback;
        return if (v == .bool) v.bool else f.bad(name);
    }
    /// A whole number of at least 0.
    pub fn count(f: Fields, name: []const u8) !?usize {
        const v = f.get(name) orelse return null;
        if (v != .integer or v.integer < 0) return f.bad(name);
        return @intCast(v.integer);
    }
    pub fn string(f: Fields, name: []const u8) !?[]const u8 {
        const v = f.get(name) orelse return null;
        return if (v == .string) v.string else f.bad(name);
    }
    /// The fields of a nested object.
    pub fn object(f: Fields, name: []const u8) !?Fields {
        const v = f.get(name) orelse return null;
        return if (v == .object) .{ .o = v.object, .problem = f.problem } else f.bad(name);
    }
    pub fn list(f: Fields, name: []const u8) ![]const Value {
        const v = f.get(name) orelse return &.{};
        return if (v == .array) v.array.items else f.bad(name);
    }
    /// A token limit, absent for none.
    pub fn limit(f: Fields, name: []const u8) !usize {
        const most: usize = UNLIMITED;
        return @min(try f.count(name) orelse most, most);
    }
    pub fn sampling(f: Fields) !sampler.Options {
        var o = sampler.Options{
            .temperature = @floatCast(try f.number("temperature", 1, 0, 100)),
            .top_k = @trunc(try f.number("top_k", 20, 0, UNLIMITED)),
            .top_p = @floatCast(try f.number("top_p", 0.95, 0, 1)),
            .min_p = @floatCast(try f.number("min_p", 0.05, 0, 1)),
        };
        if (f.get("seed")) |v| {
            if (v != .integer) return f.bad("seed");
            if (v.integer >= 0) o.seed = @intCast(v.integer);
        }
        return o;
    }
    pub fn presence(f: Fields) !f32 {
        return @floatCast(try f.number("presence_penalty", 0, -2, 2));
    }
    pub fn frequency(f: Fields) !f32 {
        return @floatCast(try f.number("frequency_penalty", 0, -2, 2));
    }
    /// Strength of the state adapter, if the request chooses one. It is checked even if no adapter is loaded.
    pub fn stateStrength(f: Fields) !?f32 {
        return if (f.get("state_strength") == null) null else @floatCast(try f.number("state_strength", 0, 0, 1));
    }
    pub fn stops(f: Fields, arena: Allocator, comptime name: []const u8) ![]const []const u8 {
        const wrong = name ++ " must be a string or a list of strings";
        const out: []const []const u8 = switch (f.get(name) orelse return &.{}) {
            .string => |x| try arena.dupe([]const u8, &.{x}),
            .array => |a| out: {
                const all = try arena.alloc([]const u8, a.items.len);
                for (all, a.items) |*o, x| o.* = if (x == .string) x.string else return f.fail(wrong);
                break :out all;
            },
            else => return f.fail(wrong),
        };
        for (out) |x| if (x.len == 0) return f.fail("stop strings must not be empty");
        return out;
    }
    pub fn effort(f: Fields, name: []const u8) !?chat.Effort {
        const text = try f.string(name) orelse return null;
        return effortNamed(text) orelse f.bad(name);
    }
    pub fn is(f: Fields, name: []const u8, text: []const u8) bool {
        const v = f.get(name) orelse return false;
        return v == .string and std.mem.eql(u8, v.string, text);
    }
    pub fn bad(f: Fields, name: []const u8) error{InvalidRequest} {
        f.problem.text = name;
        inline for (.{
            "temperature",    "top_p",             "top_k",            "min_p",             "max_tokens",       "max_completion_tokens", "n_probs",
            "seed",           "presence_penalty",  "stream",           "enable_thinking",   "reasoning_budget", "preserve_thinking",     "n",
            "include_usage",  "frequency_penalty", "reasoning_effort", "max_output_tokens", "instructions",     "reasoning",             "effort",
            "tools",          "tool_choice",       "text",             "thinking",          "budget_tokens",    "messages",              "options",
            "num_predict",    "think",             "prompt",           "system",            "raw",              "content",               "type",
            "call_id",        "name",              "arguments",        "tool_use_id",       "id",               "summary",               "role",
            "format",         "function",          "suffix",           "images",            "tool_calls",       "background",            "description",
            "state_strength",
        }) |known| {
            if (std.mem.eql(u8, name, known)) f.problem.text = "invalid value for " ++ known;
        }
        return error.InvalidRequest;
    }
    pub fn fail(f: Fields, text: []const u8) error{InvalidRequest} {
        f.problem.text = text;
        return error.InvalidRequest;
    }
};

pub fn effortNamed(text: []const u8) ?chat.Effort {
    const names = [_]struct { []const u8, chat.Effort }{ .{ "off", .off }, .{ "none", .off }, .{ "minimal", .low }, .{ "low", .low }, .{ "medium", .high }, .{ "high", .high }, .{ "xhigh", .xhigh }, .{ "max", .xhigh } };
    for (names) |n| {
        if (std.mem.eql(u8, n[0], text)) return n[1];
    }
    return null;
}

/// The object in a request body.
pub fn read(arena: Allocator, body: []const u8, problem: *chat.Problem) !Fields {
    return readAs(arena, body, true, problem);
}

/// As `read`, but numbers keep their spelling. Tool schemas and arguments are taken from here.
pub fn readExact(arena: Allocator, body: []const u8, problem: *chat.Problem) !Fields {
    return readAs(arena, body, false, problem);
}

fn readAs(arena: Allocator, body: []const u8, numbers: bool, problem: *chat.Problem) !Fields {
    const f = Fields{ .o = .empty, .problem = problem };
    const root = std.json.parseFromSliceLeaky(Value, arena, body, .{ .parse_numbers = numbers }) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return f.fail("the request body is not valid JSON"),
    };
    if (root != .object) return f.fail("the request body must be a JSON object");
    return .{ .o = root.object, .problem = problem };
}

/// An element of a list as fields.
pub fn item(v: Value, problem: *chat.Problem, comptime what: []const u8) !Fields {
    const f = Fields{ .o = .empty, .problem = problem };
    return if (v == .object) .{ .o = v.object, .problem = problem } else f.fail("each " ++ what ++ " must be an object");
}

/// A request in the terms of `chat.render`.
pub const Request = struct {
    messages: []const Value = &.{},
    /// Continued as it is, instead of `messages`.
    raw: ?[]const u8 = null,
    tools: []const Value = &.{},
    effort: chat.Effort = .high,
    reasoning_budget: ?usize = null,
    max_tokens: usize,
    sampling: sampler.Options,
    presence: f32 = 0,
    frequency: f32 = 0,
    state_strength: ?f32 = null,
    stop: []const []const u8 = &.{},
    stream: bool,
};

pub fn make(arena: Allocator, fields: []const struct { []const u8, ?Value }) !Value {
    var o: std.json.ObjectMap = .empty;
    for (fields) |f| if (f[1]) |v| try o.put(arena, f[0], v);
    return .{ .object = o };
}

/// A function in the form that `chat.render` and `chat.parseCall` expect.
pub fn tool(arena: Allocator, f: Fields, comptime schema: []const u8) !Value {
    const name = try f.string("name") orelse return f.fail("a tool has no name");
    return make(arena, &.{
        .{ "type", .{ .string = "function" } },
        .{ "function", try make(arena, &.{ .{ "name", .{ .string = name } }, .{ "description", f.get("description") }, .{ "parameters", f.get(schema) } }) },
    });
}

/// Collects the messages of formats that spread one turn over several items or blocks.
pub const Turns = struct {
    arena: Allocator,
    list: std.ArrayList(Turn) = .empty,

    const Turn = struct {
        role: []const u8,
        content: Value = .null,
        text: std.ArrayList(u8) = .empty,
        reasoning: std.ArrayList(u8) = .empty,
        calls: std.ArrayList(Value) = .empty,
        call_id: ?[]const u8 = null,
    };

    pub fn message(t: *Turns, role: []const u8, content: Value) !void {
        try t.list.append(t.arena, .{ .role = role, .content = content });
    }
    pub fn result(t: *Turns, call_id: []const u8, content: Value) !void {
        try t.list.append(t.arena, .{ .role = "tool", .content = content, .call_id = call_id });
    }
    /// Starts a new assistant turn.
    pub fn assistant(t: *Turns) !*Turn {
        try t.list.append(t.arena, .{ .role = "assistant" });
        return &t.list.items[t.list.items.len - 1];
    }
    /// The assistant turn at the end, or a new one.
    fn current(t: *Turns) !*Turn {
        if (t.list.items.len > 0) {
            const last = &t.list.items[t.list.items.len - 1];
            if (std.mem.eql(u8, last.role, "assistant")) return last;
        }
        return t.assistant();
    }
    /// Text comes before the calls of its turn and after the reasoning.
    pub fn say(t: *Turns, text: []const u8) !void {
        var turn = try t.current();
        if (turn.calls.items.len > 0) turn = try t.assistant();
        try turn.text.appendSlice(t.arena, text);
    }
    pub fn think(t: *Turns, text: []const u8) !void {
        var turn = try t.current();
        if (turn.calls.items.len > 0 or turn.text.items.len > 0) turn = try t.assistant();
        try turn.reasoning.appendSlice(t.arena, text);
    }
    pub fn call(t: *Turns, id: []const u8, name: []const u8, arguments: Value) !void {
        const turn = try t.current();
        try turn.calls.append(t.arena, try make(t.arena, &.{
            .{ "id", .{ .string = id } },
            .{ "type", .{ .string = "function" } },
            .{ "function", try make(t.arena, &.{ .{ "name", .{ .string = name } }, .{ "arguments", arguments } }) },
        }));
    }

    pub fn values(t: *Turns) ![]const Value {
        const out = try t.arena.alloc(Value, t.list.items.len);
        for (out, t.list.items) |*o, *turn| {
            const own = std.mem.eql(u8, turn.role, "assistant");
            o.* = try make(t.arena, &.{
                .{ "role", .{ .string = turn.role } },
                .{ "content", if (own) .{ .string = turn.text.items } else turn.content },
                .{ "reasoning_content", if (turn.reasoning.items.len > 0) .{ .string = turn.reasoning.items } else null },
                .{ "tool_calls", if (turn.calls.items.len > 0) .{ .array = .fromOwnedSlice(t.arena, turn.calls.items) } else null },
                .{ "tool_call_id", if (turn.call_id) |id| .{ .string = id } else null },
            });
        }
        return out;
    }
};

pub const Call = struct {
    id: []const u8,
    name: []const u8,
    /// A JSON object.
    arguments: []const u8,
};

pub const Kind = enum { reasoning, text, call };

pub const Part = struct {
    kind: Kind,
    text: std.ArrayList(u8) = .empty,
    call: Call = undefined,
};

/// The answer as a sequence of parts, the last of which may still grow.
pub const Parts = struct {
    list: std.ArrayList(Part) = .empty,
    held: std.ArrayList(u8) = .empty,
    held_kind: Kind = .text,

    pub fn last(p: *Parts) ?*Part {
        return if (p.list.items.len == 0) null else &p.list.items[p.list.items.len - 1];
    }
    pub fn has(p: *const Parts, kind: Kind) bool {
        for (p.list.items) |x| if (x.kind == kind) return true;
        return false;
    }
    pub fn grows(p: *Parts, kind: Kind) bool {
        const x = p.last() orelse return false;
        return x.kind == kind;
    }
    /// The text to add now. Line breaks between parts must not become parts of their own, so blank text waits until
    /// something follows it.
    pub fn take(p: *Parts, arena: Allocator, kind: Kind, text: []const u8) !?[]const u8 {
        if (p.grows(kind)) return text;
        if (p.held_kind != kind) p.held.clearRetainingCapacity();
        p.held_kind = kind;
        try p.held.appendSlice(arena, text);
        if (std.mem.trim(u8, p.held.items, " \t\r\n").len == 0) return null;
        defer p.held.clearRetainingCapacity();
        return try arena.dupe(u8, p.held.items);
    }
    pub fn add(p: *Parts, arena: Allocator, part: Part) !void {
        if (part.kind == .call) p.held.clearRetainingCapacity();
        try p.list.append(arena, part);
    }
};

/// What an answer needs to know from the beginning.
pub const Info = struct {
    /// Unique, without a prefix.
    id: []const u8,
    created: i64,
    model: []const u8,
    input_tokens: usize,
    stream: bool,
};

/// How the generation ended.
pub const Outcome = struct {
    /// A length or time limit ended it.
    cut: bool = false,
    /// The stop string that ended it.
    stop: ?[]const u8 = null,
    output_tokens: usize = 0,
    reasoning_tokens: usize = 0,
    cached_tokens: usize = 0,
    prompt_ns: u64 = 0,
    eval_ns: u64 = 0,
};

/// JSON text that is inserted as it is.
pub const Raw = struct {
    text: []const u8,

    pub fn jsonStringify(r: Raw, jw: anytype) !void {
        try jw.print("{s}", .{r.text});
    }
};

pub fn json(arena: Allocator, w: *Writer, value: anytype) !void {
    try w.writeAll(try std.json.Stringify.valueAlloc(arena, value, .{}));
}

/// A named server-sent event.
pub fn event(arena: Allocator, w: *Writer, name: []const u8, value: anytype) !void {
    try w.print("event: {s}\ndata: {s}\n\n", .{ name, try std.json.Stringify.valueAlloc(arena, value, .{}) });
}

/// Seconds since 1970 as an RFC 3339 time.
pub fn timestamp(arena: Allocator, seconds: i64) ![]const u8 {
    const t = std.time.epoch.EpochSeconds{ .secs = @intCast(@max(seconds, 0)) };
    const year = t.getEpochDay().calculateYearDay();
    const month = year.calculateMonthDay();
    const day = t.getDaySeconds();
    return std.fmt.allocPrint(arena, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{ year.year, month.month.numeric(), @as(u32, month.day_index) + 1, day.getHoursIntoDay(), day.getMinutesIntoHour(), day.getSecondsIntoMinute() });
}

test "times are RFC 3339" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectEqualStrings("1970-01-01T00:00:00Z", try timestamp(arena.allocator(), 0));
    try std.testing.expectEqualStrings("2024-02-29T23:59:58Z", try timestamp(arena.allocator(), 1709251198));
}

test "blank text between parts is dropped, leading space of a part is kept" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p = Parts{};
    try std.testing.expectEqual(null, try p.take(a, .text, "\n"));
    try p.add(a, .{ .kind = .call });
    try std.testing.expectEqual(null, try p.take(a, .text, " "));
    try std.testing.expectEqualStrings(" x", (try p.take(a, .text, "x")).?);
    try p.add(a, .{ .kind = .text });
    try std.testing.expectEqualStrings("\n", (try p.take(a, .text, "\n")).?);
}
