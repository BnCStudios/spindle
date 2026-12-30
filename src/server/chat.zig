//! Chat requests to token sequences, and generated tool-call markup back to structured calls.
//!
//! Roles are framed with `<|im_start|>role\n … <|im_end|>\n`, reasoning with `<think>…</think>`. Only this file emits
//! control tokens; message text is always encoded literally, so it cannot forge a turn.
const std = @import("std");
const bpe = @import("../text/bpe.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;

pub const Controls = struct {
    start: u32,
    end: u32,
    think: u32,
    think_end: u32,
    call: u32,
    call_end: u32,
    text_end: u32,

    pub fn find(tok: *const bpe.Tokenizer) !Controls {
        var c: Controls = undefined;
        inline for (.{ "start", "end", "think", "think_end", "call", "call_end", "text_end" }, .{ "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|endoftext|>" }) |field, text| {
            @field(c, field) = tok.controlId(text) orelse return error.UnsupportedChatVocabulary;
        }
        return c;
    }
};

pub const Effort = enum { off, low, high, xhigh };

pub const Rendered = struct {
    ids: []u32,
    /// Prefix lengths likely to be shared with later requests, ascending.
    marks: [2]usize,
};

/// A message for the client when the request is not acceptable.
pub const Problem = struct { text: []const u8 = "invalid request" };

const Builder = struct {
    gpa: Allocator,
    tok: *const bpe.Tokenizer,
    c: Controls,
    ids: std.ArrayList(u32) = .empty,
    text: std.Io.Writer.Allocating,

    fn flush(b: *Builder) !void {
        try b.tok.encodeInto(b.gpa, b.text.written(), &b.ids);
        b.text.clearRetainingCapacity();
    }
    fn control(b: *Builder, id: u32) !void {
        try b.flush();
        try b.ids.append(b.gpa, id);
    }
    fn put(b: *Builder, s: []const u8) !void {
        try b.text.writer.writeAll(s);
    }
};

/// `messages`, `tools` and all results live in `arena`.
pub fn render(arena: Allocator, tok: *const bpe.Tokenizer, c: Controls, messages: []const Value, tools: []const Value, effort: Effort, keep_reasoning: bool, problem: *Problem) !Rendered {
    var b = Builder{ .gpa = arena, .tok = tok, .c = c, .text = .init(arena) };
    try b.control(c.start);
    try b.put("system\nReasoning effort is set to ");
    try b.put(@tagName(effort));
    try b.put(".");
    if (tools.len > 0) {
        try b.put("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (tools) |t| {
            if (t != .object) return fail(problem, "each tool must be an object");
            const bare = t.object.get("function") == null;
            const typed = if (t.object.get("type")) |x| x == .string and std.mem.eql(u8, x.string, "function") else false;
            if (!bare and typed) {
                writeJson(&b.text.writer, t) catch |e| switch (e) {
                    error.JsonTooDeep => return fail(problem, "JSON nesting too deep"),
                    error.WriteFailed => |we| return we,
                };
            } else {
                try b.put("{\"type\": \"function\", \"function\": ");
                writeJson(&b.text.writer, t.object.get("function") orelse t) catch |e| switch (e) {
                    error.JsonTooDeep => return fail(problem, "JSON nesting too deep"),
                    error.WriteFailed => |we| return we,
                };
                try b.put("}");
            }
            try b.put("\n");
        }
        try b.put("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        try b.control(c.call);
        try b.put("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        try b.control(c.call_end);
    }
    try b.control(c.end);
    try b.put("\n");

    const ordered = try orderToolResults(arena, messages);
    var last_user: usize = 0;
    for (ordered, 0..) |m, i| {
        if (m != .object) return fail(problem, "each message must be an object");
        const r = m.object.get("role") orelse return fail(problem, "a message has no role");
        if (r != .string) return fail(problem, "a message role is not a string");
        if (std.mem.eql(u8, r.string, "user")) last_user = i;
    }
    var marks = [2]usize{ 0, 0 };
    for (ordered, 0..) |m, i| {
        const role = m.object.get("role").?.string;
        const system = std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer");
        if ((marks[0] == 0 and !system) or i == last_user) {
            try b.flush();
            if (marks[0] == 0 and !system) marks[0] = b.ids.items.len;
            if (i == last_user) marks[1] = b.ids.items.len;
        }
        try b.control(c.start);
        const content = try contentText(arena, m.object.get("content") orelse .null, problem);
        if (system or std.mem.eql(u8, role, "user")) {
            try b.put(if (system) "system\n" else "user\n");
            try b.put(content);
        } else if (std.mem.eql(u8, role, "tool")) {
            try b.put("tool\n");
            try b.put(content);
            try b.put("\n");
        } else if (std.mem.eql(u8, role, "assistant")) {
            try b.put("assistant\n");
            try b.control(c.think);
            if (keep_reasoning or i >= last_user) {
                const r = m.object.get("reasoning_content") orelse m.object.get("reasoning") orelse .null;
                try b.put(std.mem.trim(u8, try contentText(arena, r, problem), " \t\r\n"));
            }
            try b.control(c.think_end);
            try b.put(std.mem.trim(u8, content, " \t\r\n"));
            if (m.object.get("tool_calls")) |calls| if (calls == .array) for (calls.array.items) |call| try putCall(&b, arena, call, problem);
        } else return fail(problem, "unsupported message role");
        try b.control(c.end);
        try b.put("\n");
    }
    try b.control(c.start);
    try b.put("assistant\n");
    try b.control(c.think);
    if (effort == .off) try b.control(c.think_end);
    return .{ .ids = b.ids.items, .marks = .{ @min(marks[0], marks[1]), @max(marks[0], marks[1]) } };
}

fn fail(p: *Problem, text: []const u8) error{InvalidRequest} {
    p.text = text;
    return error.InvalidRequest;
}

pub fn contentText(arena: Allocator, v: Value, problem: *Problem) ![]const u8 {
    switch (v) {
        .null => return "",
        .string => |s| return s,
        .array => |parts| {
            var out: std.ArrayList(u8) = .empty;
            for (parts.items) |p| switch (p) {
                .string => |s| try out.appendSlice(arena, s),
                .object => |o| {
                    const text = o.get("text") orelse return fail(problem, "only text content parts are supported");
                    if (text != .string) return fail(problem, "a content part's text is not a string");
                    try out.appendSlice(arena, text.string);
                },
                else => return fail(problem, "invalid content part"),
            };
            return out.items;
        },
        else => return fail(problem, "message content must be a string or a list of parts"),
    }
}

fn putCall(b: *Builder, arena: Allocator, call: Value, problem: *Problem) !void {
    if (call != .object) return fail(problem, "invalid tool call");
    const f = call.object.get("function") orelse call;
    if (f != .object) return fail(problem, "invalid tool call");
    const name = f.object.get("name") orelse return fail(problem, "a tool call has no function name");
    if (name != .string) return fail(problem, "a tool call's function name is not a string");
    try b.control(b.c.call);
    try b.put("\n<function=");
    try b.put(name.string);
    try b.put(">\n");
    var args = f.object.get("arguments") orelse .null;
    if (args == .string) {
        const s = std.mem.trim(u8, args.string, " \t\r\n");
        args = if (s.len == 0) .null else std.json.parseFromSliceLeaky(Value, arena, s, .{ .parse_numbers = false }) catch return fail(problem, "tool call arguments are not valid JSON");
    }
    switch (args) {
        .null => {},
        .object => |o| for (o.keys(), o.values()) |k, v| {
            try b.put("<parameter=");
            try b.put(k);
            try b.put(">\n");
            if (v == .string) try b.put(v.string) else writeJson(&b.text.writer, v) catch |e| switch (e) {
                error.JsonTooDeep => return fail(problem, "JSON nesting too deep"),
                error.WriteFailed => |we| return we,
            };
            try b.put("\n</parameter>\n");
        },
        else => return fail(problem, "tool call arguments must be an object"),
    }
    try b.put("</function>\n");
    try b.control(b.c.call_end);
}

/// Consecutive tool results follow the order of the calls they answer, when every one names its call.
fn orderToolResults(arena: Allocator, messages: []const Value) ![]const Value {
    const out = try arena.dupe(Value, messages);
    var calls: []const Value = &.{};
    var i: usize = 0;
    while (i < out.len) {
        if (!hasRole(out[i], "tool")) {
            if (hasRole(out[i], "assistant")) {
                const t = out[i].object.get("tool_calls") orelse .null;
                calls = if (t == .array) t.array.items else &.{};
            }
            i += 1;
            continue;
        }
        var end = i;
        while (end < out.len and hasRole(out[end], "tool")) end += 1;
        const run = out[i..end];
        i = end;
        for (run) |m| {
            if (callIndex(calls, m) == null) break;
        } else std.mem.sort(Value, run, calls, struct {
            fn less(c: []const Value, a: Value, b: Value) bool {
                return callIndex(c, a).? < callIndex(c, b).?;
            }
        }.less);
    }
    return out;
}

fn hasRole(m: Value, role: []const u8) bool {
    if (m != .object) return false;
    const r = m.object.get("role") orelse return false;
    return r == .string and std.mem.eql(u8, r.string, role);
}

fn callIndex(calls: []const Value, m: Value) ?usize {
    const id = m.object.get("tool_call_id") orelse return null;
    if (id != .string) return null;
    for (calls, 0..) |c, i| if (c == .object) if (c.object.get("id")) |x| if (x == .string and std.mem.eql(u8, x.string, id.string)) return i;
    return null;
}

const MAX_JSON_DEPTH: usize = 64;

/// JSON with `, ` and `: ` separators, the form tool schemas had in training.
fn writeJson(w: *std.Io.Writer, v: Value) (std.Io.Writer.Error || error{JsonTooDeep})!void {
    return writeJsonDepth(w, v, 0);
}

fn writeJsonDepth(w: *std.Io.Writer, v: Value, depth: usize) (std.Io.Writer.Error || error{JsonTooDeep})!void {
    if (depth > MAX_JSON_DEPTH) return error.JsonTooDeep;
    switch (v) {
        .array => |a| {
            try w.writeAll("[");
            for (a.items, 0..) |x, i| {
                if (i > 0) try w.writeAll(", ");
                try writeJsonDepth(w, x, depth + 1);
            }
            try w.writeAll("]");
        },
        .object => |o| {
            try w.writeAll("{");
            for (o.keys(), o.values(), 0..) |k, x, i| {
                if (i > 0) try w.writeAll(", ");
                try std.json.Stringify.encodeJsonString(k, .{}, w);
                try w.writeAll(": ");
                try writeJsonDepth(w, x, depth + 1);
            }
            try w.writeAll("}");
        },
        .number_string => |s| try w.writeAll(s),
        else => try std.json.Stringify.value(v, .{}, w),
    }
}

test "writeJson rejects deeply nested values" {
    var cur: Value = .{ .integer = 1 };
    var lists: [MAX_JSON_DEPTH + 2]std.json.Array = undefined;
    for (&lists) |*list| {
        list.* = .init(std.testing.allocator);
        try list.append(cur);
        cur = .{ .array = list.* };
    }
    defer for (&lists) |*list| list.deinit();
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try std.testing.expectError(error.JsonTooDeep, writeJson(&w, cur));
}

pub const Call = struct { name: []const u8, arguments: []const u8 };

/// Parses `<function=NAME>\n<parameter=P>\nVALUE\n</parameter>…</function>`, the text between the call tokens. Values
/// are strings unless the declared parameter type says otherwise. Null if the markup is malformed.
pub fn parseCall(arena: Allocator, text: []const u8, tools: []const Value) !?Call {
    var rest = std.mem.trim(u8, text, " \t\r\n");
    const open = "<function=";
    if (!std.mem.startsWith(u8, rest, open)) return null;
    const close = std.mem.indexOfScalar(u8, rest, '>') orelse return null;
    const name = rest[open.len..close];
    rest = rest[close + 1 ..];
    var out: std.Io.Writer.Allocating = .init(arena);
    const w = &out.writer;
    try w.writeAll("{");
    var n: usize = 0;
    while (true) {
        rest = std.mem.trimStart(u8, rest, " \t\r\n");
        const p = "<parameter=";
        if (std.mem.startsWith(u8, rest, "</function>")) {
            rest = rest["</function>".len..];
            if (std.mem.trim(u8, rest, " \t\r\n").len != 0) return null;
            break;
        }
        if (!std.mem.startsWith(u8, rest, p)) return null;
        const e = std.mem.indexOfScalar(u8, rest, '>') orelse return null;
        const key = rest[p.len..e];
        rest = rest[e + 1 ..];
        const stop = std.mem.indexOf(u8, rest, "</parameter>") orelse return null;
        var value = rest[0..stop];
        rest = rest[stop + "</parameter>".len ..];
        if (std.mem.startsWith(u8, value, "\n")) value = value[1..];
        if (std.mem.endsWith(u8, value, "\n")) value = value[0 .. value.len - 1];
        if (n > 0) try w.writeAll(",");
        n += 1;
        try std.json.Stringify.encodeJsonString(key, .{}, w);
        try w.writeAll(":");
        const literal: ?Value = if (isStringParameter(tools, name, key)) null else std.json.parseFromSliceLeaky(Value, arena, value, .{ .parse_numbers = false }) catch null;
        if (literal) |v| try std.json.Stringify.value(v, .{}, w) else try std.json.Stringify.encodeJsonString(value, .{}, w);
    }
    try w.writeAll("}");
    return .{ .name = name, .arguments = out.written() };
}

fn isStringParameter(tools: []const Value, name: []const u8, key: []const u8) bool {
    for (tools) |t| {
        if (t != .object) continue;
        const f = t.object.get("function") orelse t;
        const fname = member(f, "name") orelse continue;
        if (fname != .string or !std.mem.eql(u8, fname.string, name)) continue;
        const prop = member(member(member(f, "parameters") orelse return false, "properties") orelse return false, key) orelse return false;
        const ty = member(prop, "type") orelse return false;
        return ty == .string and std.mem.eql(u8, ty.string, "string");
    }
    return false;
}

fn member(v: Value, name: []const u8) ?Value {
    return if (v == .object) v.object.get(name) else null;
}

test "tool call markup becomes typed JSON arguments" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try std.json.parseFromSliceLeaky(Value, a,
        \\[{"type":"function","function":{"name":"grep","parameters":{"properties":{"q":{"type":"string"},"n":{"type":"integer"}}}}}]
    , .{});
    const c = (try parseCall(a, "\n<function=grep>\n<parameter=q>\n12\n\"x\"\n</parameter>\n<parameter=n>\n7\n</parameter>\n</function>\n", tools.array.items)).?;
    try std.testing.expectEqualStrings("grep", c.name);
    try std.testing.expectEqualStrings("{\"q\":\"12\\n\\\"x\\\"\",\"n\":7}", c.arguments);
    try std.testing.expectEqual(null, try parseCall(a, "<function=grep>\n<parameter=q>\nunfinished", tools.array.items));
    try std.testing.expectEqual(null, try parseCall(a, "<function=grep>\n<parameter=q>\na\n</parameter>\n</function>\n<function=grep>\n<parameter=q>\nb\n</parameter>\n</function>", tools.array.items));
    try std.testing.expectEqualStrings("{}", (try parseCall(a, "<function=f>\n</function>", &.{})).?.arguments);
}

test "tool results are put in call order and JSON keeps its spacing" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = try std.json.parseFromSliceLeaky(Value, a,
        \\[{"role":"assistant","tool_calls":[{"id":"a"},{"id":"b"}]},{"role":"tool","tool_call_id":"b"},{"role":"tool","tool_call_id":"a"},{"role":"user","content":1.50}]
    , .{ .parse_numbers = false });
    const o = try orderToolResults(a, m.array.items);
    try std.testing.expectEqualStrings("a", o[1].object.get("tool_call_id").?.string);
    var w: std.Io.Writer.Allocating = .init(a);
    try writeJson(&w.writer, o[3]);
    try std.testing.expectEqualStrings("{\"role\": \"user\", \"content\": 1.50}", w.written());
}
