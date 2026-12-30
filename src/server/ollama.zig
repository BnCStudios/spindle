//! The Ollama format: `/api/chat`, `/api/generate`, `/api/tags` and `/api/version`.
const std = @import("std");
const chat = @import("chat.zig");
const wire = @import("wire.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;

pub const content_type = "application/x-ndjson";
pub const version = "{\"version\":\"0.1.0\"}";

pub const Kind = enum { chat, generate };

pub fn tags(arena: Allocator, alias: []const u8, created: i64) ![]u8 {
    return std.json.Stringify.valueAlloc(arena, .{ .models = .{.{
        .name = alias,
        .model = alias,
        .modified_at = try wire.timestamp(arena, created),
        .size = 0,
        .digest = "",
        .details = .{ .parent_model = "", .format = "gguf", .family = "", .families = wire.NO_ITEMS, .parameter_size = "", .quantization_level = "" },
    }} }, .{});
}

pub fn errorBody(arena: Allocator, message: []const u8) ![]u8 {
    return std.json.Stringify.valueAlloc(arena, .{ .@"error" = message }, .{});
}

pub fn parse(arena: Allocator, body: []const u8, kind: Kind, problem: *chat.Problem) !wire.Request {
    const f = try wire.read(arena, body, problem);
    if (f.get("format") != null and !f.is("format", "")) return f.fail("only text is supported as format");
    const options = try f.object("options") orelse wire.Fields{ .o = .empty, .problem = problem };

    // Only a positive number is a limit.
    const limit = try options.number("num_predict", 0, -2, wire.UNLIMITED);
    var r = wire.Request{
        .max_tokens = if (limit < 1) wire.UNLIMITED else @trunc(limit),
        .sampling = try options.sampling(),
        .presence = try options.presence(),
        .frequency = try options.frequency(),
        .stop = try options.stops(arena, "stop"),
        .stream = try f.boolean("stream", true),
    };
    if (f.get("think")) |v| {
        if (v == .bool) {
            if (!v.bool) r.effort = .off;
        } else r.effort = try f.effort("think") orelse r.effort;
    }
    switch (kind) {
        .chat => {
            const exact = try wire.readExact(arena, body, problem);
            const messages = try exact.list("messages");
            if (messages.len == 0) return f.fail("messages must be a non-empty list");
            const out = try arena.alloc(Value, messages.len);
            for (out, messages) |*o, x| o.* = try parseMessage(arena, try wire.item(x, problem, "message"));
            r.messages = out;
            r.tools = try exact.list("tools");
        },
        .generate => {
            if ((try f.list("images")).len > 0) return f.fail("images are not supported");
            if (try f.string("suffix")) |x| if (x.len > 0) return f.fail("suffix is not supported");
            const prompt = try f.string("prompt") orelse "";
            if (prompt.len == 0) return f.fail("prompt is required");
            if (try f.boolean("raw", false)) {
                r.raw = prompt;
                return r;
            }
            var turns = wire.Turns{ .arena = arena };
            if (try f.string("system")) |x| if (x.len > 0) try turns.message("system", .{ .string = x });
            try turns.message("user", .{ .string = prompt });
            r.messages = try turns.values();
        },
    }
    return r;
}

fn parseMessage(arena: Allocator, f: wire.Fields) !Value {
    if ((try f.list("images")).len > 0) return f.fail("images are not supported");
    return wire.make(arena, &.{
        .{ "role", f.get("role") },
        .{ "content", f.get("content") },
        .{ "reasoning_content", f.get("thinking") },
        .{ "tool_calls", f.get("tool_calls") },
        .{ "tool_call_id", f.get("tool_call_id") },
    });
}

const Call = struct {
    id: []const u8,
    function: struct { index: usize, name: []const u8, arguments: wire.Raw },
};

/// The fields that depend on the endpoint. Absent ones are left out.
const Delta = struct { text: []const u8 = "", thinking: ?[]const u8 = null, calls: ?[]const Call = null };

pub const Reply = struct {
    arena: Allocator,
    w: *std.Io.Writer,
    info: wire.Info,
    kind: Kind,
    content: std.ArrayList(u8) = .empty,
    thinking: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(Call) = .empty,

    pub fn begin(r: *Reply) !void {
        _ = r;
    }

    pub fn text(r: *Reply, kind: wire.Kind, delta: []const u8) !void {
        const reasoning = kind == .reasoning;
        if (r.info.stream) return r.line(if (reasoning) .{ .thinking = delta } else .{ .text = delta }, null);
        try (if (reasoning) &r.thinking else &r.content).appendSlice(r.arena, delta);
    }

    pub fn call(r: *Reply, c: wire.Call) !void {
        const out = Call{ .id = c.id, .function = .{ .index = r.calls.items.len, .name = c.name, .arguments = .{ .text = c.arguments } } };
        try r.calls.append(r.arena, out);
        if (r.info.stream) try r.line(.{ .calls = &.{out} }, null);
    }

    pub fn finish(r: *Reply, o: wire.Outcome) !void {
        if (r.info.stream) return r.line(.{}, o);
        try r.line(.{
            .text = r.content.items,
            .thinking = if (r.thinking.items.len > 0) r.thinking.items else null,
            .calls = if (r.calls.items.len > 0) r.calls.items else null,
        }, o);
    }

    /// Ends a stream that cannot be completed.
    pub fn fail(r: *Reply, message: []const u8) !void {
        try r.w.print("{s}\n", .{try errorBody(r.arena, message)});
    }

    /// One object, the last one if there is an outcome.
    fn line(r: *Reply, d: Delta, outcome: ?wire.Outcome) !void {
        var out: std.Io.Writer.Allocating = .init(r.arena);
        var jw = std.json.Stringify{ .writer = &out.writer, .options = .{ .emit_null_optional_fields = false } };
        try jw.beginObject();
        try fields(&jw, .{ .model = r.info.model, .created_at = try wire.timestamp(r.arena, r.info.created) });
        switch (r.kind) {
            .chat => try fields(&jw, .{ .message = .{ .role = "assistant", .content = d.text, .thinking = d.thinking, .tool_calls = d.calls } }),
            .generate => {
                try fields(&jw, .{ .response = d.text });
                if (d.thinking) |x| try fields(&jw, .{ .thinking = x });
            },
        }
        try fields(&jw, .{ .done = outcome != null });
        if (outcome) |o| try fields(&jw, .{
            .done_reason = if (o.cut) "length" else "stop",
            .total_duration = o.prompt_ns + o.eval_ns,
            .load_duration = 0,
            .prompt_eval_count = r.info.input_tokens,
            .prompt_eval_duration = o.prompt_ns,
            .eval_count = o.output_tokens,
            .eval_duration = o.eval_ns,
        });
        try jw.endObject();
        try r.w.writeAll(out.written());
        if (r.info.stream) try r.w.writeAll("\n");
    }
};

fn fields(jw: *std.json.Stringify, value: anytype) !void {
    inline for (comptime std.meta.fieldNames(@TypeOf(value))) |name| {
        try jw.objectField(name);
        try jw.write(@field(value, name));
    }
}

const testing = std.testing;

test "a chat request" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem = chat.Problem{};
    const r = try parse(a,
        \\{"model":"m","messages":[{"role":"user","content":"hi"},
        \\ {"role":"assistant","content":"","thinking":"hm","tool_calls":[{"function":{"name":"f","arguments":{"x":1.50}}}]},
        \\ {"role":"tool","tool_name":"f","content":"one"}],
        \\"tools":[{"type":"function","function":{"name":"f","parameters":{"n":1.50}}}],
        \\"options":{"temperature":0.25,"top_p":0.5,"top_k":3,"num_predict":12,"stop":["A"],"seed":8,"presence_penalty":0.5,"frequency_penalty":-1}}
    , .chat, &problem);
    try testing.expect(r.stream);
    try testing.expectEqual(.high, r.effort);
    try testing.expectEqual(12, r.max_tokens);
    try testing.expectEqual(0.25, r.sampling.temperature);
    try testing.expectEqual(0.5, r.sampling.top_p);
    try testing.expectEqual(3, r.sampling.top_k);
    try testing.expectEqual(8, r.sampling.seed.?);
    try testing.expectEqual(0.5, r.presence);
    try testing.expectEqual(-1, r.frequency);
    try testing.expectEqualStrings("A", r.stop[0]);
    try testing.expectEqualStrings(
        \\[{"role":"user","content":"hi"},{"role":"assistant","content":"","reasoning_content":"hm","tool_calls":[{"function":{"name":"f","arguments":{"x":1.50}}}]},{"role":"tool","content":"one"}]
    , try std.json.Stringify.valueAlloc(a, r.messages, .{}));
    try testing.expectEqual(1, r.tools.len);

    const off = try parse(a, "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"think\":false,\"stream\":false,\"options\":{\"num_predict\":-1}}", .chat, &problem);
    try testing.expect(!off.stream);
    try testing.expectEqual(.off, off.effort);
    try testing.expectEqual(1_000_000_000, off.max_tokens);
}

test "a generate request" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem = chat.Problem{};
    const r = try parse(a, "{\"prompt\":\"hi\",\"system\":\"be brief\",\"think\":true}", .generate, &problem);
    try testing.expect(r.stream and r.raw == null);
    try testing.expectEqual(.high, r.effort);
    try testing.expectEqualStrings(
        \\[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}]
    , try std.json.Stringify.valueAlloc(a, r.messages, .{}));
    const raw = try parse(a, "{\"prompt\":\"<x>hi\",\"raw\":true,\"stream\":false}", .generate, &problem);
    try testing.expectEqualStrings("<x>hi", raw.raw.?);
    try testing.expectEqual(0, raw.messages.len);
    try testing.expect(!raw.stream);
}

test "requests that cannot be honoured are refused" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for ([_]struct { Kind, []const u8 }{
        .{ .chat, "{}" },
        .{ .chat, "{\"messages\":[1]}" },
        .{ .chat, "{\"messages\":[{\"role\":\"user\",\"content\":\"x\",\"images\":[\"AA\"]}]}" },
        .{ .chat, "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"format\":\"json\"}" },
        .{ .chat, "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"options\":[]}" },
        .{ .chat, "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"think\":3}" },
        .{ .generate, "{}" },
        .{ .generate, "{\"prompt\":\"x\",\"suffix\":\"y\"}" },
        .{ .generate, "{\"prompt\":\"x\",\"raw\":1}" },
    }) |x| {
        var problem = chat.Problem{ .text = "" };
        try testing.expectError(error.InvalidRequest, parse(arena.allocator(), x[1], x[0], &problem));
        try testing.expect(problem.text.len > 0);
    }
}

fn sample(a: Allocator, w: *std.Io.Writer, kind: Kind, stream: bool) !void {
    var r = Reply{ .arena = a, .w = w, .kind = kind, .info = .{ .id = "1", .created = 0, .model = "m", .input_tokens = 3, .stream = stream } };
    try r.begin();
    try r.text(.reasoning, "hm");
    try r.text(.text, "Hey");
    if (kind == .chat) try r.call(.{ .id = "c1", .name = "f", .arguments = "{\"x\":1.50}" });
    try r.finish(.{ .cut = kind == .generate, .output_tokens = 4, .prompt_ns = 5, .eval_ns = 6 });
}

test "streams have one object per line" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.Io.Writer.Allocating = .init(a);
    try sample(a, &out.writer, .chat, true);
    try testing.expectEqualStrings(
        \\{"model":"m","created_at":"1970-01-01T00:00:00Z","message":{"role":"assistant","content":"","thinking":"hm"},"done":false}
        \\{"model":"m","created_at":"1970-01-01T00:00:00Z","message":{"role":"assistant","content":"Hey"},"done":false}
        \\{"model":"m","created_at":"1970-01-01T00:00:00Z","message":{"role":"assistant","content":"","tool_calls":[{"id":"c1","function":{"index":0,"name":"f","arguments":{"x":1.50}}}]},"done":false}
        \\{"model":"m","created_at":"1970-01-01T00:00:00Z","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","total_duration":11,"load_duration":0,"prompt_eval_count":3,"prompt_eval_duration":5,"eval_count":4,"eval_duration":6}
        \\
    , out.written());
    out.clearRetainingCapacity();
    try sample(a, &out.writer, .generate, true);
    try testing.expectEqualStrings(
        \\{"model":"m","created_at":"1970-01-01T00:00:00Z","response":"","thinking":"hm","done":false}
        \\{"model":"m","created_at":"1970-01-01T00:00:00Z","response":"Hey","done":false}
        \\{"model":"m","created_at":"1970-01-01T00:00:00Z","response":"","done":true,"done_reason":"length","total_duration":11,"load_duration":0,"prompt_eval_count":3,"prompt_eval_duration":5,"eval_count":4,"eval_duration":6}
        \\
    , out.written());
}

test "whole answers are one object" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.Io.Writer.Allocating = .init(a);
    try sample(a, &out.writer, .chat, false);
    try testing.expectEqualStrings(
        \\{"model":"m","created_at":"1970-01-01T00:00:00Z","message":{"role":"assistant","content":"Hey","thinking":"hm","tool_calls":[{"id":"c1","function":{"index":0,"name":"f","arguments":{"x":1.50}}}]},"done":true,"done_reason":"stop","total_duration":11,"load_duration":0,"prompt_eval_count":3,"prompt_eval_duration":5,"eval_count":4,"eval_duration":6}
    , out.written());
    out.clearRetainingCapacity();
    try sample(a, &out.writer, .generate, false);
    try testing.expectEqualStrings(
        \\{"model":"m","created_at":"1970-01-01T00:00:00Z","response":"Hey","thinking":"hm","done":true,"done_reason":"length","total_duration":11,"load_duration":0,"prompt_eval_count":3,"prompt_eval_duration":5,"eval_count":4,"eval_duration":6}
    , out.written());
}

test "the model list and errors" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    try testing.expectEqualStrings(
        \\{"models":[{"name":"m","model":"m","modified_at":"1970-01-01T00:00:00Z","size":0,"digest":"","details":{"parent_model":"","format":"gguf","family":"","families":[],"parameter_size":"","quantization_level":""}}]}
    , try tags(arena.allocator(), "m", 0));
    try testing.expectEqualStrings("{\"error\":\"no\"}", try errorBody(arena.allocator(), "no"));
}
