//! The Anthropic Messages format, `POST /v1/messages`.
const std = @import("std");
const chat = @import("chat.zig");
const wire = @import("wire.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;

pub const content_type = "text/event-stream";

pub fn parse(arena: Allocator, body: []const u8, problem: *chat.Problem) !wire.Request {
    const f = try wire.read(arena, body, problem);
    const exact = try wire.readExact(arena, body, problem);

    var turns = wire.Turns{ .arena = arena };
    if (f.get("system")) |x| {
        const text = try chat.contentText(arena, x, problem);
        if (text.len > 0) try turns.message("system", .{ .string = text });
    }
    const messages = try exact.list("messages");
    if (messages.len == 0) return f.fail("messages must be a non-empty list");
    for (messages) |x| try parseMessage(arena, &turns, try wire.item(x, problem, "message"));

    var tools: std.ArrayList(Value) = .empty;
    for (try exact.list("tools")) |x| {
        const t = try wire.item(x, problem, "tool");
        if (t.get("type") != null and !t.is("type", "custom")) return f.fail("only custom tools are supported");
        try tools.append(arena, try wire.tool(arena, t, "input_schema"));
    }
    if (try f.object("tool_choice")) |c| {
        if (c.is("type", "none")) tools = .empty else if (!c.is("type", "auto")) return f.fail("only the tool_choice types auto and none are supported");
    }

    // In this format an answer has no thinking unless the request asks for it.
    var effort: chat.Effort = .off;
    var budget: ?usize = null;
    if (try f.object("thinking")) |k| {
        if (k.is("type", "enabled") or k.is("type", "adaptive")) {
            effort = .high;
            budget = try k.count("budget_tokens");
        } else if (!k.is("type", "disabled")) return f.fail("the thinking type must be enabled, adaptive or disabled");
    }
    return .{
        .messages = try turns.values(),
        .tools = tools.items,
        .effort = effort,
        .reasoning_budget = budget,
        .max_tokens = try f.limit("max_tokens"),
        .sampling = try f.sampling(),
        .stop = try f.stops(arena, "stop_sequences"),
        .stream = try f.boolean("stream", false),
    };
}

fn parseMessage(arena: Allocator, turns: *wire.Turns, f: wire.Fields) !void {
    const user = f.is("role", "user");
    if (!user and !f.is("role", "assistant")) return f.fail("a message role must be user or assistant");
    if (!user) _ = try turns.assistant();
    const content = f.get("content") orelse return f.fail("a message has no content");
    if (content == .string) return if (user) turns.message("user", content) else turns.say(content.string);
    var text: std.ArrayList(u8) = .empty;
    for (try f.list("content")) |x| {
        const b = try wire.item(x, f.problem, "content block");
        const kind = try b.string("type") orelse return f.fail("a content block has no type");
        if (std.mem.eql(u8, kind, "text")) {
            const s = try b.string("text") orelse return f.fail("a text block has no text");
            if (user) try text.appendSlice(arena, s) else try turns.say(s);
        } else if (user and std.mem.eql(u8, kind, "tool_result")) {
            if (text.items.len > 0) try turns.message("user", .{ .string = try text.toOwnedSlice(arena) });
            const id = try b.string("tool_use_id") orelse return f.fail("a tool_result has no tool_use_id");
            try turns.result(id, .{ .string = try chat.contentText(arena, b.get("content") orelse .null, f.problem) });
        } else if (!user and std.mem.eql(u8, kind, "tool_use")) {
            const id = try b.string("id") orelse return f.fail("a tool_use has no id");
            const name = try b.string("name") orelse return f.fail("a tool_use has no name");
            try turns.call(id, name, b.get("input") orelse .null);
        } else if (!user and std.mem.eql(u8, kind, "thinking")) {
            try turns.think(try b.string("thinking") orelse "");
        } else if (user or !std.mem.eql(u8, kind, "redacted_thinking")) return f.fail("unsupported content block type");
    }
    if (text.items.len > 0) try turns.message("user", .{ .string = text.items });
}

/// The body of a reply that is an error.
pub fn errorBody(arena: Allocator, status: std.http.Status, message: []const u8) ![]u8 {
    return std.json.Stringify.valueAlloc(arena, failure(status, message), .{});
}

const Failure = struct {
    type: []const u8 = "error",
    @"error": struct { type: []const u8, message: []const u8 },
};

fn failure(status: std.http.Status, message: []const u8) Failure {
    return .{ .@"error" = .{ .message = message, .type = switch (status) {
        .not_found => "not_found_error",
        .service_unavailable => "overloaded_error",
        else => if (status.class() == .client_error) "invalid_request_error" else "api_error",
    } } };
}

const Block = struct {
    part: wire.Part,

    pub fn jsonStringify(b: Block, jw: anytype) !void {
        const text = b.part.text.items;
        switch (b.part.kind) {
            .reasoning => try jw.write(.{ .type = "thinking", .thinking = text, .signature = "" }),
            .text => try jw.write(.{ .type = "text", .text = text }),
            .call => try jw.write(.{ .type = "tool_use", .id = b.part.call.id, .name = b.part.call.name, .input = wire.Raw{ .text = b.part.call.arguments } }),
        }
    }
};

const Message = struct {
    id: []const u8,
    type: []const u8 = "message",
    role: []const u8 = "assistant",
    model: []const u8,
    content: []const Block,
    stop_reason: ?[]const u8 = null,
    stop_sequence: ?[]const u8 = null,
    usage: struct { input_tokens: usize, output_tokens: usize },
};

pub const Reply = struct {
    arena: Allocator,
    w: *std.Io.Writer,
    info: wire.Info,
    parts: wire.Parts = .{},
    /// The last part still grows.
    open: bool = false,

    pub fn begin(r: *Reply) !void {
        if (!r.info.stream) return;
        try r.send("message_start", .{ .type = "message_start", .message = try r.message(.{}) });
    }

    pub fn text(r: *Reply, kind: wire.Kind, delta: []const u8) !void {
        const t = try r.parts.take(r.arena, kind, delta) orelse return;
        if (!r.parts.grows(kind)) try r.start(.{ .kind = kind });
        try r.parts.last().?.text.appendSlice(r.arena, t);
        if (kind == .reasoning) try r.change(.{ .type = "thinking_delta", .thinking = t }) else try r.change(.{ .type = "text_delta", .text = t });
    }

    pub fn call(r: *Reply, c: wire.Call) !void {
        try r.start(.{ .kind = .call, .call = c });
        try r.change(.{ .type = "input_json_delta", .partial_json = c.arguments });
        try r.close();
    }

    pub fn finish(r: *Reply, o: wire.Outcome) !void {
        if (r.parts.list.items.len == 0) try r.start(.{ .kind = .text });
        try r.close();
        var m = try r.message(o);
        if (o.cut) {
            m.stop_reason = "max_tokens";
        } else if (o.stop) |s| {
            m.stop_reason = "stop_sequence";
            m.stop_sequence = s;
        } else m.stop_reason = if (r.parts.has(.call)) "tool_use" else "end_turn";
        if (!r.info.stream) return wire.json(r.arena, r.w, m);
        try r.send("message_delta", .{
            .type = "message_delta",
            .delta = .{ .stop_reason = m.stop_reason, .stop_sequence = m.stop_sequence },
            .usage = m.usage,
        });
        try r.send("message_stop", .{ .type = "message_stop" });
    }

    /// Ends a stream that cannot be completed.
    pub fn fail(r: *Reply, text_: []const u8) !void {
        try r.send("error", failure(.internal_server_error, text_));
    }

    fn message(r: *const Reply, o: wire.Outcome) !Message {
        const blocks = try r.arena.alloc(Block, r.parts.list.items.len);
        for (blocks, r.parts.list.items) |*b, part| b.* = .{ .part = part };
        return .{
            .id = try std.fmt.allocPrint(r.arena, "msg_{s}", .{r.info.id}),
            .model = r.info.model,
            .content = blocks,
            .usage = .{ .input_tokens = r.info.input_tokens, .output_tokens = o.output_tokens },
        };
    }

    fn start(r: *Reply, part: wire.Part) !void {
        try r.close();
        try r.parts.add(r.arena, part);
        r.open = true;
        // The input of a call follows in deltas.
        var bare = part;
        if (part.kind == .call) bare.call.arguments = "{}";
        try r.send("content_block_start", .{ .type = "content_block_start", .index = r.parts.list.items.len - 1, .content_block = Block{ .part = bare } });
    }

    fn change(r: *Reply, delta: anytype) !void {
        try r.send("content_block_delta", .{ .type = "content_block_delta", .index = r.parts.list.items.len - 1, .delta = delta });
    }

    fn close(r: *Reply) !void {
        if (!r.open) return;
        r.open = false;
        try r.send("content_block_stop", .{ .type = "content_block_stop", .index = r.parts.list.items.len - 1 });
    }

    fn send(r: *Reply, name: []const u8, value: anytype) !void {
        if (r.info.stream) try wire.event(r.arena, r.w, name, value);
    }
};

const testing = std.testing;

test "system text, options and thinking" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem = chat.Problem{};
    const r = try parse(a,
        \\{"model":"m","system":"be brief","messages":[{"role":"user","content":"hi"}],"max_tokens":9,"stop_sequences":["A","B"],"temperature":0,"top_p":0.5,"top_k":4,"thinking":{"type":"enabled","budget_tokens":2048},"stream":true}
    , &problem);
    try testing.expectEqualStrings(
        \\[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}]
    , try std.json.Stringify.valueAlloc(a, r.messages, .{}));
    try testing.expectEqual(9, r.max_tokens);
    try testing.expectEqual(2, r.stop.len);
    try testing.expectEqualStrings("B", r.stop[1]);
    try testing.expectEqual(0, r.sampling.temperature);
    try testing.expectEqual(4, r.sampling.top_k);
    try testing.expectEqual(.high, r.effort);
    try testing.expectEqual(2048, r.reasoning_budget.?);
    try testing.expect(r.stream);

    const blocks = try parse(a,
        \\{"system":[{"type":"text","text":"a"},{"type":"text","text":"b","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"}}
    , &problem);
    try testing.expectEqualStrings("ab", blocks.messages[0].object.get("content").?.string);
    try testing.expectEqual(.off, blocks.effort);
    try testing.expect(!blocks.stream);
}

test "content blocks become turns and tools keep their schemas" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem = chat.Problem{};
    const r = try parse(a,
        \\{"max_tokens":9,"messages":[
        \\ {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
        \\ {"role":"assistant","content":[{"type":"thinking","thinking":"hm","signature":""},{"type":"text","text":"ok"},{"type":"tool_use","id":"t1","name":"f","input":{"x":1.50}},{"type":"tool_use","id":"t2","name":"g","input":{}}]},
        \\ {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"one"},{"type":"tool_result","tool_use_id":"t2","content":[{"type":"text","text":"two"}]},{"type":"text","text":"go on"}]}],
        \\"tools":[{"name":"f","description":"d","input_schema":{"type":"object","maximum":1.50}}]}
    , &problem);
    try testing.expectEqualStrings(
        \\[{"role":"user","content":"ab"},{"role":"assistant","content":"ok","reasoning_content":"hm","tool_calls":[{"id":"t1","type":"function","function":{"name":"f","arguments":{"x":1.50}}},{"id":"t2","type":"function","function":{"name":"g","arguments":{}}}]},{"role":"tool","content":"one","tool_call_id":"t1"},{"role":"tool","content":"two","tool_call_id":"t2"},{"role":"user","content":"go on"}]
    , try std.json.Stringify.valueAlloc(a, r.messages, .{}));
    try testing.expectEqualStrings(
        \\[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","maximum":1.50}}}]
    , try std.json.Stringify.valueAlloc(a, r.tools, .{}));
}

test "messages that cannot be honoured are refused" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{
        "nonsense",
        "{}",
        "{\"messages\":[]}",
        "{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}",
        "{\"messages\":[{\"role\":\"user\"}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\"}]}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_use\",\"id\":\"a\",\"name\":\"f\"}]}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tool_choice\":{\"type\":\"any\"}}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"type\":\"web_search_20250305\",\"name\":\"web_search\"}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop_sequences\":[\"\"]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"thinking\":{\"type\":\"maybe\"}}",
    }) |body| {
        var problem = chat.Problem{ .text = "" };
        try testing.expectError(error.InvalidRequest, parse(arena.allocator(), body, &problem));
        try testing.expect(problem.text.len > 0);
    }
}

test "errors have their own envelope" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for ([_]struct { std.http.Status, []const u8 }{
        .{ .bad_request, "invalid_request_error" },
        .{ .payload_too_large, "invalid_request_error" },
        .{ .not_found, "not_found_error" },
        .{ .service_unavailable, "overloaded_error" },
        .{ .internal_server_error, "api_error" },
    }) |x| {
        const want = try std.fmt.allocPrint(arena.allocator(), "{{\"type\":\"error\",\"error\":{{\"type\":\"{s}\",\"message\":\"no\"}}}}", .{x[1]});
        try testing.expectEqualStrings(want, try errorBody(arena.allocator(), x[0], "no"));
    }
}

fn sample(a: Allocator, stream: bool, w: *std.Io.Writer) !void {
    var r = Reply{ .arena = a, .w = w, .info = .{ .id = "1", .created = 5, .model = "m", .input_tokens = 3, .stream = stream } };
    try r.begin();
    try r.text(.reasoning, "hm");
    try r.text(.text, "Hey");
    try r.call(.{ .id = "c1", .name = "f", .arguments = "{\"x\":1.50}" });
    try r.text(.text, "\n");
    try r.finish(.{ .output_tokens = 4 });
}

test "a whole message" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var out: std.Io.Writer.Allocating = .init(arena.allocator());
    try sample(arena.allocator(), false, &out.writer);
    try testing.expectEqualStrings(
        \\{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"thinking","thinking":"hm","signature":""},{"type":"text","text":"Hey"},{"type":"tool_use","id":"c1","name":"f","input":{"x":1.50}}],"stop_reason":"tool_use","stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":4}}
    , out.written());
}

test "a streamed message" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var out: std.Io.Writer.Allocating = .init(arena.allocator());
    try sample(arena.allocator(), true, &out.writer);
    try testing.expectEqualStrings(
        \\event: message_start
        \\data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":0}}}
        \\
        \\event: content_block_start
        \\data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}
        \\
        \\event: content_block_delta
        \\data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hm"}}
        \\
        \\event: content_block_stop
        \\data: {"type":"content_block_stop","index":0}
        \\
        \\event: content_block_start
        \\data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}
        \\
        \\event: content_block_delta
        \\data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hey"}}
        \\
        \\event: content_block_stop
        \\data: {"type":"content_block_stop","index":1}
        \\
        \\event: content_block_start
        \\data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"c1","name":"f","input":{}}}
        \\
        \\event: content_block_delta
        \\data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"x\":1.50}"}}
        \\
        \\event: content_block_stop
        \\data: {"type":"content_block_stop","index":2}
        \\
        \\event: message_delta
        \\data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":3,"output_tokens":4}}
        \\
        \\event: message_stop
        \\data: {"type":"message_stop"}
        \\
        \\
    , out.written());
}

test "stop reasons" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]struct { wire.Outcome, []const u8 }{
        .{ .{}, "\"stop_reason\":\"end_turn\",\"stop_sequence\":null" },
        .{ .{ .cut = true }, "\"stop_reason\":\"max_tokens\",\"stop_sequence\":null" },
        .{ .{ .stop = "END" }, "\"stop_reason\":\"stop_sequence\",\"stop_sequence\":\"END\"" },
    }) |x| {
        var out: std.Io.Writer.Allocating = .init(a);
        var r = Reply{ .arena = a, .w = &out.writer, .info = .{ .id = "1", .created = 5, .model = "m", .input_tokens = 3, .stream = false } };
        try r.finish(x[0]);
        try testing.expect(std.mem.indexOf(u8, out.written(), x[1]) != null);
        try testing.expect(std.mem.indexOf(u8, out.written(), "\"content\":[{\"type\":\"text\",\"text\":\"\"}]") != null);
    }
}
