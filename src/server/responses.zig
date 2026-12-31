//! The Responses format, `POST /v1/responses`.
const std = @import("std");
const chat = @import("chat.zig");
const wire = @import("wire.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;

pub const content_type = "text/event-stream";

pub fn parse(arena: Allocator, body: []const u8, problem: *chat.Problem) !wire.Request {
    const f = try wire.read(arena, body, problem);
    const exact = try wire.readExact(arena, body, problem);
    // Without these the answer would silently be about something else.
    inline for (.{ "previous_response_id", "conversation", "prompt" }) |name| {
        if (f.get(name) != null) return f.fail(name ++ " is not supported, send the whole input");
    }
    if (try f.boolean("background", false)) return f.fail("background responses are not supported");
    if (try f.object("text")) |text| if (try text.object("format")) |format| {
        if (!format.is("type", "text")) return f.fail("only the text format is supported");
    };

    var turns = wire.Turns{ .arena = arena };
    if (try f.string("instructions")) |x| if (x.len > 0) try turns.message("system", .{ .string = x });
    switch (exact.get("input") orelse return f.fail("input is required")) {
        .string => |x| try turns.message("user", .{ .string = x }),
        .array => |items| {
            if (items.items.len == 0) return f.fail("input must not be empty");
            for (items.items) |x| try parseItem(arena, &turns, try wire.item(x, problem, "input item"));
        },
        else => return f.fail("input must be a string or a list of items"),
    }

    var tools: std.ArrayList(Value) = .empty;
    for (try exact.list("tools")) |x| {
        const t = try wire.item(x, problem, "tool");
        if (!t.is("type", "function")) return f.fail("only function tools are supported");
        try tools.append(arena, if (try t.object("function")) |nested| nested: {
            if (try nested.string("name") == null) return f.fail("a tool has no name");
            break :nested x;
        } else try wire.tool(arena, t, "parameters"));
    }
    if (f.get("tool_choice") != null) {
        if (f.is("tool_choice", "none")) tools = .empty else if (!f.is("tool_choice", "auto")) return f.fail("only the tool_choice values auto and none are supported");
    }

    var effort: chat.Effort = .high;
    if (try f.object("reasoning")) |r| effort = try r.effort("effort") orelse effort;
    return .{
        .messages = try turns.values(),
        .tools = tools.items,
        .effort = effort,
        .max_tokens = try f.limit("max_output_tokens"),
        .sampling = try f.sampling(),
        .presence = try f.presence(),
        .frequency = try f.frequency(),
        .state_strength = try f.stateStrength(),
        .stop = try f.stops(arena, "stop"),
        .stream = try f.boolean("stream", false),
    };
}

fn parseItem(arena: Allocator, turns: *wire.Turns, f: wire.Fields) !void {
    const kind = try f.string("type") orelse "message";
    if (std.mem.eql(u8, kind, "message")) {
        const role = try f.string("role") orelse return f.fail("a message has no role");
        const content = f.get("content") orelse return f.fail("a message has no content");
        const text = try chat.contentText(arena, content, f.problem);
        if (std.mem.eql(u8, role, "assistant")) {
            const last = turns.list.getLastOrNull();
            if (last != null and last.?.text.items.len > 0) _ = try turns.assistant();
            return turns.say(text);
        }
        for ([_][]const u8{ "user", "system", "developer" }) |known| {
            if (std.mem.eql(u8, role, known)) return turns.message(known, .{ .string = text });
        }
        return f.fail("unsupported message role");
    }
    if (std.mem.eql(u8, kind, "function_call")) {
        const id = try f.string("call_id") orelse return f.fail("a function_call has no call_id");
        const name = try f.string("name") orelse return f.fail("a function_call has no name");
        return turns.call(id, name, .{ .string = try f.string("arguments") orelse "" });
    }
    if (std.mem.eql(u8, kind, "function_call_output")) {
        const id = try f.string("call_id") orelse return f.fail("a function_call_output has no call_id");
        const result = f.get("output") orelse return f.fail("a function_call_output has no output");
        return turns.result(id, .{ .string = try chat.contentText(arena, result, f.problem) });
    }
    if (std.mem.eql(u8, kind, "reasoning")) {
        for (try f.list("summary")) |x| {
            const s = try wire.item(x, f.problem, "summary part");
            try turns.think(try s.string("text") orelse "");
        }
        return;
    }
    return f.fail("unsupported input item type");
}

const Item = struct {
    part: wire.Part,
    id: []const u8,
    status: []const u8,
    /// Its contents are only announced by later events.
    bare: bool = false,

    pub fn jsonStringify(i: Item, jw: anytype) !void {
        const text = i.part.text.items;
        switch (i.part.kind) {
            .reasoning => if (i.bare) try jw.write(.{ .type = "reasoning", .id = i.id, .summary = wire.NO_ITEMS }) else try jw.write(.{ .type = "reasoning", .id = i.id, .summary = .{summary(text)} }),
            .text => if (i.bare)
                try jw.write(.{ .type = "message", .id = i.id, .role = "assistant", .status = i.status, .content = wire.NO_ITEMS })
            else
                try jw.write(.{ .type = "message", .id = i.id, .role = "assistant", .status = i.status, .content = .{output(text)} }),
            .call => try jw.write(.{
                .type = "function_call",
                .id = i.id,
                .call_id = i.part.call.id,
                .name = i.part.call.name,
                .arguments = if (i.bare) "" else i.part.call.arguments,
                .status = i.status,
            }),
        }
    }
};

const Summary = struct { type: []const u8 = "summary_text", text: []const u8 };
const Output = struct { type: []const u8 = "output_text", text: []const u8, annotations: [0]u32 = wire.NO_ITEMS };

fn summary(text: []const u8) Summary {
    return .{ .text = text };
}
fn output(text: []const u8) Output {
    return .{ .text = text };
}

const Usage = struct {
    input_tokens: usize,
    input_tokens_details: struct { cached_tokens: usize },
    output_tokens: usize,
    output_tokens_details: struct { reasoning_tokens: usize },
    total_tokens: usize,
};

pub const Reply = struct {
    arena: Allocator,
    w: *std.Io.Writer,
    info: wire.Info,
    parts: wire.Parts = .{},
    /// The last part still grows.
    open: bool = false,
    sequence: usize = 0,

    pub fn begin(r: *Reply) !void {
        if (!r.info.stream) return;
        try r.send("response.created", .{ .response = try r.response("in_progress", null, null) });
        try r.send("response.in_progress", .{ .response = try r.response("in_progress", null, null) });
    }

    pub fn text(r: *Reply, kind: wire.Kind, delta: []const u8) !void {
        const t = try r.parts.take(r.arena, kind, delta) orelse return;
        if (!r.parts.grows(kind)) try r.start(.{ .kind = kind });
        try r.parts.last().?.text.appendSlice(r.arena, t);
        const i = r.index();
        const id = try r.itemId(i);
        if (kind == .reasoning) {
            try r.send("response.reasoning_summary_text.delta", .{ .item_id = id, .output_index = i, .summary_index = 0, .delta = t });
        } else try r.send("response.output_text.delta", .{ .item_id = id, .output_index = i, .content_index = 0, .delta = t, .logprobs = wire.NO_ITEMS });
    }

    pub fn call(r: *Reply, c: wire.Call) !void {
        try r.start(.{ .kind = .call, .call = c });
        const i = r.index();
        try r.send("response.function_call_arguments.delta", .{ .item_id = try r.itemId(i), .output_index = i, .delta = c.arguments });
        try r.close("completed");
    }

    pub fn finish(r: *Reply, o: wire.Outcome) !void {
        const status = if (o.cut) "incomplete" else "completed";
        if (!r.parts.has(.text) and !r.parts.has(.call)) try r.start(.{ .kind = .text });
        try r.close(status);
        const done = try r.response(status, o, null);
        if (!r.info.stream) return wire.json(r.arena, r.w, done);
        try r.send(if (o.cut) "response.incomplete" else "response.completed", .{ .response = done });
    }

    /// Ends a stream that cannot be completed.
    pub fn fail(r: *Reply, message: []const u8) !void {
        try r.send("response.failed", .{ .response = try r.response("failed", null, message) });
    }

    fn index(r: *const Reply) usize {
        return r.parts.list.items.len - 1;
    }

    fn itemId(r: *const Reply, i: usize) ![]const u8 {
        const prefix = switch (r.parts.list.items[i].kind) {
            .reasoning => "rs",
            .text => "msg",
            .call => "fc",
        };
        return std.fmt.allocPrint(r.arena, "{s}_{s}_{d}", .{ prefix, r.info.id, i });
    }

    fn start(r: *Reply, part: wire.Part) !void {
        try r.close("completed");
        try r.parts.add(r.arena, part);
        r.open = true;
        const i = r.index();
        const id = try r.itemId(i);
        try r.send("response.output_item.added", .{ .output_index = i, .item = Item{ .part = part, .id = id, .status = "in_progress", .bare = true } });
        switch (part.kind) {
            .reasoning => try r.send("response.reasoning_summary_part.added", .{ .item_id = id, .output_index = i, .summary_index = 0, .part = summary("") }),
            .text => try r.send("response.content_part.added", .{ .item_id = id, .output_index = i, .content_index = 0, .part = output("") }),
            .call => {},
        }
    }

    fn close(r: *Reply, status: []const u8) !void {
        if (!r.open) return;
        r.open = false;
        const i = r.index();
        const id = try r.itemId(i);
        const part = r.parts.list.items[i];
        const all = part.text.items;
        switch (part.kind) {
            .reasoning => {
                try r.send("response.reasoning_summary_text.done", .{ .item_id = id, .output_index = i, .summary_index = 0, .text = all });
                try r.send("response.reasoning_summary_part.done", .{ .item_id = id, .output_index = i, .summary_index = 0, .part = summary(all) });
            },
            .text => {
                try r.send("response.output_text.done", .{ .item_id = id, .output_index = i, .content_index = 0, .text = all, .logprobs = wire.NO_ITEMS });
                try r.send("response.content_part.done", .{ .item_id = id, .output_index = i, .content_index = 0, .part = output(all) });
            },
            .call => try r.send("response.function_call_arguments.done", .{ .item_id = id, .output_index = i, .name = part.call.name, .arguments = part.call.arguments }),
        }
        try r.send("response.output_item.done", .{ .output_index = i, .item = Item{ .part = part, .id = id, .status = status } });
    }

    /// An event that starts with its type and number, followed by the fields of `data`.
    fn send(r: *Reply, name: []const u8, data: anytype) !void {
        if (!r.info.stream) return;
        try wire.event(r.arena, r.w, name, Numbered(@TypeOf(data)){ .name = name, .sequence = r.sequence, .data = data });
        r.sequence += 1;
    }

    fn response(r: *const Reply, status: []const u8, outcome: ?wire.Outcome, message: ?[]const u8) !Response {
        const items = try r.arena.alloc(Item, r.parts.list.items.len);
        for (items, r.parts.list.items, 0..) |*x, part, i| x.* = .{
            .part = part,
            .id = try r.itemId(i),
            // Only what the limit cut off is incomplete.
            .status = if (part.kind == .text and i + 1 == items.len) status else "completed",
        };
        return .{
            .id = try std.fmt.allocPrint(r.arena, "resp_{s}", .{r.info.id}),
            .created_at = r.info.created,
            .status = status,
            .model = r.info.model,
            .output = items,
            .@"error" = if (message) |m| .{ .message = m } else null,
            .incomplete_details = if (outcome != null and outcome.?.cut) .{} else null,
            .usage = if (outcome) |o| .{
                .input_tokens = r.info.input_tokens,
                .input_tokens_details = .{ .cached_tokens = o.cached_tokens },
                .output_tokens = o.output_tokens,
                .output_tokens_details = .{ .reasoning_tokens = o.reasoning_tokens },
                .total_tokens = r.info.input_tokens + o.output_tokens,
            } else null,
        };
    }
};

const Response = struct {
    id: []const u8,
    object: []const u8 = "response",
    created_at: i64,
    status: []const u8,
    model: []const u8,
    output: []const Item,
    @"error": ?struct { code: []const u8 = "server_error", message: []const u8 },
    incomplete_details: ?struct { reason: []const u8 = "max_output_tokens" },
    usage: ?Usage,
};

fn Numbered(comptime T: type) type {
    return struct {
        name: []const u8,
        sequence: usize,
        data: T,

        pub fn jsonStringify(n: @This(), jw: anytype) !void {
            try jw.beginObject();
            try jw.objectField("type");
            try jw.write(n.name);
            try jw.objectField("sequence_number");
            try jw.write(n.sequence);
            inline for (comptime std.meta.fieldNames(T)) |field| {
                try jw.objectField(field);
                try jw.write(@field(n.data, field));
            }
            try jw.endObject();
        }
    };
}

const testing = std.testing;

test "a string input with instructions and options" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var problem = chat.Problem{};
    const r = try parse(arena.allocator(),
        \\{"model":"m","input":"hi","instructions":"be brief","max_output_tokens":40,"temperature":0.5,"top_p":0.9,"top_k":7,"seed":3,"stop":"END","reasoning":{"effort":"low"},"stream":true}
    , &problem);
    try testing.expectEqual(2, r.messages.len);
    try testing.expectEqualStrings("system", r.messages[0].object.get("role").?.string);
    try testing.expectEqualStrings("be brief", r.messages[0].object.get("content").?.string);
    try testing.expectEqualStrings("hi", r.messages[1].object.get("content").?.string);
    try testing.expectEqual(40, r.max_tokens);
    try testing.expectEqual(0.5, r.sampling.temperature);
    try testing.expectEqual(7, r.sampling.top_k);
    try testing.expectEqual(3, r.sampling.seed.?);
    try testing.expectEqualStrings("END", r.stop[0]);
    try testing.expectEqual(.low, r.effort);
    try testing.expect(r.stream);
    const plain = try parse(arena.allocator(), "{\"input\":\"hi\",\"reasoning\":null}", &problem);
    try testing.expectEqual(.high, plain.effort);
    try testing.expectEqual(1_000_000_000, plain.max_tokens);
    try testing.expect(!plain.stream);
}

test "input items become turns and both tool forms are accepted" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem = chat.Problem{};
    const r = try parse(a,
        \\{"input":[
        \\ {"role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_text","text":"b"}]},
        \\ {"type":"reasoning","id":"rs","summary":[{"type":"summary_text","text":"hm"}]},
        \\ {"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]},
        \\ {"type":"function_call","call_id":"c1","name":"f","arguments":"{\"x\":1.50}"},
        \\ {"type":"function_call","call_id":"c2","name":"g","arguments":""},
        \\ {"type":"function_call_output","call_id":"c1","output":"one"},
        \\ {"type":"function_call_output","call_id":"c2","output":[{"type":"input_text","text":"two"}]}],
        \\"tools":[{"type":"function","name":"f","description":"d","parameters":{"n":1.50},"strict":true},
        \\ {"type":"function","function":{"name":"g"}}]}
    , &problem);
    const text = try std.json.Stringify.valueAlloc(a, r.messages, .{});
    try testing.expectEqualStrings(
        \\[{"role":"user","content":"ab"},{"role":"assistant","content":"ok","reasoning_content":"hm","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\":1.50}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":""}}]},{"role":"tool","content":"one","tool_call_id":"c1"},{"role":"tool","content":"two","tool_call_id":"c2"}]
    , text);
    try testing.expectEqualStrings(
        \\[{"type":"function","function":{"name":"f","description":"d","parameters":{"n":1.50}}},{"type":"function","function":{"name":"g"}}]
    , try std.json.Stringify.valueAlloc(a, r.tools, .{}));
}

test "requests that cannot be honoured are refused" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{
        "{}",
        "[]",
        "{",
        "{\"input\":[]}",
        "{\"input\":5}",
        "{\"input\":[5]}",
        "{\"input\":\"x\",\"previous_response_id\":\"resp_1\"}",
        "{\"input\":\"x\",\"tools\":[{\"type\":\"web_search\"}]}",
        "{\"input\":\"x\",\"tool_choice\":\"required\"}",
        "{\"input\":\"x\",\"reasoning\":{\"effort\":\"huge\"}}",
        "{\"input\":\"x\",\"max_output_tokens\":-1}",
        "{\"input\":\"x\",\"text\":{\"format\":{\"type\":\"json_schema\"}}}",
        "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\"}]}]}",
        "{\"input\":[{\"type\":\"function_call\",\"name\":\"f\"}]}",
    }) |body| {
        var problem = chat.Problem{ .text = "" };
        try testing.expectError(error.InvalidRequest, parse(arena.allocator(), body, &problem));
        try testing.expect(problem.text.len > 0);
    }
}

fn sample(a: Allocator, stream: bool, w: *std.Io.Writer, cut: bool) !void {
    var r = Reply{ .arena = a, .w = w, .info = .{ .id = "1", .created = 5, .model = "m", .input_tokens = 3, .stream = stream } };
    try r.begin();
    try r.text(.reasoning, "hm");
    try r.text(.text, "He");
    try r.text(.text, "y");
    if (!cut) {
        try r.call(.{ .id = "c1", .name = "f", .arguments = "{\"x\":1}" });
        try r.text(.text, "\n");
        try r.call(.{ .id = "c2", .name = "g", .arguments = "{}" });
    }
    try r.finish(.{ .cut = cut, .output_tokens = 4, .reasoning_tokens = 1, .cached_tokens = 2 });
}

test "a whole response" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.Io.Writer.Allocating = .init(a);
    try sample(a, false, &out.writer, false);
    try testing.expectEqualStrings(
        \\{"id":"resp_1","object":"response","created_at":5,"status":"completed","model":"m","output":[{"type":"reasoning","id":"rs_1_0","summary":[{"type":"summary_text","text":"hm"}]},{"type":"message","id":"msg_1_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hey","annotations":[]}]},{"type":"function_call","id":"fc_1_2","call_id":"c1","name":"f","arguments":"{\"x\":1}","status":"completed"},{"type":"function_call","id":"fc_1_3","call_id":"c2","name":"g","arguments":"{}","status":"completed"}],"error":null,"incomplete_details":null,"usage":{"input_tokens":3,"input_tokens_details":{"cached_tokens":2},"output_tokens":4,"output_tokens_details":{"reasoning_tokens":1},"total_tokens":7}}
    , out.written());
}

test "an answer without text has an empty message and a limit makes it incomplete" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.Io.Writer.Allocating = .init(a);
    var r = Reply{ .arena = a, .w = &out.writer, .info = .{ .id = "1", .created = 5, .model = "m", .input_tokens = 3, .stream = false } };
    try r.finish(.{ .cut = true });
    const v = try std.json.parseFromSliceLeaky(Value, a, out.written(), .{});
    try testing.expectEqualStrings("incomplete", v.object.get("status").?.string);
    try testing.expectEqualStrings("max_output_tokens", v.object.get("incomplete_details").?.object.get("reason").?.string);
    const only = v.object.get("output").?.array.items;
    try testing.expectEqual(1, only.len);
    try testing.expectEqualStrings("incomplete", only[0].object.get("status").?.string);
    try testing.expectEqualStrings("", only[0].object.get("content").?.array.items[0].object.get("text").?.string);
}

test "a streamed response" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.Io.Writer.Allocating = .init(a);
    try sample(a, true, &out.writer, false);
    const names = [_][]const u8{
        "response.created",                       "response.in_progress",
        "response.output_item.added",             "response.reasoning_summary_part.added",
        "response.reasoning_summary_text.delta",  "response.reasoning_summary_text.done",
        "response.reasoning_summary_part.done",   "response.output_item.done",
        "response.output_item.added",             "response.content_part.added",
        "response.output_text.delta",             "response.output_text.delta",
        "response.output_text.done",              "response.content_part.done",
        "response.output_item.done",              "response.output_item.added",
        "response.function_call_arguments.delta", "response.function_call_arguments.done",
        "response.output_item.done",              "response.output_item.added",
        "response.function_call_arguments.delta", "response.function_call_arguments.done",
        "response.output_item.done",              "response.completed",
    };
    var events = std.mem.splitSequence(u8, out.written(), "\n\n");
    for (names, 0..) |name, i| {
        const e = events.next().?;
        const data = std.mem.indexOf(u8, e, "\ndata: ").?;
        try testing.expectEqualStrings(name, e["event: ".len..data]);
        const v = try std.json.parseFromSliceLeaky(Value, a, e[data + "\ndata: ".len ..], .{});
        try testing.expectEqualStrings(name, v.object.get("type").?.string);
        try testing.expectEqual(@as(i64, @intCast(i)), v.object.get("sequence_number").?.integer);
        if (i == 0) try testing.expectEqual(.null, std.meta.activeTag(v.object.get("response").?.object.get("usage").?));
        if (i + 1 == names.len) try testing.expectEqual(4, v.object.get("response").?.object.get("output").?.array.items.len);
    }
    try testing.expectEqualStrings("", events.next().?);

    out.clearRetainingCapacity();
    try sample(a, true, &out.writer, true);
    try testing.expect(std.mem.indexOf(u8, out.written(), "event: response.incomplete\n") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "response.completed") == null);
}

test "a stream that fails says so" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var out: std.Io.Writer.Allocating = .init(arena.allocator());
    var r = Reply{ .arena = arena.allocator(), .w = &out.writer, .info = .{ .id = "1", .created = 5, .model = "m", .input_tokens = 3, .stream = true } };
    try r.fail("broken");
    try testing.expect(std.mem.startsWith(u8, out.written(), "event: response.failed\ndata: "));
    try testing.expect(std.mem.indexOf(u8, out.written(), "\"error\":{\"code\":\"server_error\",\"message\":\"broken\"}") != null);
}
