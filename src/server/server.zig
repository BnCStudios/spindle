//! HTTP server for one loaded model, with the OpenAI, Anthropic and Ollama request formats.
//!
//! All formats share one path: a request becomes a `Job`, and a `Generation` passes the text, reasoning and calls of its
//! answer to the `Format` that the request came in.
//!
//! Each connection has its own thread. Up to `Model.places` requests are generated at the same time, others wait in arrival
//! order; `/health` and the model lists answer immediately. Prompt prefixes shared with earlier requests are reused through
//! state checkpoints, and requests that arrive together evaluate a shared prefix once.
const std = @import("std");
const engine = @import("../models/deltanet_moe.zig");
const sampler = @import("../text/sampler.zig");
const chat = @import("chat.zig");
const wire = @import("wire.zig");
const responses = @import("responses.zig");
const anthropic = @import("anthropic.zig");
const ollama = @import("ollama.zig");
const Fields = wire.Fields;
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const Io = std.Io;

pub const Options = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 18089,
    alias: []const u8 = "local",
    /// Reasoning tokens after which the answer is forced to begin. A request can lower it with `reasoning_budget`.
    reasoning_budget: usize = std.math.maxInt(usize),
    /// Generation stops after this long, so that an abandoned request cannot keep its place.
    max_seconds: u32 = 600,
};

const MAX_BODY = 32 << 20;
const MAX_CONNECTIONS = 128;
const MAX_QUEUE = 64;

const Server = struct {
    gpa: Allocator,
    io: Io,
    model: *engine.Model,
    o: Options,
    controls: chat.Controls,
    connections: std.atomic.Value(u32) = .init(0),
    counter: std.atomic.Value(u64) = .init(1),
    lock: Io.Mutex = .init,
    turn: Io.Condition = .init,
    tickets: u64 = 0,
    finished: u64 = 0,
    /// One request at a time, under `lock`.
    log: *Io.Writer,

    /// Waits until the model has a place for this request.
    fn acquire(s: *Server) !void {
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        if (s.tickets - s.finished >= MAX_QUEUE) return error.Busy;
        const mine = s.tickets;
        s.tickets += 1;
        while (mine >= s.finished + s.model.places) s.turn.waitUncancelable(s.io, &s.lock);
    }
    fn release(s: *Server) void {
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        s.finished += 1;
        s.turn.broadcast(s.io);
    }
};

pub fn run(gpa: Allocator, io: Io, model: *engine.Model, o: Options, log: *Io.Writer) !void {
    var s = Server{ .gpa = gpa, .io = io, .model = model, .o = o, .controls = try .find(&model.tok), .log = log };
    try model.warmUp();
    const address = try Io.net.IpAddress.parseIp4(o.host, o.port);
    var listener = try address.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    try log.print("listening on http://{s}:{d} as {s}\n", .{ o.host, o.port, o.alias });
    try log.flush();
    if (model.opts.save_expert_profile != null) (try std.Thread.spawn(.{}, keepProfile, .{&s})).detach();
    while (true) {
        const stream = listener.accept(io) catch |e| {
            std.debug.print("accept: {s}\n", .{@errorName(e)});
            Io.sleep(io, .fromMilliseconds(50), .awake) catch {};
            continue;
        };
        if (s.connections.fetchAdd(1, .acq_rel) >= MAX_CONNECTIONS) {
            _ = s.connections.fetchSub(1, .acq_rel);
            stream.close(io);
            continue;
        }
        const t = std.Thread.spawn(.{ .stack_size = 4 << 20 }, connection, .{ &s, stream }) catch {
            _ = s.connections.fetchSub(1, .acq_rel);
            stream.close(io);
            continue;
        };
        t.detach();
    }
}

const PROFILE_INTERVAL_S = 60;

/// The server runs until its process is ended, so it saves the expert profile regularly, unless it is idle.
fn keepProfile(s: *Server) void {
    while (true) {
        Io.sleep(s.io, .fromSeconds(PROFILE_INTERVAL_S), .awake) catch return;
        s.model.saveProfile() catch {}; // has been reported; the next one may succeed
    }
}

const READ_TIMEOUT_MS: i64 = 30 * 1000;

/// Buffered socket reader that races `net_read` against a deadline via `Io.Select`
/// so idle clients return `error.ReadFailed` cleanly on Windows, Linux, and macOS.
const TimedReader = struct {
    io: Io,
    stream: Io.net.Stream,
    interface: Io.Reader,
    timeout: Io.Duration,

    fn init(stream: Io.net.Stream, io: Io, buffer: []u8, timeout_ms: i64) TimedReader {
        return .{
            .io = io,
            .stream = stream,
            .interface = .{
                .vtable = &.{ .stream = streamImpl },
                .buffer = buffer,
                .seek = 0,
                .end = 0,
            },
            .timeout = .fromMilliseconds(timeout_ms),
        };
    }

    fn doRead(io: Io, handle: Io.net.Socket.Handle, buf: []u8) (Io.Operation.NetRead.Error || Io.Cancelable)!Io.net.Stream.ReadResult {
        var iov = [_][]u8{buf};
        const res = try io.operate(.{ .net_read = .{
            .socket_handle = handle,
            .data = &iov,
        } });
        return res.net_read;
    }

    fn doTimeout(io: Io, duration: Io.Duration) Io.Cancelable!void {
        try Io.sleep(io, duration, .awake);
    }

    fn streamImpl(io_r: *Io.Reader, w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
        const self: *TimedReader = @alignCast(@fieldParentPtr("interface", io_r));
        var buf: [4096]u8 = undefined;
        const max = limit.minInt(buf.len);
        const Outcome = union(enum) {
            read: (Io.Operation.NetRead.Error || Io.Cancelable)!Io.net.Stream.ReadResult,
            timeout: Io.Cancelable!void,
        };
        var select_buf: [2]Outcome = undefined;
        var select: Io.Select(Outcome) = .init(self.io, &select_buf);
        defer select.cancelDiscard();
        select.concurrent(.read, doRead, .{ self.io, self.stream.socket.handle, buf[0..max] }) catch return error.ReadFailed;
        select.concurrent(.timeout, doTimeout, .{ self.io, self.timeout }) catch return error.ReadFailed;
        const outcome = select.await() catch return error.ReadFailed;
        switch (outcome) {
            .timeout => return error.ReadFailed,
            .read => |r| {
                const read_res = r catch return error.ReadFailed;
                if (read_res.data_len == 0) return error.EndOfStream;
                try w.writeAll(buf[0..read_res.data_len]);
                return read_res.data_len;
            },
        }
    }
};

fn connection(s: *Server, stream: Io.net.Stream) void {
    defer {
        stream.close(s.io);
        _ = s.connections.fetchSub(1, .acq_rel);
    }
    var in_buf: [32 << 10]u8 = undefined;
    var out_buf: [16 << 10]u8 = undefined;
    var reader: TimedReader = .init(stream, s.io, &in_buf, READ_TIMEOUT_MS);
    var writer = stream.writer(s.io, &out_buf);
    var http: std.http.Server = .init(&reader.interface, &writer.interface);
    while (http.reader.state == .ready) {
        var req = http.receiveHead() catch return;
        route(s, &req) catch |e| {
            if (e != error.WriteFailed) std.debug.print("connection: {s}\n", .{@errorName(e)});
            return;
        };
    }
}

const json_type = [_]std.http.Header{.{ .name = "content-type", .value = "application/json" }};

fn reply(req: *std.http.Server.Request, status: std.http.Status, body: []const u8) !void {
    try req.respond(body, .{ .status = status, .extra_headers = &json_type });
}

const Api = enum {
    chat,
    completions,
    responses,
    messages,
    ollama_chat,
    ollama_generate,

    fn find(path: []const u8) ?Api {
        const paths = [_]struct { []const u8, Api }{
            .{ "/v1/chat/completions", .chat },
            .{ "/v1/completions", .completions },
            .{ "/v1/responses", .responses },
            .{ "/v1/messages", .messages },
            .{ "/api/chat", .ollama_chat },
            .{ "/api/generate", .ollama_generate },
        };
        for (paths) |p| if (std.mem.eql(u8, p[0], path)) return p[1];
        return null;
    }
};

fn replyError(arena: Allocator, req: *std.http.Server.Request, status: std.http.Status, message: []const u8) !void {
    const path = pathOf(req.head.target);
    try reply(req, status, if (std.mem.eql(u8, path, "/v1/messages") or std.mem.startsWith(u8, path, "/v1/messages/"))
        try anthropic.errorBody(arena, status, message)
    else if (std.mem.startsWith(u8, path, "/api/"))
        try ollama.errorBody(arena, message)
    else
        try errorBody(arena, status, message));
}

fn pathOf(target: []const u8) []const u8 {
    return target[0 .. std.mem.indexOfScalar(u8, target, '?') orelse target.len];
}

fn errorBody(arena: Allocator, status: std.http.Status, message: []const u8) ![]u8 {
    return std.json.Stringify.valueAlloc(arena, .{ .@"error" = .{
        .message = message,
        .type = if (status.class() == .client_error) @as([]const u8, "invalid_request_error") else "server_error",
        .code = @backingInt(status),
    } }, .{});
}

fn route(s: *Server, req: *std.http.Server.Request) !void {
    var arena_state: std.heap.ArenaAllocator = .init(s.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const path = pathOf(try arena.dupe(u8, req.head.target));
    const get = req.head.method == .GET or req.head.method == .HEAD;
    if (std.mem.eql(u8, path, "/health")) {
        if (!get) return replyError(arena, req, .method_not_allowed, "use GET");
        return reply(req, .ok, "{\"status\":\"ok\"}");
    }
    if (std.mem.eql(u8, path, "/v1/models")) {
        if (!get) return replyError(arena, req, .method_not_allowed, "use GET");
        return reply(req, .ok, try std.json.Stringify.valueAlloc(arena, .{ .object = "list", .data = .{describe(s)} }, .{}));
    }
    const one = "/v1/models/";
    if (std.mem.startsWith(u8, path, one)) {
        if (!get) return replyError(arena, req, .method_not_allowed, "use GET");
        const id = std.Uri.percentDecodeInPlace(try arena.dupe(u8, path[one.len..]));
        if (!std.mem.eql(u8, id, s.o.alias)) return replyError(arena, req, .not_found, "unknown model");
        return reply(req, .ok, try std.json.Stringify.valueAlloc(arena, describe(s), .{}));
    }
    if (std.mem.eql(u8, path, "/api/version")) {
        if (!get) return replyError(arena, req, .method_not_allowed, "use GET");
        return reply(req, .ok, ollama.version);
    }
    if (std.mem.eql(u8, path, "/api/tags")) {
        if (!get) return replyError(arena, req, .method_not_allowed, "use GET");
        return reply(req, .ok, try ollama.tags(arena, s.o.alias, now(s.io)));
    }
    const api = Api.find(path) orelse return replyError(arena, req, .not_found, "unknown endpoint");
    if (req.head.method != .POST) return replyError(arena, req, .method_not_allowed, "use POST");
    if ((req.head.content_length orelse 0) > MAX_BODY) return replyError(arena, req, .payload_too_large, "request body too large");

    var body_buf: [4096]u8 = undefined;
    const reader = try req.readerExpectContinue(&body_buf);
    req.head.target = path; // the strings of the head are no longer valid, but errors depend on the path
    const body = reader.allocRemaining(arena, .limited(MAX_BODY)) catch |e| switch (e) {
        error.StreamTooLong => return replyError(arena, req, .payload_too_large, "request body too large"),
        else => return e,
    };
    var problem = chat.Problem{};
    const job = parseJob(s, arena, body, api, &problem) catch |e| switch (e) {
        error.InvalidRequest => return replyError(arena, req, .bad_request, problem.text),
        else => return replyError(arena, req, .internal_server_error, @errorName(e)),
    };
    if (job.ids.len >= s.model.opts.context) return replyError(arena, req, .bad_request, try std.fmt.allocPrint(arena, "the prompt has {d} tokens, which exceeds the context size of {d}", .{ job.ids.len, s.model.opts.context }));

    s.acquire() catch return replyError(arena, req, .service_unavailable, "too many queued requests");
    defer s.release();
    var g = Generation{ .s = s, .arena = arena, .job = &job, .req = req, .id = s.counter.fetchAdd(1, .monotonic), .created = now(s.io) };
    try g.choose(api);
    if (job.stream) try g.open();
    g.generate() catch |e| {
        if (e == error.WriteFailed) return e; // the client is gone
        std.debug.print("generation failed: {s}\n", .{@errorName(e)});
        if (e == error.DeviceLost) std.process.exit(1);
        const text = try std.fmt.allocPrint(arena, "generation failed: {s}", .{@errorName(e)});
        if (!job.stream) return replyError(arena, req, .internal_server_error, text);
        try g.fail(text);
        return g.body.end();
    };
    try g.finish();
}

const Description = struct {
    id: []const u8,
    object: []const u8 = "model",
    created: i64,
    owned_by: []const u8 = "spindle",
    meta: struct { n_ctx: usize, n_vocab: u32 },
};

fn describe(s: *const Server) Description {
    return .{ .id = s.o.alias, .created = now(s.io), .meta = .{ .n_ctx = s.model.opts.context, .n_vocab = s.model.n_vocab } };
}

fn now(io: Io) i64 {
    return Io.Timestamp.now(io, .real).toSeconds();
}

const Job = struct {
    /// Control tokens separate reasoning, text and calls. Otherwise everything is text.
    chat: bool,
    ids: []const u32,
    marks: [2]usize = .{ 0, 0 },
    /// Tokens of the text that the answer may resemble, after the end of the prompt.
    prior: []const u32 = &.{},
    thinking: bool = false,
    reasoning_budget: usize,
    max_tokens: usize,
    sampling: sampler.Options,
    presence: f32,
    frequency: f32,
    /// Strength of the state adapter instead of the server's.
    state_strength: ?f32 = null,
    stop: []const []const u8,
    stream: bool,
    include_usage: bool = false,
    tools: []const Value = &.{},
    /// Only a text completion that is not streamed can report probabilities; elsewhere this is 0.
    n_probs: usize = 0,
};

fn parseJob(s: *Server, arena: Allocator, body: []const u8, api: Api, problem: *chat.Problem) !Job {
    return switch (api) {
        .chat, .completions => parse(s, arena, body, api == .chat, problem),
        .responses => prepare(s, arena, try responses.parse(arena, body, problem), problem),
        .messages => prepare(s, arena, try anthropic.parse(arena, body, problem), problem),
        .ollama_chat => prepare(s, arena, try ollama.parse(arena, body, .chat, problem), problem),
        .ollama_generate => prepare(s, arena, try ollama.parse(arena, body, .generate, problem), problem),
    };
}

fn prepare(s: *Server, arena: Allocator, r: wire.Request, problem: *chat.Problem) !Job {
    var job = Job{
        .chat = r.raw == null,
        .ids = undefined,
        .reasoning_budget = @min(r.reasoning_budget orelse s.o.reasoning_budget, s.o.reasoning_budget),
        .max_tokens = r.max_tokens,
        .sampling = r.sampling,
        .presence = r.presence,
        .frequency = r.frequency,
        .state_strength = r.state_strength,
        .stop = r.stop,
        .stream = r.stream,
        .tools = r.tools,
    };
    if (r.raw) |text| {
        var ids: std.ArrayList(u32) = .empty;
        try s.model.tok.encodeWithControls(arena, text, &ids);
        job.ids = ids.items;
        return job;
    }
    const rendered = try chat.render(arena, &s.model.tok, s.controls, r.messages, r.tools, r.effort, true, problem);
    job.ids = rendered.ids;
    job.marks = rendered.marks;
    job.thinking = r.effort != .off;
    return job;
}

fn parseMaxTokens(f: Fields, is_chat: bool) !usize {
    const unlimited: f64 = wire.UNLIMITED;
    const raw = try f.number(if (f.get("max_completion_tokens") != null) "max_completion_tokens" else "max_tokens", if (is_chat) unlimited else 16, -1, unlimited);
    return @intFromFloat(@trunc(if (raw < 0) unlimited else raw));
}

fn parse(s: *Server, arena: Allocator, body: []const u8, is_chat: bool, problem: *chat.Problem) !Job {
    const f = try wire.read(arena, body, problem);
    if (try f.number("n", 1, 1, 128) != 1) return f.fail("only n = 1 is supported");
    if (f.get("response_format")) |r| {
        const ty = if (r == .object) r.object.get("type") orelse .null else r;
        if (ty != .string or !std.mem.eql(u8, ty.string, "text")) return f.fail("only the text response_format is supported");
    }
    var job = Job{
        .chat = is_chat,
        .ids = undefined,
        .max_tokens = try parseMaxTokens(f, is_chat),
        .sampling = try f.sampling(),
        .presence = try f.presence(),
        .frequency = try f.frequency(),
        .state_strength = try f.stateStrength(),
        .stop = try f.stops(arena, "stop"),
        .stream = try f.boolean("stream", false),
        .n_probs = @trunc(try f.number("n_probs", 0, 0, 64)),
        .reasoning_budget = s.o.reasoning_budget,
    };
    if (is_chat or job.stream) job.n_probs = 0;
    if (f.get("stream_options")) |v| if (v == .object) {
        job.include_usage = try (Fields{ .o = v.object, .problem = problem }).boolean("include_usage", false);
    };

    const tok = &s.model.tok;
    if (!is_chat) {
        var ids: std.ArrayList(u32) = .empty;
        switch (f.get("prompt") orelse return f.fail("prompt is required")) {
            .string => |x| try tok.encodeWithControls(arena, x, &ids),
            .array => |a| for (a.items) |x| {
                if (x != .integer or x.integer < 0 or x.integer >= s.model.n_vocab) return f.fail("prompt must be a string or a list of token IDs");
                try ids.append(arena, @intCast(x.integer));
            },
            else => return f.fail("prompt must be a string or a list of token IDs"),
        }
        if (ids.items.len == 0) return f.fail("prompt is empty");
        job.ids = ids.items;
        return job;
    }

    const messages = f.get("messages") orelse return f.fail("messages is required");
    if (messages != .array or messages.array.items.len == 0) return f.fail("messages must be a non-empty list");
    // Numbers inside tool schemas keep their spelling.
    var tools: []const Value = &.{};
    if (f.get("tools")) |t| {
        if (t != .array) return f.fail("tools must be a list");
        tools = try (try wire.readExact(arena, body, problem)).list("tools");
    }
    if (f.get("tool_choice")) |c| {
        const kind = if (c == .string) c.string else "";
        if (std.mem.eql(u8, kind, "none")) tools = &.{} else if (!std.mem.eql(u8, kind, "auto")) return f.fail("only the tool_choice values auto and none are supported");
    }
    job.tools = tools;

    var template = f;
    if (f.get("chat_template_kwargs")) |k| {
        if (k != .object) return f.fail("chat_template_kwargs must be an object");
        template.o = k.object;
    }
    const wanted = template.get("reasoning_effort") orelse f.get("reasoning_effort");
    var effort: ?chat.Effort = null;
    if (wanted) |e| {
        if (e != .string) return f.fail("reasoning_effort must be a string");
        effort = wire.effortNamed(e.string) orelse return f.fail("unknown reasoning_effort");
    }
    if (template.get("enable_thinking") orelse f.get("enable_thinking")) |t| {
        if (t != .bool) return f.bad("enable_thinking");
        if (!t.bool) effort = .off else if (effort == .off) return f.fail("enable_thinking conflicts with reasoning_effort");
    }
    if (try template.count("reasoning_budget") orelse try f.count("reasoning_budget")) |n| job.reasoning_budget = @min(n, s.o.reasoning_budget);
    const level = effort orelse .high;
    const r = try chat.render(arena, tok, s.controls, messages.array.items, tools, level, try template.boolean("preserve_thinking", true), problem);
    job.ids = r.ids;
    job.marks = r.marks;
    if (f.get("prediction")) |p| {
        if (p != .object) return f.fail("prediction must be an object");
        const text = try chat.contentText(arena, p.object.get("content") orelse .null, problem);
        var prior: std.ArrayList(u32) = .empty;
        try prior.appendSlice(arena, r.ids[r.ids.len -| 8..]);
        try tok.encodeInto(arena, std.mem.trim(u8, text, " \t\r\n"), &prior);
        job.prior = prior.items;
    }
    job.thinking = level != .off;
    return job;
}

const Probability = struct { id: u32, logprob: f32 };
const TokenProbabilities = struct { id: u32, logprob: f32, top_logprobs: []const Probability };
const Usage = struct { prompt_tokens: usize, completion_tokens: usize, total_tokens: usize, prompt_tokens_details: struct { cached_tokens: usize } };
const Timings = struct { cache_n: usize, prompt_n: usize, prompt_ms: f64, prompt_per_second: f64, predicted_n: usize, predicted_ms: f64, predicted_per_second: f64, draft_n: u64, draft_n_accepted: u64 };
const CallOut = struct { index: usize, id: []const u8, type: []const u8 = "function", function: chat.Call };

/// Writes the answer. The two older OpenAI formats are written by `Generation` itself.
const Format = union(enum) {
    openai,
    responses: responses.Reply,
    messages: anthropic.Reply,
    ollama: ollama.Reply,
};

const Generation = struct {
    s: *Server,
    arena: Allocator,
    job: *const Job,
    req: *std.http.Server.Request,
    id: u64,
    created: i64,
    body: std.http.BodyWriter = undefined,
    body_buf: [4096]u8 = undefined,
    format: Format = .openai,
    /// The answer of a `Format` that is not streamed.
    whole: Io.Writer.Allocating = undefined,

    thinking: bool = false,
    in_call: bool = false,
    /// Decoded bytes not yet released: an unfinished character or a possible stop string.
    pending: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    call: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(CallOut) = .empty,
    probs: std.ArrayList(TokenProbabilities) = .empty,
    finish_reason: []const u8 = "length",
    /// A length or time limit ended the generation.
    cut: bool = false,
    /// The stop string that ended the generation.
    stopped: ?[]const u8 = null,
    reasoned: usize = 0,
    cached: usize = 0,
    produced: usize = 0,
    prompt_ms: f64 = 0,
    predicted_ms: f64 = 0,
    guesses: engine.Model.Stats = .{},

    fn model(g: *Generation) *engine.Model {
        return g.s.model;
    }

    /// `g` must stay where it is from here on, because the format keeps a pointer to the writer.
    fn choose(g: *Generation, api: Api) !void {
        g.whole = .init(g.arena);
        const w = if (g.job.stream) &g.body.writer else &g.whole.writer;
        const info = wire.Info{
            .id = try std.fmt.allocPrint(g.arena, "{x}_{d}", .{ @as(u64, @bitCast(g.created)), g.id }),
            .created = g.created,
            .model = g.s.o.alias,
            .input_tokens = g.job.ids.len,
            .stream = g.job.stream,
        };
        g.format = switch (api) {
            .chat, .completions => .openai,
            .responses => .{ .responses = .{ .arena = g.arena, .w = w, .info = info } },
            .messages => .{ .messages = .{ .arena = g.arena, .w = w, .info = info } },
            .ollama_chat => .{ .ollama = .{ .arena = g.arena, .w = w, .info = info, .kind = .chat } },
            .ollama_generate => .{ .ollama = .{ .arena = g.arena, .w = w, .info = info, .kind = .generate } },
        };
    }

    fn open(g: *Generation) !void {
        g.body = try g.req.respondStreaming(&g.body_buf, .{ .respond_options = .{ .extra_headers = &.{
            .{ .name = "content-type", .value = switch (g.format) {
                .openai => "text/event-stream",
                .responses => responses.content_type,
                .messages => anthropic.content_type,
                .ollama => ollama.content_type,
            } },
            .{ .name = "cache-control", .value = "no-cache" },
        } } });
        switch (g.format) {
            .openai => if (g.job.chat) try g.chunk(.{ .role = @as([]const u8, "assistant"), .content = "" }, null),
            inline else => |*r| try r.begin(),
        }
        try flush(&g.body);
    }

    /// Reports an error inside a stream.
    fn fail(g: *Generation, text: []const u8) !void {
        switch (g.format) {
            .openai => try g.event(try errorBody(g.arena, .internal_server_error, text)),
            inline else => |*r| try r.fail(text),
        }
    }

    fn event(g: *Generation, data: []const u8) !void {
        try sendEvent(&g.body, data);
    }

    fn name(g: *Generation) ![]const u8 {
        return std.fmt.allocPrint(g.arena, "{s}-{x}-{d}", .{ if (g.job.chat) "chatcmpl" else "cmpl", @as(u64, @bitCast(g.created)), g.id });
    }

    fn chunk(g: *Generation, delta: anytype, reason: ?[]const u8) !void {
        try g.event(try std.json.Stringify.valueAlloc(g.arena, .{
            .id = try g.name(),
            .object = "chat.completion.chunk",
            .created = g.created,
            .model = g.s.o.alias,
            .choices = .{.{ .index = 0, .delta = delta, .finish_reason = reason }},
        }, .{}));
    }

    fn emit(g: *Generation, text: []const u8) !void {
        if (text.len == 0) return;
        try (if (g.thinking) &g.reasoning else &g.content).appendSlice(g.arena, text);
        switch (g.format) {
            .openai => {},
            inline else => |*r| {
                try r.text(if (g.thinking) .reasoning else .text, text);
                return if (g.job.stream) flush(&g.body);
            },
        }
        if (!g.job.stream) return;
        if (!g.job.chat) return g.event(try std.json.Stringify.valueAlloc(g.arena, .{
            .id = try g.name(),
            .object = "text_completion",
            .created = g.created,
            .model = g.s.o.alias,
            .choices = .{.{ .index = 0, .text = text, .finish_reason = null }},
        }, .{}));
        if (g.thinking) try g.chunk(.{ .reasoning_content = text }, null) else try g.chunk(.{ .content = text }, null);
    }

    /// Releases decoded text up to the first stop string. Returns true if one was found.
    fn release(g: *Generation, last: bool) !bool {
        const text = g.pending.items;
        if (!g.thinking) {
            var earliest: ?usize = null;
            for (g.job.stop) |stop| if (std.mem.indexOf(u8, text, stop)) |at| {
                if (earliest != null and earliest.? <= at) continue;
                earliest = at;
                g.stopped = stop;
            };
            if (earliest) |at| {
                const safe = try validUtf8(g.arena, text[0..at]);
                g.pending.clearRetainingCapacity();
                try g.emit(safe);
                return true;
            }
        }
        var n = text.len;
        if (!last) {
            n = completeUtf8(text);
            if (!g.thinking) for (g.job.stop) |stop| {
                var k = @min(stop.len - 1, text.len);
                while (k > 0) : (k -= 1) if (std.mem.endsWith(u8, text, stop[0..k])) {
                    n = @min(n, text.len - k);
                    break;
                };
            };
        }
        const safe = try validUtf8(g.arena, text[0..n]);
        const rest = text.len - n;
        std.mem.copyForwards(u8, text[0..rest], text[n..]);
        g.pending.shrinkRetainingCapacity(rest);
        try g.emit(safe);
        return false;
    }

    /// Returns true when generation should stop.
    fn accept(g: *Generation, id: u32) !bool {
        const c = g.s.controls;
        const tok = &g.model().tok;
        if (id == c.end or id == c.text_end or id == c.start or id == tok.eos_token_id) return true;
        if (g.job.chat) {
            if (id == c.think or id == c.think_end) {
                _ = try g.release(true);
                g.thinking = id == c.think;
                return false;
            }
            if (id == c.call and g.job.tools.len > 0 and !g.thinking) {
                if (try g.release(true)) return true;
                g.in_call = true;
                g.call.clearRetainingCapacity();
                return false;
            }
            if (g.in_call) {
                if (id != c.call_end) {
                    try tok.appendBytes(g.arena, id, &g.call);
                    return false;
                }
                g.in_call = false;
                try g.finishCall(true);
                return false;
            }
        }
        const start = g.pending.items.len;
        try tok.appendBytes(g.arena, id, &g.pending);
        if (g.pending.items.len == start) {
            if (id == c.call or id == c.call_end) try g.pending.appendSlice(g.arena, tok.vocab[id]);
        }
        // The newlines between the reasoning and the answer belong to neither.
        if (g.job.thinking and !g.thinking and g.content.items.len == 0) {
            const lead = g.pending.items.len - std.mem.trimStart(u8, g.pending.items, "\r\n").len;
            g.pending.replaceRangeAssumeCapacity(0, lead, "");
        }
        return g.release(false);
    }

    fn finishCall(g: *Generation, closed: bool) !void {
        const text = try validUtf8(g.arena, g.call.items);
        const parsed = if (closed) try chat.parseCall(g.arena, text, g.job.tools) else null;
        const call = parsed orelse {
            // Not a usable call: show what the model wrote.
            try g.emit(try std.fmt.allocPrint(g.arena, "<tool_call>{s}{s}", .{ text, if (closed) "</tool_call>" else "" }));
            return;
        };
        const out = CallOut{ .index = g.calls.items.len, .id = try std.fmt.allocPrint(g.arena, "call_{x}_{d}_{d}", .{ @as(u64, @bitCast(g.created)), g.id, g.calls.items.len }), .function = .{ .name = try g.arena.dupe(u8, call.name), .arguments = call.arguments } };
        try g.calls.append(g.arena, out);
        switch (g.format) {
            .openai => {},
            inline else => |*r| {
                try r.call(.{ .id = out.id, .name = out.function.name, .arguments = out.function.arguments });
                return if (g.job.stream) flush(&g.body);
            },
        }
        if (g.job.stream) try g.chunk(.{ .tool_calls = .{out} }, null);
    }

    fn generate(g: *Generation) !void {
        const io = g.s.io;
        const job = g.job;
        const t0 = Io.Timestamp.now(io, .awake);
        const m = try g.model().start(job.ids, &job.marks);
        defer m.close();
        g.cached = m.reused;
        const t1 = Io.Timestamp.now(io, .awake);
        g.prompt_ms = millis(t0, t1);
        defer g.predicted_ms = millis(t1, Io.Timestamp.now(io, .awake));

        g.thinking = job.thinking;
        m.prior = job.prior;
        defer g.guesses = m.stats;
        var pick = sampler.Sampler.init(job.sampling, @truncate(@as(u96, @bitCast(Io.Timestamp.now(io, .real).nanoseconds))));
        var counts: std.AutoArrayHashMapUnmanaged(u32, u32) = .empty;
        const room = g.model().opts.context - job.ids.len;
        const limit = if (job.max_tokens == 0) 0 else @min(job.max_tokens, room);
        while (g.produced < limit) {
            const logits = m.logits();
            if (job.presence != 0 or job.frequency != 0) for (counts.keys(), counts.values()) |id, n| {
                logits[id] -= job.presence + job.frequency * @as(f32, @floatFromInt(n));
            };
            var id = try pick.next(logits);
            if (g.thinking and g.reasoned >= job.reasoning_budget) id = g.s.controls.think_end;
            if (g.thinking) g.reasoned += 1;
            g.produced += 1;
            if (job.n_probs > 0) try g.addProbabilities(logits, id);
            if (job.presence != 0 or job.frequency != 0) (try counts.getOrPutValue(g.arena, id, 0)).value_ptr.* += 1;
            if (try g.accept(id)) {
                g.finish_reason = "stop";
                break;
            }
            if (g.produced == limit) break;
            if (t0.durationTo(Io.Timestamp.now(io, .awake)).toSeconds() >= g.s.o.max_seconds) break;
            if (g.produced == 1) try m.steer(g.model().strength(job.state_strength));
            try m.advance(id);
        }
        _ = try g.release(true);
        if (g.in_call) try g.finishCall(false);
        g.cut = std.mem.eql(u8, g.finish_reason, "length");
        if (g.calls.items.len > 0) g.finish_reason = "tool_calls";
    }

    fn addProbabilities(g: *Generation, logits: []const f32, id: u32) !void {
        var buf: [64]sampler.Candidate = undefined;
        const c = sampler.top(logits, buf[0..g.job.n_probs]);
        const list = try g.arena.alloc(Probability, c.len);
        const own = sampler.logProb(logits, id);
        for (list, c) |*o, x| o.* = .{ .id = x.id, .logprob = own + x.logit - logits[id] };
        try g.probs.append(g.arena, .{ .id = id, .logprob = own, .top_logprobs = list });
    }

    fn report(g: *Generation, t: Timings) void {
        const s = g.s;
        const x = g.guesses;
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        s.log.print("request {d}: prompt {d} ({d} cached) {d:.0} ms {d:.1} tok/s, generated {d} {d:.0} ms {d:.1} tok/s, draft {d}/{d}, lookup {d}/{d}, {s}\n", .{ g.id, g.job.ids.len, g.cached, t.prompt_ms, t.prompt_per_second, g.produced, t.predicted_ms, t.predicted_per_second, x.draft.right, x.draft.guessed, x.lookup.right, x.lookup.guessed, g.finish_reason }) catch {};
        s.log.flush() catch {};
    }

    fn finish(g: *Generation) !void {
        const n = g.job.ids.len;
        const usage = Usage{ .prompt_tokens = n, .completion_tokens = g.produced, .total_tokens = n + g.produced, .prompt_tokens_details = .{ .cached_tokens = g.cached } };
        const guesses = g.guesses;
        // The first token comes from the prompt's own logits.
        const timings = Timings{
            .cache_n = g.cached,
            .prompt_n = n - g.cached,
            .prompt_ms = g.prompt_ms,
            .prompt_per_second = rate(n - g.cached, g.prompt_ms),
            .predicted_n = g.produced,
            .predicted_ms = g.predicted_ms,
            .predicted_per_second = rate(g.produced, g.predicted_ms),
            .draft_n = guesses.draft.guessed + guesses.lookup.guessed,
            .draft_n_accepted = guesses.draft.right + guesses.lookup.right,
        };
        g.report(timings);
        switch (g.format) {
            .openai => {},
            inline else => |*r| {
                try r.finish(.{
                    .cut = g.cut,
                    .stop = g.stopped,
                    .output_tokens = g.produced,
                    .reasoning_tokens = g.reasoned,
                    .cached_tokens = g.cached,
                    .prompt_ns = @trunc(g.prompt_ms * 1e6),
                    .eval_ns = @trunc(g.predicted_ms * 1e6),
                });
                return if (g.job.stream) g.body.end() else reply(g.req, .ok, g.whole.written());
            },
        }
        const id = try g.name();
        if (g.job.stream) {
            if (g.job.chat) try g.chunk(struct {}{}, g.finish_reason) else try g.event(try std.json.Stringify.valueAlloc(g.arena, .{
                .id = id,
                .object = "text_completion",
                .created = g.created,
                .model = g.s.o.alias,
                .choices = .{.{ .index = 0, .text = "", .finish_reason = g.finish_reason }},
            }, .{}));
            if (g.job.include_usage) try g.event(try std.json.Stringify.valueAlloc(g.arena, .{
                .id = id,
                .object = if (g.job.chat) @as([]const u8, "chat.completion.chunk") else "text_completion",
                .created = g.created,
                .model = g.s.o.alias,
                .choices = wire.NO_ITEMS,
                .usage = usage,
                .timings = timings,
            }, .{}));
            try g.event("[DONE]");
            return g.body.end();
        }
        const o = std.json.Stringify.Options{ .emit_null_optional_fields = false };
        const text = if (g.job.chat) try std.json.Stringify.valueAlloc(g.arena, .{
            .id = id,
            .object = "chat.completion",
            .created = g.created,
            .model = g.s.o.alias,
            .choices = .{.{
                .index = 0,
                .message = .{
                    .role = "assistant",
                    .content = g.content.items,
                    .reasoning_content = if (g.reasoning.items.len > 0) @as(?[]const u8, g.reasoning.items) else null,
                    .tool_calls = if (g.calls.items.len > 0) @as(?[]const CallOut, g.calls.items) else null,
                },
                .finish_reason = g.finish_reason,
            }},
            .usage = usage,
            .timings = timings,
        }, o) else try std.json.Stringify.valueAlloc(g.arena, .{
            .id = id,
            .object = "text_completion",
            .created = g.created,
            .model = g.s.o.alias,
            .choices = .{.{ .index = 0, .text = g.content.items, .finish_reason = g.finish_reason }},
            .completion_probabilities = if (g.probs.items.len > 0) @as(?[]const TokenProbabilities, g.probs.items) else null,
            .usage = usage,
            .timings = timings,
        }, o);
        try reply(g.req, .ok, text);
    }
};

fn millis(a: Io.Timestamp, b: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(a.durationTo(b).nanoseconds)) / 1e6;
}

fn rate(n: usize, ms: f64) f64 {
    return if (ms > 0) @as(f64, @floatFromInt(n)) * 1000 / ms else 0;
}

fn sendEvent(body: *std.http.BodyWriter, data: []const u8) !void {
    try body.writer.print("data: {s}\n\n", .{data});
    try flush(body);
}

/// `BodyWriter.flush` only flushes the connection; the body's own buffer must be drained first or events arrive in bursts.
fn flush(body: *std.http.BodyWriter) !void {
    try body.writer.flush();
    try body.flush();
}

test "every stream event reaches the connection at once" {
    var in: Io.Reader = .fixed("GET / HTTP/1.1\r\n\r\n");
    var out_buf: [1024]u8 = undefined;
    var out: Io.Writer = .fixed(&out_buf);
    var http: std.http.Server = .init(&in, &out);
    var req = try http.receiveHead();
    var body_buf: [256]u8 = undefined;
    var body = try req.respondStreaming(&body_buf, .{});
    for ([_][]const u8{ "first", "second" }) |text| {
        try sendEvent(&body, text);
        try std.testing.expect(std.mem.indexOf(u8, out.buffered(), text) != null);
    }
}

/// Length without an unfinished trailing character.
fn completeUtf8(s: []const u8) usize {
    var i = s.len;
    while (i > 0 and s.len - i < 4) {
        i -= 1;
        if (s[i] & 0xc0 == 0x80) continue;
        const n = std.unicode.utf8ByteSequenceLength(s[i]) catch return s.len;
        return if (i + n > s.len) i else s.len;
    }
    return s.len;
}

/// Copies `s`, replacing invalid bytes, so that it can be sent as JSON.
fn validUtf8(arena: Allocator, s: []const u8) ![]const u8 {
    if (std.unicode.utf8ValidateSlice(s)) return arena.dupe(u8, s);
    return std.fmt.allocPrint(arena, "{f}", .{std.unicode.fmtUtf8(s)});
}

test "the usage chunk has an empty list of choices" {
    const text = try std.json.Stringify.valueAlloc(std.testing.allocator, .{ .choices = wire.NO_ITEMS }, .{});
    defer std.testing.allocator.free(text);
    try std.testing.expectEqualStrings("{\"choices\":[]}", text);
}

test "token counts must be whole numbers" {
    const t = std.testing;
    const parsed = try std.json.parseFromSlice(Value, t.allocator, "{\"a\":0,\"b\":-1,\"c\":1.5,\"d\":\"8\",\"e\":null,\"f\":768}", .{});
    defer parsed.deinit();
    var problem = chat.Problem{};
    const f = Fields{ .o = parsed.value.object, .problem = &problem };
    try t.expectEqual(0, try f.count("a"));
    try t.expectEqual(768, try f.count("f"));
    for ([_][]const u8{ "e", "missing" }) |name| try t.expectEqual(null, try f.count(name));
    for ([_][]const u8{ "b", "c", "d" }) |name| try t.expectError(error.InvalidRequest, f.count(name));
}

test "state strengths are checked with and without an adapter" {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem = chat.Problem{};
    for ([_]struct { []const u8, ?f32 }{ .{ "", null }, .{ ",\"state_strength\":null", null }, .{ ",\"state_strength\":0", 0 }, .{ ",\"state_strength\":0.5", 0.5 }, .{ ",\"state_strength\":1", 1 } }) |x| {
        const body = try std.fmt.allocPrint(a, "{{\"input\":\"hi\"{s}}}", .{x[0]});
        try t.expectEqual(x[1], (try responses.parse(a, body, &problem)).state_strength);
        try t.expectEqual(x[1], try (try wire.read(a, body, &problem)).stateStrength());
    }
    var log: Io.Writer.Discarding = .init(&.{});
    var s = testServer(&log.writer);
    s.model = try a.create(engine.Model);
    s.model.editor = null;
    s.model.opts.state_strength = 1;
    try t.expectEqual(0, s.model.strength(0.5));
    for ([_][]const u8{ "-0.1", "1.01", "\"1\"", "true" }) |v| for ([_][2][]const u8{ .{ "/v1/responses", "\"input\":\"hi\"" }, .{ "/v1/chat/completions", "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]" } }) |x| {
        const body = try std.fmt.allocPrint(a, "{{{s},\"state_strength\":{s}}}", .{ x[1], v });
        const got = try exchange(a, &s, try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\ncontent-length: {d}\r\n\r\n{s}", .{ x[0], body.len, body }));
        try t.expectEqualStrings("400", got["HTTP/1.1 ".len..][0..3]);
        try t.expect(std.mem.indexOf(u8, got, "invalid value for state_strength") != null);
    };
}

test "partial characters are held back" {
    try std.testing.expectEqual(3, completeUtf8("abc"));
    try std.testing.expectEqual(1, completeUtf8("a\xe2\x82"));
    try std.testing.expectEqual(4, completeUtf8("a\xe2\x82\xac"));
    try std.testing.expectEqual(0, completeUtf8("\xf0\x9f\x99"));
    try std.testing.expectEqual(1, completeUtf8("\xff"));
}

test "negative max_tokens maps to unlimited without crashing" {
    const t = std.testing;
    for ([_][]const u8{ "{\"max_tokens\":-1}", "{\"max_completion_tokens\":-1}" }) |body| {
        const parsed = try std.json.parseFromSlice(Value, t.allocator, body, .{});
        defer parsed.deinit();
        var problem = chat.Problem{};
        const f = Fields{ .o = parsed.value.object, .problem = &problem };
        try t.expectEqual(@as(usize, 1_000_000_000), try parseMaxTokens(f, true));
    }
    const parsed0 = try std.json.parseFromSlice(Value, t.allocator, "{\"max_tokens\":0}", .{});
    defer parsed0.deinit();
    var problem0 = chat.Problem{};
    const f0 = Fields{ .o = parsed0.value.object, .problem = &problem0 };
    try t.expectEqual(@as(usize, 0), try parseMaxTokens(f0, true));
}

test "overlapping stop strings truncate at the earliest match" {
    for ([_][2][]const u8{ .{ "bc", "abc" }, .{ "abc", "bc" } }) |stops| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var job: Job = undefined;
        job.stop = &stops;
        job.stream = false;
        job.chat = true;
        var g: Generation = undefined;
        g.arena = a;
        g.job = &job;
        g.format = .openai;
        g.stopped = null;
        g.thinking = false;
        g.pending = .empty;
        g.content = .empty;
        g.reasoning = .empty;
        try g.pending.appendSlice(a, "abc");
        try std.testing.expect(try g.release(true));
        try std.testing.expectEqualStrings("", g.content.items);
        try std.testing.expectEqualStrings("abc", g.stopped.?);
    }
}

/// Serves one request without a model and returns what the client receives.
fn exchange(arena: Allocator, s: *Server, request: []const u8) ![]const u8 {
    var in: Io.Reader = .fixed(request);
    var out: Io.Writer.Allocating = .init(arena);
    var http: std.http.Server = .init(&in, &out.writer);
    var req = try http.receiveHead();
    try route(s, &req);
    return out.written();
}

fn testServer(log: *Io.Writer) Server {
    return .{ .gpa = std.testing.allocator, .io = std.testing.io, .model = undefined, .o = .{ .alias = "a/b" }, .controls = undefined, .log = log };
}

test "endpoints that need no model, and errors in the format of the endpoint" {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var log: Io.Writer.Discarding = .init(&.{});
    var s = testServer(&log.writer);
    const model = try a.create(engine.Model);
    model.opts.context = 4096;
    model.n_vocab = 100;
    s.model = model;
    for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "GET /health", "200", "{\"status\":\"ok\"}" },
        .{ "GET /v1/models", "200", "{\"object\":\"list\",\"data\":[{\"id\":\"a/b\",\"object\":\"model\"," },
        .{ "GET /v1/models/a%2Fb", "200", "\r\n\r\n{\"id\":\"a/b\",\"object\":\"model\"," },
        .{ "GET /v1/models/a/b?x=1", "200", "\"meta\":{\"n_ctx\":4096,\"n_vocab\":100}}" },
        .{ "GET /v1/models/other", "404", "{\"error\":{\"message\":\"unknown model\"" },
        .{ "GET /api/version", "200", "{\"version\":\"0.1.0\"}" },
        .{ "GET /api/tags", "200", "{\"models\":[{\"name\":\"a/b\",\"model\":\"a/b\"," },
        .{ "GET /api/other", "404", "{\"error\":\"unknown endpoint\"}" },
        .{ "GET /v1/other", "404", "{\"error\":{\"message\":\"unknown endpoint\",\"type\":\"invalid_request_error\",\"code\":404}}" },
        .{ "GET /v1/responses", "405", "{\"error\":{\"message\":\"use POST\"" },
        .{ "GET /v1/messages", "405", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"use POST\"}}" },
        .{ "GET /v1/messages/other", "404", "{\"type\":\"error\",\"error\":{\"type\":\"not_found_error\",\"message\":\"unknown endpoint\"}}" },
    }) |x| {
        const got = try exchange(a, &s, try std.fmt.allocPrint(a, "{s} HTTP/1.1\r\n\r\n", .{x[0]}));
        errdefer std.debug.print("{s}: {s}\n", .{ x[0], got });
        try t.expectEqualStrings(x[1], got["HTTP/1.1 ".len..][0..3]);
        try t.expect(std.mem.indexOf(u8, got, x[2]) != null);
    }
    for ([_]struct { []const u8, []const u8 }{
        .{ "/v1/chat/completions", "{\"error\":{\"message\":\"messages is required\",\"type\":\"invalid_request_error\",\"code\":400}}" },
        .{ "/v1/responses", "{\"error\":{\"message\":\"input is required\",\"type\":\"invalid_request_error\",\"code\":400}}" },
        .{ "/v1/messages?beta=true", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"messages must be a non-empty list\"}}" },
        .{ "/api/chat", "{\"error\":\"messages must be a non-empty list\"}" },
        .{ "/api/generate", "{\"error\":\"prompt is required\"}" },
    }) |x| {
        const got = try exchange(a, &s, try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\ncontent-length: 2\r\n\r\n{{}}", .{x[0]}));
        try t.expectEqualStrings("400", got["HTTP/1.1 ".len..][0..3]);
        try t.expect(std.mem.endsWith(u8, got, x[1]));
    }
}

test "a generation answers in the format of its endpoint" {
    const t = std.testing;
    var log: Io.Writer.Discarding = .init(&.{});
    var s = testServer(&log.writer);
    for ([_]struct { Api, bool, []const []const u8 }{
        .{ .chat, false, &.{ "\"object\":\"chat.completion\"", "\"content\":\"Hey\",\"reasoning_content\":\"hm\",\"tool_calls\":[{\"index\":0,", "\"finish_reason\":\"tool_calls\"" } },
        .{ .chat, true, &.{ "text/event-stream", "\"delta\":{\"content\":\"Hey\"}", "data: [DONE]\n\n" } },
        .{ .responses, false, &.{ "application/json", "\"object\":\"response\"", "\"text\":\"Hey\"", "\"arguments\":\"{\\\"x\\\":1}\"", "\"total_tokens\":7" } },
        .{ .responses, true, &.{ "text/event-stream", "event: response.created\n", "event: response.completed\n" } },
        .{ .messages, false, &.{ "application/json", "\"type\":\"message\"", "\"input\":{\"x\":1}", "\"stop_reason\":\"tool_use\"" } },
        .{ .messages, true, &.{ "text/event-stream", "event: message_start\n", "event: message_stop\n" } },
        .{ .ollama_chat, false, &.{ "application/json", "\"content\":\"Hey\",\"thinking\":\"hm\"", "\"done\":true" } },
        .{ .ollama_chat, true, &.{ "application/x-ndjson", "\"done\":false}\n", "\"done\":true" } },
        .{ .ollama_generate, true, &.{ "application/x-ndjson", "\"response\":\"Hey\"", "\"eval_count\":4" } },
    }) |x| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var in: Io.Reader = .fixed("GET / HTTP/1.1\r\n\r\n");
        var out: Io.Writer.Allocating = .init(a);
        var http: std.http.Server = .init(&in, &out.writer);
        var req = try http.receiveHead();
        const job = Job{ .chat = true, .ids = &.{ 1, 2, 3 }, .reasoning_budget = 0, .max_tokens = 9, .sampling = .{}, .presence = 0, .frequency = 0, .stop = &.{}, .stream = x[1] };
        var g = Generation{ .s = &s, .arena = a, .job = &job, .req = &req, .id = 1, .created = 5, .produced = 4 };
        try g.choose(x[0]);
        if (job.stream) try g.open();
        g.thinking = true;
        try g.emit("hm");
        g.thinking = false;
        try g.emit("Hey");
        if (job.stream) try t.expect(std.mem.indexOf(u8, out.written(), "Hey") != null);
        try g.call.appendSlice(a, "<function=f>\n<parameter=x>\n1\n</parameter>\n</function>");
        try g.finishCall(true);
        g.finish_reason = "tool_calls";
        try g.finish();
        for (x[2]) |want| {
            errdefer std.debug.print("{t}: no {s} in {s}\n", .{ x[0], want, out.written() });
            try t.expect(std.mem.indexOf(u8, out.written(), want) != null);
        }
    }
}

test "TimedReader reads data and times out cleanly on idle loopback TCP" {
    const t = std.testing;
    const io = t.io;
    const addr = try Io.net.IpAddress.parse("127.0.0.1", 0);
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    const client = try listener.socket.address.connect(io, .{ .mode = .stream });
    defer client.close(io);

    const server_stream = try listener.accept(io);
    defer server_stream.close(io);

    var send_buf: [16]u8 = undefined;
    var cw = client.writer(io, &send_buf);
    try cw.interface.writeAll("ping");
    try cw.interface.flush();

    var in_buf: [64]u8 = undefined;
    var reader: TimedReader = .init(server_stream, io, &in_buf, 50);
    var got: [4]u8 = undefined;
    try reader.interface.readSliceAll(&got);
    try t.expectEqualStrings("ping", &got);

    // No more bytes sent; idle read must time out with error.ReadFailed rather than hanging or panicking.
    var extra: [1]u8 = undefined;
    try t.expectError(error.ReadFailed, reader.interface.readSliceAll(&extra));
}
