//! Persistent warm HTTP server for GPU encoder-decoder speech recognition.
//!
//! Keeps one loaded `encdec_asr.Model` resident in VRAM with zero reload per request.
//! Serves OpenAI-compatible `POST /v1/audio/transcriptions` (both `multipart/form-data`
//! and raw `audio/wav`), plus `/health` and `/v1/models` immediately without waiting
//! on the GPU lock.
const std = @import("std");
const asr_model = @import("../models/encdec_asr.zig");
const mel = @import("../audio/log_mel.zig");
const http_server = @import("server.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const DEFAULT_MAX_UPLOAD_BYTES: usize = 25 << 20;
const MAX_CONNECTIONS: u32 = 64;
const READ_TIMEOUT_MS: i64 = 30 * 1000;
const MAX_BOUNDARY_LEN: usize = 200;

pub const Options = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 18089,
    alias: []const u8 = "asr",
    max_upload_bytes: usize = DEFAULT_MAX_UPLOAD_BYTES,
    max_tokens: usize = 224,
};

pub const ResponseFormat = enum {
    json,
    text,
    verbose_json,

    pub fn parse(raw: []const u8) !ResponseFormat {
        if (std.mem.eql(u8, raw, "json")) return .json;
        if (std.mem.eql(u8, raw, "text")) return .text;
        if (std.mem.eql(u8, raw, "verbose_json")) return .verbose_json;
        return error.UnsupportedResponseFormat;
    }

    pub fn contentType(self: ResponseFormat) []const u8 {
        return switch (self) {
            .text => "text/plain; charset=utf-8",
            .json, .verbose_json => "application/json",
        };
    }
};

pub const FormRequest = struct {
    audio: []const u8,
    model: ?[]const u8 = null,
    prompt: []const u8 = "",
    response_format: ResponseFormat = .json,
    language: ?[]const u8 = null,
};

const TranscribeResult = struct {
    text: []u8,
    duration_s: f64,
    inference_ms: f64,
    rtf: f64,
};

const Server = struct {
    gpa: Allocator,
    io: Io,
    model: ?*asr_model.Model,
    o: Options,
    connections: std.atomic.Value(u32) = .init(0),
    counter: std.atomic.Value(u64) = .init(1),
    gpu_lock: Io.Mutex = .init,
    log_lock: Io.Mutex = .init,
    log: *Io.Writer,
    /// Optional hook for unit tests without a GPU device.
    mock_transcribe: ?*const fn (Allocator, []const f32, asr_model.TranscribeOptions) anyerror![]u8 = null,

    fn transcribe(s: *Server, pcm: []const f32, opts: asr_model.TranscribeOptions) !TranscribeResult {
        const duration_s = @as(f64, @floatFromInt(pcm.len)) / @as(f64, @floatFromInt(mel.SAMPLE_RATE));
        const t0 = Io.Timestamp.now(s.io, .awake);
        const text = if (s.mock_transcribe) |fn_ptr|
            try fn_ptr(s.gpa, pcm, opts)
        else blk: {
            const m = s.model orelse return error.ModelNotLoaded;
            s.gpu_lock.lockUncancelable(s.io);
            defer s.gpu_lock.unlock(s.io);
            break :blk try m.transcribe(pcm, opts);
        };
        const t1 = Io.Timestamp.now(s.io, .awake);
        const inference_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
        const rtf = if (duration_s > 0) (inference_ms / 1000.0) / duration_s else 0.0;
        return .{
            .text = text,
            .duration_s = duration_s,
            .inference_ms = inference_ms,
            .rtf = rtf,
        };
    }
};

pub fn run(gpa: Allocator, io: Io, model: *asr_model.Model, o: Options, log: *Io.Writer) !void {
    var s = Server{
        .gpa = gpa,
        .io = io,
        .model = model,
        .o = o,
        .log = log,
    };
    const address = try Io.net.IpAddress.parseIp4(o.host, o.port);
    var listener = try address.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    try log.print("listening on http://{s}:{d} as {s} (asr, device={s})\n", .{
        o.host,
        o.port,
        o.alias,
        model.ctx.deviceName(),
    });
    try log.flush();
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

fn connection(s: *Server, stream: Io.net.Stream) void {
    defer {
        stream.close(s.io);
        _ = s.connections.fetchSub(1, .acq_rel);
    }
    var in_buf: [32 << 10]u8 = undefined;
    var out_buf: [16 << 10]u8 = undefined;
    var reader: http_server.TimedReader = .init(stream, s.io, &in_buf, READ_TIMEOUT_MS);
    var writer = stream.writer(s.io, &out_buf);
    var http: std.http.Server = .init(&reader.interface, &writer.interface);
    while (http.reader.state == .ready) {
        var req = http.receiveHead() catch return;
        route(s, &req) catch |e| {
            if (e != error.WriteFailed) std.debug.print("asr connection: {s}\n", .{@errorName(e)});
            return;
        };
    }
}

const ModelDescription = struct {
    id: []const u8,
    object: []const u8 = "model",
    created: i64,
    owned_by: []const u8 = "spindle",
    type: []const u8 = "audio_transcription",
};

fn now(io: Io) i64 {
    return Io.Timestamp.now(io, .real).toSeconds();
}

fn describe(s: *const Server) ModelDescription {
    return .{ .id = s.o.alias, .created = now(s.io) };
}

fn replyError(arena: Allocator, req: *std.http.Server.Request, status: std.http.Status, message: []const u8) !void {
    try http_server.reply(req, status, try http_server.errorBody(arena, status, message));
}

pub fn formatResponse(arena: Allocator, fmt: ResponseFormat, result: TranscribeResult) ![]u8 {
    return switch (fmt) {
        .text => arena.dupe(u8, result.text),
        .json => std.json.Stringify.valueAlloc(arena, .{ .text = result.text }, .{}),
        .verbose_json => std.json.Stringify.valueAlloc(arena, .{
            .task = "transcribe",
            .language = "english",
            .duration = result.duration_s,
            .text = result.text,
            .inference_ms = result.inference_ms,
            .rtf = result.rtf,
        }, .{}),
    };
}

fn headerValue(req: *const std.http.Server.Request, name: []const u8) ?[]const u8 {
    var it = req.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, name)) return h.value;
    }
    return null;
}

fn queryOf(target: []const u8) []const u8 {
    const idx = std.mem.indexOfScalar(u8, target, '?') orelse return "";
    return target[idx + 1 ..];
}

fn queryParam(arena: Allocator, query: []const u8, key: []const u8) !?[]const u8 {
    if (query.len == 0) return null;
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        if (pair.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
        if (!std.mem.eql(u8, pair[0..eq], key)) continue;
        const raw = try arena.dupe(u8, pair[eq + 1 ..]);
        for (raw) |*c| {
            if (c.* == '+') c.* = ' ';
        }
        return std.Uri.percentDecodeInPlace(raw);
    }
    return null;
}

fn isRawWavContentType(ct: []const u8) bool {
    const trimmed = std.mem.trim(u8, ct, " \t");
    const semi = std.mem.indexOfScalar(u8, trimmed, ';') orelse trimmed.len;
    const media = std.mem.trim(u8, trimmed[0..semi], " \t");
    return std.ascii.eqlIgnoreCase(media, "audio/wav") or
        std.ascii.eqlIgnoreCase(media, "audio/x-wav") or
        std.ascii.eqlIgnoreCase(media, "audio/wave");
}

fn route(s: *Server, req: *std.http.Server.Request) !void {
    var arena_state: std.heap.ArenaAllocator = .init(s.gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const full_target = try arena.dupe(u8, req.head.target);
    const path = http_server.pathOf(full_target);
    const query = queryOf(full_target);
    const get = req.head.method == .GET or req.head.method == .HEAD;

    if (std.mem.eql(u8, path, "/health")) {
        if (!get) return replyError(arena, req, .method_not_allowed, "use GET");
        return http_server.reply(req, .ok, "{\"status\":\"ok\"}");
    }
    if (std.mem.eql(u8, path, "/v1/models")) {
        if (!get) return replyError(arena, req, .method_not_allowed, "use GET");
        return http_server.reply(req, .ok, try std.json.Stringify.valueAlloc(arena, .{ .object = "list", .data = .{describe(s)} }, .{}));
    }
    const one = "/v1/models/";
    if (std.mem.startsWith(u8, path, one)) {
        if (!get) return replyError(arena, req, .method_not_allowed, "use GET");
        const id = std.Uri.percentDecodeInPlace(try arena.dupe(u8, path[one.len..]));
        if (!std.mem.eql(u8, id, s.o.alias)) return replyError(arena, req, .not_found, "unknown model");
        return http_server.reply(req, .ok, try std.json.Stringify.valueAlloc(arena, describe(s), .{}));
    }
    if (!std.mem.eql(u8, path, "/v1/audio/transcriptions")) {
        return replyError(arena, req, .not_found, "unknown endpoint");
    }
    if (req.head.method != .POST) {
        return replyError(arena, req, .method_not_allowed, "use POST");
    }
    if ((req.head.content_length orelse 0) > s.o.max_upload_bytes) {
        req.head.keep_alive = false;
        return replyError(arena, req, .payload_too_large, "upload exceeds maximum size");
    }
    const ct_raw = headerValue(req, "content-type") orelse "";
    const content_type = try arena.dupe(u8, ct_raw);

    var body_buf: [4096]u8 = undefined;
    const reader = try req.readerExpectContinue(&body_buf);
    req.head.target = path;
    const body = reader.allocRemaining(arena, .limited(s.o.max_upload_bytes)) catch |e| switch (e) {
        error.StreamTooLong => {
            req.head.keep_alive = false;
            return replyError(arena, req, .payload_too_large, "upload exceeds maximum size");
        },
        else => return e,
    };

    const form = if (isRawWavContentType(content_type)) blk: {
        var fmt: ResponseFormat = .json;
        if (try queryParam(arena, query, "response_format")) |rf| {
            fmt = ResponseFormat.parse(rf) catch {
                return replyError(arena, req, .bad_request, "unsupported response_format; use json, text, or verbose_json");
            };
        }
        const prompt = (try queryParam(arena, query, "prompt")) orelse "";
        break :blk FormRequest{
            .audio = body,
            .prompt = prompt,
            .response_format = fmt,
        };
    } else parseMultipart(arena, content_type, body) catch |e| switch (e) {
        error.InvalidContentType => return replyError(arena, req, .bad_request, "expected multipart/form-data or audio/wav"),
        error.InvalidMultipart => return replyError(arena, req, .bad_request, "malformed multipart/form-data payload"),
        error.MissingFile => return replyError(arena, req, .bad_request, "missing required file field"),
        error.EmptyFile => return replyError(arena, req, .bad_request, "uploaded audio file is empty"),
        error.UnsupportedResponseFormat => return replyError(arena, req, .bad_request, "unsupported response_format; use json, text, or verbose_json"),
        else => return e,
    };

    const pcm = parseWavPcm16Mono16k(arena, form.audio) catch |e| switch (e) {
        error.InvalidWav => return replyError(arena, req, .bad_request, "invalid WAV file"),
        error.UnsupportedWavFormat => return replyError(arena, req, .bad_request, "expected mono 16-bit PCM 16 kHz WAV"),
        error.AudioTooLong => return replyError(arena, req, .bad_request, "audio exceeds 30 second maximum window"),
        else => return e,
    };

    const req_id = s.counter.fetchAdd(1, .monotonic);
    const result = s.transcribe(pcm, .{
        .prompt = form.prompt,
        .max_tokens = s.o.max_tokens,
    }) catch |e| {
        const msg = try std.fmt.allocPrint(arena, "transcription failed: {s}", .{@errorName(e)});
        return replyError(arena, req, .internal_server_error, msg);
    };
    defer s.gpa.free(result.text);

    s.log_lock.lockUncancelable(s.io);
    s.log.print("asr {d}: audio={d:.2}s infer={d:.1}ms rtf={d:.3} chars={d}\n", .{
        req_id,
        result.duration_s,
        result.inference_ms,
        result.rtf,
        result.text.len,
    }) catch {};
    s.log.flush() catch {};
    s.log_lock.unlock(s.io);

    const payload = try formatResponse(arena, form.response_format, result);
    const headers = [_]std.http.Header{.{ .name = "content-type", .value = form.response_format.contentType() }};
    try req.respond(payload, .{ .status = .ok, .extra_headers = &headers });
}

/// Validates and decodes a mono 16-bit PCM 16 kHz WAV buffer into normalized `f32` samples.
pub fn parseWavPcm16Mono16k(gpa: Allocator, data: []const u8) ![]f32 {
    if (data.len < 44) return error.InvalidWav;
    if (!std.mem.eql(u8, data[0..4], "RIFF") or !std.mem.eql(u8, data[8..12], "WAVE")) {
        return error.InvalidWav;
    }
    var pos: usize = 12;
    var sample_rate: u32 = 0;
    var channels: u16 = 0;
    var bits_per_sample: u16 = 0;
    var audio_fmt: u16 = 0;
    var saw_fmt = false;
    var pcm_bytes: ?[]const u8 = null;

    while (pos + 8 <= data.len) {
        const id = data[pos .. pos + 4];
        const sz: usize = std.mem.readInt(u32, data[pos + 4 ..][0..4], .little);
        pos += 8;
        if (sz > data.len - pos) return error.InvalidWav;
        if (std.mem.eql(u8, id, "fmt ")) {
            if (sz < 16) return error.InvalidWav;
            audio_fmt = std.mem.readInt(u16, data[pos..][0..2], .little);
            channels = std.mem.readInt(u16, data[pos + 2 ..][0..2], .little);
            sample_rate = std.mem.readInt(u32, data[pos + 4 ..][0..4], .little);
            bits_per_sample = std.mem.readInt(u16, data[pos + 14 ..][0..2], .little);
            saw_fmt = true;
        } else if (std.mem.eql(u8, id, "data")) {
            pcm_bytes = data[pos .. pos + sz];
        }
        const padded_sz = sz + (sz & 1);
        if (padded_sz > data.len - pos) {
            pos = data.len;
        } else {
            pos += padded_sz;
        }
    }

    if (!saw_fmt) return error.InvalidWav;
    if (audio_fmt != 1 or channels != 1 or bits_per_sample != 16 or sample_rate != mel.SAMPLE_RATE) {
        return error.UnsupportedWavFormat;
    }
    const raw = pcm_bytes orelse return error.InvalidWav;
    if (raw.len % 2 != 0) return error.InvalidWav;
    const n_samples = raw.len / 2;
    if (n_samples > mel.CHUNK_SAMPLES) return error.AudioTooLong;
    const out = try gpa.alloc(f32, n_samples);
    for (0..n_samples) |i| {
        const s = std.mem.readInt(i16, raw[i * 2 ..][0..2], .little);
        out[i] = @as(f32, @floatFromInt(s)) / 32768.0;
    }
    return out;
}

/// Extracts the boundary string from a `multipart/form-data; boundary=...` header.
pub fn extractBoundary(content_type: []const u8) ![]const u8 {
    const semi = std.mem.indexOfScalar(u8, content_type, ';') orelse return error.InvalidContentType;
    const media = std.mem.trim(u8, content_type[0..semi], " \t");
    if (!std.ascii.eqlIgnoreCase(media, "multipart/form-data")) return error.InvalidContentType;

    var params = std.mem.splitScalar(u8, content_type[semi + 1 ..], ';');
    while (params.next()) |param| {
        const trimmed = std.mem.trim(u8, param, " \t");
        const eq = std.mem.indexOfScalar(u8, trimmed, '=') orelse continue;
        const key = std.mem.trim(u8, trimmed[0..eq], " \t");
        if (!std.ascii.eqlIgnoreCase(key, "boundary")) continue;
        var val = std.mem.trim(u8, trimmed[eq + 1 ..], " \t");
        if (val.len >= 2 and val[0] == '"' and val[val.len - 1] == '"') {
            val = val[1 .. val.len - 1];
        }
        if (val.len == 0 or val.len > MAX_BOUNDARY_LEN) return error.InvalidMultipart;
        if (std.mem.indexOfAny(u8, val, "\r\n") != null) return error.InvalidMultipart;
        return val;
    }
    return error.InvalidMultipart;
}

fn extractDispositionName(header_val: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, header_val, ';');
    const first = std.mem.trim(u8, it.next() orelse return null, " \t");
    if (!std.ascii.eqlIgnoreCase(first, "form-data")) return null;
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t");
        const eq = std.mem.indexOfScalar(u8, trimmed, '=') orelse continue;
        const key = std.mem.trim(u8, trimmed[0..eq], " \t");
        if (!std.ascii.eqlIgnoreCase(key, "name")) continue;
        var val = std.mem.trim(u8, trimmed[eq + 1 ..], " \t");
        if (val.len >= 2 and val[0] == '"' and val[val.len - 1] == '"') {
            val = val[1 .. val.len - 1];
        }
        if (val.len == 0) return null;
        return val;
    }
    return null;
}

fn findHeaderEnd(buf: []const u8) ?struct { end: usize, sep_len: usize } {
    if (std.mem.indexOf(u8, buf, "\r\n\r\n")) |idx| {
        return .{ .end = idx, .sep_len = 4 };
    }
    if (std.mem.indexOf(u8, buf, "\n\n")) |idx| {
        return .{ .end = idx, .sep_len = 2 };
    }
    return null;
}

/// Parses a `multipart/form-data` body with zero copies of the uploaded audio payload.
pub fn parseMultipart(arena: Allocator, content_type: []const u8, body: []const u8) !FormRequest {
    const boundary = try extractBoundary(content_type);
    const delim = try std.fmt.allocPrint(arena, "--{s}", .{boundary});
    const next_delim_crlf = try std.fmt.allocPrint(arena, "\r\n--{s}", .{boundary});
    const next_delim_lf = try std.fmt.allocPrint(arena, "\n--{s}", .{boundary});

    // Locate first boundary line.
    var pos: usize = 0;
    if (std.mem.startsWith(u8, body, delim)) {
        pos = delim.len;
    } else if (std.mem.indexOf(u8, body, next_delim_crlf)) |idx| {
        pos = idx + next_delim_crlf.len;
    } else if (std.mem.indexOf(u8, body, next_delim_lf)) |idx| {
        pos = idx + next_delim_lf.len;
    } else {
        return error.InvalidMultipart;
    }

    var file_data: ?[]const u8 = null;
    var model_name: ?[]const u8 = null;
    var prompt: []const u8 = "";
    var language: ?[]const u8 = null;
    var response_format: ResponseFormat = .json;
    var saw_closing = false;

    while (pos <= body.len) {
        if (std.mem.startsWith(u8, body[pos..], "--")) {
            saw_closing = true;
            break;
        }
        if (std.mem.startsWith(u8, body[pos..], "\r\n")) {
            pos += 2;
        } else if (std.mem.startsWith(u8, body[pos..], "\n")) {
            pos += 1;
        } else {
            return error.InvalidMultipart;
        }

        const hdr = findHeaderEnd(body[pos..]) orelse return error.InvalidMultipart;
        const headers_block = body[pos .. pos + hdr.end];
        pos += hdr.end + hdr.sep_len;

        var field_name: ?[]const u8 = null;
        var lines = std.mem.splitScalar(u8, headers_block, '\n');
        while (lines.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            if (line.len == 0) continue;
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            const hname = std.mem.trim(u8, line[0..colon], " \t");
            if (std.ascii.eqlIgnoreCase(hname, "content-disposition")) {
                const hval = std.mem.trim(u8, line[colon + 1 ..], " \t");
                field_name = extractDispositionName(hval);
            }
        }

        const rest = body[pos..];
        const next_idx_crlf = std.mem.indexOf(u8, rest, next_delim_crlf);
        const next_idx_lf = std.mem.indexOf(u8, rest, next_delim_lf);

        var part_end: usize = 0;
        var advance: usize = 0;
        if (next_idx_crlf != null and (next_idx_lf == null or next_idx_crlf.? <= next_idx_lf.?)) {
            part_end = next_idx_crlf.?;
            advance = part_end + next_delim_crlf.len;
        } else if (next_idx_lf != null) {
            part_end = next_idx_lf.?;
            advance = part_end + next_delim_lf.len;
        } else {
            return error.InvalidMultipart;
        }

        const payload = rest[0..part_end];
        pos += advance;

        if (field_name) |name| {
            if (std.mem.eql(u8, name, "file")) {
                file_data = payload;
            } else if (std.mem.eql(u8, name, "model")) {
                model_name = std.mem.trim(u8, payload, " \t\r\n");
            } else if (std.mem.eql(u8, name, "prompt")) {
                prompt = payload;
            } else if (std.mem.eql(u8, name, "language")) {
                language = std.mem.trim(u8, payload, " \t\r\n");
            } else if (std.mem.eql(u8, name, "response_format")) {
                const trimmed = std.mem.trim(u8, payload, " \t\r\n");
                response_format = try ResponseFormat.parse(trimmed);
            }
        }
    }

    if (!saw_closing) return error.InvalidMultipart;
    const audio = file_data orelse return error.MissingFile;
    if (audio.len == 0) return error.EmptyFile;
    return .{
        .audio = audio,
        .model = model_name,
        .prompt = prompt,
        .response_format = response_format,
        .language = language,
    };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn makeTestWav(gpa: Allocator, sample_rate: u32, channels: u16, bits: u16, audio_fmt: u16, n_samples: usize) ![]u8 {
    const bytes_per_sample = bits / 8;
    const data_len: usize = n_samples * channels * bytes_per_sample;
    const total: usize = 44 + data_len;
    const buf = try gpa.alloc(u8, total);
    @memset(buf, 0);
    @memcpy(buf[0..4], "RIFF");
    std.mem.writeInt(u32, buf[4..8], @intCast(total - 8), .little);
    @memcpy(buf[8..12], "WAVE");
    @memcpy(buf[12..16], "fmt ");
    std.mem.writeInt(u32, buf[16..20], 16, .little);
    std.mem.writeInt(u16, buf[20..22], audio_fmt, .little);
    std.mem.writeInt(u16, buf[22..24], channels, .little);
    std.mem.writeInt(u32, buf[24..28], sample_rate, .little);
    const byte_rate = sample_rate * channels * bytes_per_sample;
    std.mem.writeInt(u32, buf[28..32], byte_rate, .little);
    std.mem.writeInt(u16, buf[32..34], channels * bytes_per_sample, .little);
    std.mem.writeInt(u16, buf[34..36], bits, .little);
    @memcpy(buf[36..40], "data");
    std.mem.writeInt(u32, buf[40..44], @intCast(data_len), .little);
    return buf;
}

test "parseWavPcm16Mono16k accepts valid WAV and decodes samples accurately" {
    const t = std.testing;
    const wav = try makeTestWav(t.allocator, 16000, 1, 16, 1, 4);
    defer t.allocator.free(wav);
    std.mem.writeInt(i16, wav[44..46], 0, .little);
    std.mem.writeInt(i16, wav[46..48], 16384, .little);
    std.mem.writeInt(i16, wav[48..50], -16384, .little);
    std.mem.writeInt(i16, wav[50..52], -32768, .little);

    const pcm = try parseWavPcm16Mono16k(t.allocator, wav);
    defer t.allocator.free(pcm);
    try t.expectEqual(@as(usize, 4), pcm.len);
    try t.expectApproxEqAbs(@as(f32, 0.0), pcm[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.5), pcm[1], 1e-6);
    try t.expectApproxEqAbs(@as(f32, -0.5), pcm[2], 1e-6);
    try t.expectApproxEqAbs(@as(f32, -1.0), pcm[3], 1e-6);
}

test "parseWavPcm16Mono16k rejects malformed headers, wrong formats, and oversized audio" {
    const t = std.testing;
    try t.expectError(error.InvalidWav, parseWavPcm16Mono16k(t.allocator, "short"));

    const bad_magic = try makeTestWav(t.allocator, 16000, 1, 16, 1, 4);
    defer t.allocator.free(bad_magic);
    @memcpy(bad_magic[0..4], "XXXX");
    try t.expectError(error.InvalidWav, parseWavPcm16Mono16k(t.allocator, bad_magic));

    const bad_sz = try makeTestWav(t.allocator, 16000, 1, 16, 1, 4);
    defer t.allocator.free(bad_sz);
    std.mem.writeInt(u32, bad_sz[40..44], 0xFFFF_FFFF, .little);
    try t.expectError(error.InvalidWav, parseWavPcm16Mono16k(t.allocator, bad_sz));

    const odd_len = try makeTestWav(t.allocator, 16000, 1, 16, 1, 4);
    defer t.allocator.free(odd_len);
    std.mem.writeInt(u32, odd_len[40..44], 7, .little);
    try t.expectError(error.InvalidWav, parseWavPcm16Mono16k(t.allocator, odd_len));

    const stereo = try makeTestWav(t.allocator, 16000, 2, 16, 1, 4);
    defer t.allocator.free(stereo);
    try t.expectError(error.UnsupportedWavFormat, parseWavPcm16Mono16k(t.allocator, stereo));

    const rate48k = try makeTestWav(t.allocator, 48000, 1, 16, 1, 4);
    defer t.allocator.free(rate48k);
    try t.expectError(error.UnsupportedWavFormat, parseWavPcm16Mono16k(t.allocator, rate48k));

    const float_fmt = try makeTestWav(t.allocator, 16000, 1, 32, 3, 4);
    defer t.allocator.free(float_fmt);
    try t.expectError(error.UnsupportedWavFormat, parseWavPcm16Mono16k(t.allocator, float_fmt));

    const too_long = try makeTestWav(t.allocator, 16000, 1, 16, 1, mel.CHUNK_SAMPLES + 1);
    defer t.allocator.free(too_long);
    try t.expectError(error.AudioTooLong, parseWavPcm16Mono16k(t.allocator, too_long));
}

test "extractBoundary handles quotes, case, and rejects malformed headers" {
    const t = std.testing;
    try t.expectEqualStrings("abc123", try extractBoundary("multipart/form-data; boundary=abc123"));
    try t.expectEqualStrings("abc-123", try extractBoundary("Multipart/Form-Data; charset=utf-8; Boundary=\"abc-123\""));
    try t.expectError(error.InvalidContentType, extractBoundary("application/json"));
    try t.expectError(error.InvalidContentType, extractBoundary("multipart/form-data"));
    try t.expectError(error.InvalidMultipart, extractBoundary("multipart/form-data; boundary="));
    try t.expectError(error.InvalidMultipart, extractBoundary("multipart/form-data; boundary=\"\""));
    try t.expectError(error.InvalidMultipart, extractBoundary("multipart/form-data; boundary=a\r\nb"));

    var long_buf: [MAX_BOUNDARY_LEN + 40]u8 = undefined;
    const prefix = "multipart/form-data; boundary=";
    @memcpy(long_buf[0..prefix.len], prefix);
    @memset(long_buf[prefix.len..], 'x');
    try t.expectError(error.InvalidMultipart, extractBoundary(&long_buf));
}

test "parseMultipart parses file and optional fields cleanly" {
    const t = std.testing;
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const body =
        "--BND\r\n" ++
        "Content-Disposition: form-data; name=\"model\"\r\n\r\n" ++
        "asr-local\r\n" ++
        "--BND\r\n" ++
        "Content-Disposition: form-data; name=\"prompt\"\r\n\r\n" ++
        "technical terms\r\n" ++
        "--BND\r\n" ++
        "Content-Disposition: form-data; name=\"response_format\"\r\n\r\n" ++
        "verbose_json\r\n" ++
        "--BND\r\n" ++
        "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n" ++
        "Content-Type: audio/wav\r\n\r\n" ++
        "RIFFDATA\r\n" ++
        "--BND--\r\n";

    const parsed = try parseMultipart(a, "multipart/form-data; boundary=BND", body);
    try t.expectEqualStrings("RIFFDATA", parsed.audio);
    try t.expectEqualStrings("asr-local", parsed.model.?);
    try t.expectEqualStrings("technical terms", parsed.prompt);
    try t.expectEqual(ResponseFormat.verbose_json, parsed.response_format);
}

test "parseMultipart handles LF-only endings and rejects malformed boundaries without panic" {
    const t = std.testing;
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const lf_body =
        "--B\n" ++
        "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\n\n" ++
        "XYZ\n" ++
        "--B--\n";
    const ok = try parseMultipart(a, "multipart/form-data; boundary=B", lf_body);
    try t.expectEqualStrings("XYZ", ok.audio);
    try t.expectEqual(ResponseFormat.json, ok.response_format);

    // Missing closing boundary.
    try t.expectError(error.InvalidMultipart, parseMultipart(a, "multipart/form-data; boundary=B", "--B\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nabc"));
    // Truncated header section.
    try t.expectError(error.InvalidMultipart, parseMultipart(a, "multipart/form-data; boundary=B", "--B\r\nContent-Disposition: form-data"));
    // Missing initial boundary.
    try t.expectError(error.InvalidMultipart, parseMultipart(a, "multipart/form-data; boundary=B", "garbage"));
    // Missing file field.
    try t.expectError(error.MissingFile, parseMultipart(a, "multipart/form-data; boundary=B", "--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhi\r\n--B--\r\n"));
    // Empty file field.
    try t.expectError(error.EmptyFile, parseMultipart(a, "multipart/form-data; boundary=B", "--B\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n\r\n--B--\r\n"));
    // Unknown response format.
    try t.expectError(error.UnsupportedResponseFormat, parseMultipart(a, "multipart/form-data; boundary=B", "--B\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nsrt\r\n--B\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nabc\r\n--B--\r\n"));
}

test "formatResponse serializes json, text, and verbose_json" {
    const t = std.testing;
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const res = TranscribeResult{
        .text = try a.dupe(u8, "hello \"world\""),
        .duration_s = 2.5,
        .inference_ms = 125.0,
        .rtf = 0.05,
    };

    try t.expectEqualStrings("hello \"world\"", try formatResponse(a, .text, res));
    try t.expectEqualStrings("{\"text\":\"hello \\\"world\\\"\"}", try formatResponse(a, .json, res));

    const vjson = try formatResponse(a, .verbose_json, res);
    try t.expect(std.mem.indexOf(u8, vjson, "\"task\":\"transcribe\"") != null);
    try t.expect(std.mem.indexOf(u8, vjson, "\"duration\":2.5") != null);
    try t.expect(std.mem.indexOf(u8, vjson, "\"inference_ms\":125") != null);
    try t.expect(std.mem.indexOf(u8, vjson, "\"rtf\":0.05") != null);
    try t.expect(std.mem.indexOf(u8, vjson, "\"text\":\"hello \\\"world\\\"\"") != null);
}

fn mockTranscribe(gpa: Allocator, pcm: []const f32, opts: asr_model.TranscribeOptions) anyerror![]u8 {
    return std.fmt.allocPrint(gpa, "samples={d} prompt={s}", .{ pcm.len, opts.prompt });
}

fn exchange(arena: Allocator, s: *Server, request: []const u8) ![]const u8 {
    var in: Io.Reader = .fixed(request);
    var out: Io.Writer.Allocating = .init(arena);
    var http: std.http.Server = .init(&in, &out.writer);
    var req = try http.receiveHead();
    try route(s, &req);
    return out.written();
}

test "ASR HTTP routing covers health, models, raw WAV, multipart, and error paths" {
    const t = std.testing;
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var log: Io.Writer.Discarding = .init(&.{});
    var s = Server{
        .gpa = t.allocator,
        .io = t.io,
        .model = null,
        .o = .{ .alias = "speech-test", .max_upload_bytes = 2048 },
        .log = &log.writer,
        .mock_transcribe = mockTranscribe,
    };

    const health = try exchange(a, &s, "GET /health HTTP/1.1\r\n\r\n");
    try t.expectEqualStrings("200", health["HTTP/1.1 ".len..][0..3]);
    try t.expect(std.mem.indexOf(u8, health, "{\"status\":\"ok\"}") != null);

    const models = try exchange(a, &s, "GET /v1/models HTTP/1.1\r\n\r\n");
    try t.expectEqualStrings("200", models["HTTP/1.1 ".len..][0..3]);
    try t.expect(std.mem.indexOf(u8, models, "\"id\":\"speech-test\"") != null);

    const one = try exchange(a, &s, "GET /v1/models/speech-test HTTP/1.1\r\n\r\n");
    try t.expectEqualStrings("200", one["HTTP/1.1 ".len..][0..3]);

    const miss = try exchange(a, &s, "GET /v1/models/nope HTTP/1.1\r\n\r\n");
    try t.expectEqualStrings("404", miss["HTTP/1.1 ".len..][0..3]);

    const method_err = try exchange(a, &s, "GET /v1/audio/transcriptions HTTP/1.1\r\n\r\n");
    try t.expectEqualStrings("405", method_err["HTTP/1.1 ".len..][0..3]);

    const not_found = try exchange(a, &s, "GET /v1/other HTTP/1.1\r\n\r\n");
    try t.expectEqualStrings("404", not_found["HTTP/1.1 ".len..][0..3]);

    const too_big = try exchange(a, &s, "POST /v1/audio/transcriptions HTTP/1.1\r\ncontent-length: 9999\r\ncontent-type: audio/wav\r\n\r\n");
    try t.expectEqualStrings("413", too_big["HTTP/1.1 ".len..][0..3]);

    const bad_wav = try exchange(a, &s, "POST /v1/audio/transcriptions HTTP/1.1\r\ncontent-type: audio/wav\r\ncontent-length: 5\r\n\r\nhello");
    try t.expectEqualStrings("400", bad_wav["HTTP/1.1 ".len..][0..3]);
    try t.expect(std.mem.indexOf(u8, bad_wav, "invalid WAV") != null);

    const bad_mp = try exchange(a, &s, "POST /v1/audio/transcriptions HTTP/1.1\r\ncontent-type: multipart/form-data; boundary=X\r\ncontent-length: 3\r\n\r\nbad");
    try t.expectEqualStrings("400", bad_mp["HTTP/1.1 ".len..][0..3]);

    // Valid raw audio/wav with query params.
    const wav = try makeTestWav(a, 16000, 1, 16, 1, 16);
    const raw_req = try std.fmt.allocPrint(
        a,
        "POST /v1/audio/transcriptions?response_format=text&prompt=hi+there HTTP/1.1\r\ncontent-type: audio/wav\r\ncontent-length: {d}\r\n\r\n{s}",
        .{ wav.len, wav },
    );
    const raw_resp = try exchange(a, &s, raw_req);
    try t.expectEqualStrings("200", raw_resp["HTTP/1.1 ".len..][0..3]);
    try t.expect(std.mem.endsWith(u8, raw_resp, "samples=16 prompt=hi there"));

    // Valid multipart/form-data upload returning JSON.
    const mp_body = try std.fmt.allocPrint(
        a,
        "--ZZ\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nctx\r\n--ZZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"t.wav\"\r\n\r\n{s}\r\n--ZZ--\r\n",
        .{wav},
    );
    const mp_req = try std.fmt.allocPrint(
        a,
        "POST /v1/audio/transcriptions HTTP/1.1\r\ncontent-type: multipart/form-data; boundary=ZZ\r\ncontent-length: {d}\r\n\r\n{s}",
        .{ mp_body.len, mp_body },
    );
    const mp_resp = try exchange(a, &s, mp_req);
    try t.expectEqualStrings("200", mp_resp["HTTP/1.1 ".len..][0..3]);
    try t.expect(std.mem.endsWith(u8, mp_resp, "{\"text\":\"samples=16 prompt=ctx\"}"));
}
