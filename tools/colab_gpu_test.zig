//! Pure-Zig Colab GPU test matrix runner for `spindle`.
//!
//! Spawns ephemeral Colab GPU runtimes (via the `colab` CLI, locally or over SSH),
//! uploads a Linux x86_64 `spindle` binary, executes `cuda-test` (and optional Vulkan
//! device probe), writes a structured JSON matrix report, and guarantees `colab stop`
//! cleanup via `defer` so active assignments return to 0 and burn rate to 0.00/hr.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const DEFAULT_GPU_LIST = "T4,L4,G4,A100,H100";
pub const DEFAULT_OUT_PATH = "colab-gpu-matrix.json";
pub const DEFAULT_AUTH = "adc";

pub const Config = struct {
    colab_host: ?[]const u8 = null,
    gpu_list_raw: []const u8 = DEFAULT_GPU_LIST,
    out_path: []const u8 = DEFAULT_OUT_PATH,
    auth: []const u8 = DEFAULT_AUTH,
    binary_path: ?[]const u8 = null,
    check_vulkan: bool = false,
    dry_run: bool = false,
};

pub const GpuResult = struct {
    requested_gpu: []const u8,
    session: []const u8 = "",
    status: []const u8 = "pending",
    gpu_name: []const u8 = "",
    arch: []const u8 = "",
    sm_count: u32 = 0,
    vram_mib: u64 = 0,
    driver_cuda: []const u8 = "",
    cuda_smoke_ok: bool = false,
    kernel_accuracy_ok: bool = false,
    cuda_kernels_passed: u32 = 0,
    upload_gbps: f64 = 0.0,
    download_gbps: f64 = 0.0,
    vulkan_checked: bool = false,
    vulkan_available: bool = false,
    vulkan_device: []const u8 = "",
    duration_ms: i64 = 0,
    error_detail: []const u8 = "",
};

pub const CleanupSummary = struct {
    zero_active_confirmed: bool = false,
    usage_line: []const u8 = "",
    active_assignments: ?u32 = null,
};

pub const MatrixReport = struct {
    timestamp_unix: i64,
    total_duration_ms: i64,
    colab_auth: []const u8,
    colab_host: []const u8,
    results: []const GpuResult,
    cleanup: CleanupSummary,
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var stdout_buf: [8192]u8 = undefined;
    var stdout_w = Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var cfg = Config{};
    // Apply environment variable defaults before CLI flags.
    if (std.c.getenv("SPINDLE_COLAB_HOST")) |v| cfg.colab_host = std.mem.span(v);
    if (std.c.getenv("SPINDLE_COLAB_GPUS")) |v| cfg.gpu_list_raw = std.mem.span(v);
    if (std.c.getenv("SPINDLE_COLAB_OUT")) |v| cfg.out_path = std.mem.span(v);
    if (std.c.getenv("SPINDLE_COLAB_AUTH")) |v| cfg.auth = std.mem.span(v);
    if (std.c.getenv("SPINDLE_COLAB_BINARY")) |v| cfg.binary_path = std.mem.span(v);

    parseArgs(&cfg, args[1..]) catch |err| {
        if (err == error.ShowHelp) {
            try printUsage(out);
            return;
        }
        try out.print("error: invalid arguments ({s})\n", .{@errorName(err)});
        try printUsage(out);
        return err;
    };

    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const gpus = try parseGpuList(arena, cfg.gpu_list_raw);
    const t_start = Io.Timestamp.now(io, .awake);
    const ts_unix = Io.Timestamp.now(io, .real).toSeconds();

    try out.print("colab-gpu-test: host={s} auth={s} gpus={s} out={s} vulkan={} dry_run={}\n", .{
        cfg.colab_host orelse "local",
        cfg.auth,
        cfg.gpu_list_raw,
        cfg.out_path,
        cfg.check_vulkan,
        cfg.dry_run,
    });
    try out.flush();

    var results = try arena.alloc(GpuResult, gpus.len);
    for (gpus, 0..) |gpu, i| {
        results[i] = .{ .requested_gpu = gpu };
    }

    var cleanup = CleanupSummary{};
    if (cfg.dry_run) {
        for (results) |*r| r.status = "dry_run";
        cleanup.zero_active_confirmed = true;
        cleanup.usage_line = "dry_run";
    } else {
        const local_bin = cfg.binary_path orelse return error.MissingBinaryPath;
        try Io.Dir.cwd().access(io, local_bin, .{});
        try out.print("colab-gpu-test: using binary {s}\n", .{local_bin});
        try out.flush();

        // If using a remote colab host over SSH, copy the binary once to /tmp on that host.
        const remote_stage = "/tmp/spindle-colab-linux";
        const upload_src = if (cfg.colab_host) |host| blk: {
            try out.print("staging binary to {s}:{s} ...\n", .{ host, remote_stage });
            try out.flush();
            try runScp(gpa, io, local_bin, host, remote_stage);
            break :blk remote_stage;
        } else local_bin;

        for (results) |*res| {
            const t_gpu = Io.Timestamp.now(io, .awake);
            runOneGpu(arena, gpa, io, cfg, upload_src, ts_unix, res, out) catch |err| {
                if (res.error_detail.len == 0) res.error_detail = try arena.dupe(u8, @errorName(err));
                if (std.mem.eql(u8, res.status, "pending")) res.status = "error";
                try out.print("  [{s}] ERROR: {s}\n", .{ res.requested_gpu, res.error_detail });
                try out.flush();
            };
            res.duration_ms = t_gpu.durationTo(Io.Timestamp.now(io, .awake)).toMilliseconds();
        }

        // Verify Colab usage after all sessions are stopped.
        cleanup = checkColabUsage(arena, gpa, io, cfg) catch |err| CleanupSummary{
            .zero_active_confirmed = false,
            .usage_line = try std.fmt.allocPrint(arena, "usage check failed: {s}", .{@errorName(err)}),
        };
    }

    const total_ms = t_start.durationTo(Io.Timestamp.now(io, .awake)).toMilliseconds();
    const report = MatrixReport{
        .timestamp_unix = ts_unix,
        .total_duration_ms = total_ms,
        .colab_auth = cfg.auth,
        .colab_host = cfg.colab_host orelse "local",
        .results = results,
        .cleanup = cleanup,
    };
    const json = try formatReportJson(arena, report);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg.out_path, .data = json });
    try out.print("wrote report: {s} ({d} bytes, total={d}ms, zero_active={})\n", .{
        cfg.out_path,
        json.len,
        total_ms,
        cleanup.zero_active_confirmed,
    });
    try out.flush();

    if (!cfg.dry_run) {
        var any_fail = false;
        for (results) |r| {
            if (!std.mem.eql(u8, r.status, "pass")) any_fail = true;
        }
        if (!cleanup.zero_active_confirmed) {
            try out.print("WARNING: could not confirm 0 active Colab assignments ({s})\n", .{cleanup.usage_line});
            try out.flush();
            return error.ActiveAssignmentsRemain;
        }
        if (any_fail) return error.MatrixFailed;
    }
}

fn printUsage(out: *Io.Writer) !void {
    try out.writeAll(
        \\usage: colab-gpu-test [options]
        \\  --colab-host <host>   SSH host running the colab CLI (env: SPINDLE_COLAB_HOST)
        \\  --gpu-list <csv>      Comma-separated GPU types (default: T4,L4,G4,A100,H100; env: SPINDLE_COLAB_GPUS)
        \\  --binary <path>       Path to prebuilt x86_64-linux-gnu spindle binary (env: SPINDLE_COLAB_BINARY)
        \\  --out <path>          Output JSON matrix report path (default: colab-gpu-matrix.json; env: SPINDLE_COLAB_OUT)
        \\  --auth <adc|oauth2>   Colab auth strategy (default: adc; env: SPINDLE_COLAB_AUTH)
        \\  --vulkan              Also probe Vulkan device availability on the Colab VM
        \\  --dry-run             Validate flags and write a planned matrix JSON without creating VMs
        \\  --help                Show this help text
        \\
    );
}

fn parseArgs(cfg: *Config, args: []const []const u8) !void {
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            return error.ShowHelp;
        } else if (std.mem.eql(u8, a, "--vulkan")) {
            cfg.check_vulkan = true;
        } else if (std.mem.eql(u8, a, "--dry-run")) {
            cfg.dry_run = true;
        } else if (std.mem.eql(u8, a, "--colab-host")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.colab_host = args[i];
        } else if (std.mem.eql(u8, a, "--gpu-list")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.gpu_list_raw = args[i];
        } else if (std.mem.eql(u8, a, "--out")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.out_path = args[i];
        } else if (std.mem.eql(u8, a, "--auth")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.auth = args[i];
        } else if (std.mem.eql(u8, a, "--binary")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.binary_path = args[i];
        } else {
            return error.InvalidArguments;
        }
    }
    if (!std.mem.eql(u8, cfg.auth, "adc") and !std.mem.eql(u8, cfg.auth, "oauth2")) {
        return error.InvalidAuth;
    }
}

pub fn parseGpuList(gpa: Allocator, csv: []const u8) ![][]const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer list.deinit(gpa);
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len == 0) continue;
        for (trimmed) |ch| {
            if (!std.ascii.isAlphanumeric(ch) and ch != '_' and ch != '-') return error.InvalidGpuName;
        }
        try list.append(gpa, trimmed);
    }
    if (list.items.len == 0) return error.EmptyGpuList;
    return list.toOwnedSlice(gpa);
}

fn runOneGpu(
    arena: Allocator,
    gpa: Allocator,
    io: Io,
    cfg: Config,
    upload_src: []const u8,
    ts_unix: i64,
    res: *GpuResult,
    out: *Io.Writer,
) !void {
    const sess = try std.fmt.allocPrint(arena, "spindle-ci-{s}-{d}", .{ res.requested_gpu, ts_unix });
    res.session = sess;
    try out.print("  [{s}] creating session {s} ...\n", .{ res.requested_gpu, sess });
    try out.flush();

    var session_needs_stop = true;
    defer if (session_needs_stop) {
        stopSessionWithRetry(gpa, io, cfg, sess, out);
    };

    const new_cmd = try std.fmt.allocPrint(
        arena,
        "colab --auth={s} new --gpu {s} -s {s}",
        .{ cfg.auth, res.requested_gpu, sess },
    );
    const new_res = try runShell(gpa, io, cfg.colab_host, new_cmd);
    defer gpa.free(new_res.stdout);
    defer gpa.free(new_res.stderr);
    if (!new_res.ok) {
        res.status = "alloc_failed";
        res.error_detail = try arena.dupe(u8, firstNonEmptyLine(new_res.stderr, new_res.stdout, "colab new failed"));
        return;
    }

    try out.print("  [{s}] uploading spindle binary ...\n", .{res.requested_gpu});
    try out.flush();
    const up_cmd = try std.fmt.allocPrint(
        arena,
        "colab --auth={s} upload -s {s} {s} /content/spindle",
        .{ cfg.auth, sess, upload_src },
    );
    const up_res = try runShell(gpa, io, cfg.colab_host, up_cmd);
    defer gpa.free(up_res.stdout);
    defer gpa.free(up_res.stderr);
    if (!up_res.ok) {
        res.status = "upload_failed";
        res.error_detail = try arena.dupe(u8, firstNonEmptyLine(up_res.stderr, up_res.stdout, "colab upload failed"));
        return;
    }

    try out.print("  [{s}] running cuda-test ...\n", .{res.requested_gpu});
    try out.flush();
    const test_cmd = try std.fmt.allocPrint(
        arena,
        "colab --auth={s} ssh -s {s} -- 'chmod +x /content/spindle && /content/spindle cuda-test'",
        .{ cfg.auth, sess },
    );
    const test_res = try runShell(gpa, io, cfg.colab_host, test_cmd);
    defer gpa.free(test_res.stdout);
    defer gpa.free(test_res.stderr);
    parseCudaTestOutput(arena, test_res.stdout, res);
    if (test_res.ok and res.cuda_smoke_ok and res.kernel_accuracy_ok) {
        res.status = "pass";
    } else {
        res.status = "fail";
        if (res.error_detail.len == 0) {
            res.error_detail = try arena.dupe(u8, firstNonEmptyLine(test_res.stderr, test_res.stdout, "cuda-test failed"));
        }
    }

    if (cfg.check_vulkan) {
        res.vulkan_checked = true;
        const vk_cmd = try std.fmt.allocPrint(
            arena,
            "colab --auth={s} ssh -s {s} -- '/content/spindle devices'",
            .{ cfg.auth, sess },
        );
        const vk_res = try runShell(gpa, io, cfg.colab_host, vk_cmd);
        defer gpa.free(vk_res.stdout);
        defer gpa.free(vk_res.stderr);
        if (vk_res.ok) {
            parseVulkanOutput(arena, vk_res.stdout, res);
        }
    }

    try out.print("  [{s}] {s}: {s} ({s}) up={d:.1} GB/s down={d:.1} GB/s kernels={d}\n", .{
        res.requested_gpu,
        res.status,
        res.gpu_name,
        res.arch,
        res.upload_gbps,
        res.download_gbps,
        res.cuda_kernels_passed,
    });
    try out.flush();
    // Defer still stops the session right here.
    session_needs_stop = true;
}

fn stopSessionWithRetry(gpa: Allocator, io: Io, cfg: Config, sess: []const u8, out: *Io.Writer) void {
    var cmd_buf: [256]u8 = undefined;
    const stop_cmd = std.fmt.bufPrint(&cmd_buf, "colab --auth={s} stop -s {s}", .{ cfg.auth, sess }) catch return;
    var attempt: usize = 0;
    while (attempt < 3) : (attempt += 1) {
        const r = runShell(gpa, io, cfg.colab_host, stop_cmd) catch {
            Io.sleep(io, .fromMilliseconds(500), .awake) catch {};
            continue;
        };
        defer gpa.free(r.stdout);
        defer gpa.free(r.stderr);
        if (r.ok) {
            out.print("  [cleanup] stopped session {s}\n", .{sess}) catch {};
            out.flush() catch {};
            return;
        }
        Io.sleep(io, .fromMilliseconds(500), .awake) catch {};
    }
    out.print("  [cleanup] WARNING: failed to confirm stop for session {s}\n", .{sess}) catch {};
    out.flush() catch {};
}

fn checkColabUsage(arena: Allocator, gpa: Allocator, io: Io, cfg: Config) !CleanupSummary {
    const cmd = try std.fmt.allocPrint(arena, "colab --auth={s} usage", .{cfg.auth});
    const r = try runShell(gpa, io, cfg.colab_host, cmd);
    defer gpa.free(r.stdout);
    defer gpa.free(r.stderr);
    return parseUsageSummary(arena, r.stdout);
}

pub fn parseUsageSummary(arena: Allocator, output: []const u8) !CleanupSummary {
    var s = CleanupSummary{};
    var zero_rate = false;
    var lines = std.mem.splitScalar(u8, output, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "Usage rate:")) {
            s.usage_line = try arena.dupe(u8, line);
            if (std.mem.indexOf(u8, line, "0.00/hr") != null) zero_rate = true;
        } else if (std.mem.startsWith(u8, line, "Active assignments:")) {
            const val_str = std.mem.trim(u8, line["Active assignments:".len..], " \t");
            s.active_assignments = std.fmt.parseInt(u32, val_str, 10) catch null;
        }
    }
    s.zero_active_confirmed = zero_rate and (s.active_assignments orelse 1) == 0;
    return s;
}

const CmdOutput = struct {
    ok: bool,
    stdout: []u8,
    stderr: []u8,
};

fn runScp(gpa: Allocator, io: Io, local_path: []const u8, host: []const u8, remote_path: []const u8) !void {
    const dst = try std.fmt.allocPrint(gpa, "{s}:{s}", .{ host, remote_path });
    defer gpa.free(dst);
    const res = try std.process.run(gpa, io, .{
        .argv = &.{ "scp", local_path, dst },
        .stdout_limit = .limited(1 << 20),
        .stderr_limit = .limited(1 << 20),
    });
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);
    switch (res.term) {
        .exited => |code| if (code != 0) return error.ScpFailed,
        else => return error.ScpFailed,
    }
}

fn runShell(gpa: Allocator, io: Io, host: ?[]const u8, cmd: []const u8) !CmdOutput {
    const wrapped = try std.fmt.allocPrint(gpa, "bash -lc \"{s}\"", .{cmd});
    defer gpa.free(wrapped);
    const argv: []const []const u8 = if (host) |h|
        &.{ "ssh", h, wrapped }
    else
        &.{ "bash", "-lc", cmd };
    const res = try std.process.run(gpa, io, .{
        .argv = argv,
        .stdout_limit = .limited(4 << 20),
        .stderr_limit = .limited(1 << 20),
    });
    const ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    return .{ .ok = ok, .stdout = res.stdout, .stderr = res.stderr };
}

fn firstNonEmptyLine(a: []const u8, b: []const u8, fallback: []const u8) []const u8 {
    for ([_][]const u8{ a, b }) |src| {
        var it = std.mem.splitScalar(u8, src, '\n');
        while (it.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len > 0) return line;
        }
    }
    return fallback;
}

pub fn parseCudaTestOutput(arena: Allocator, output: []const u8, res: *GpuResult) void {
    var saw_nested_pass = false;
    var lines = std.mem.splitScalar(u8, output, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "cuda-test [")) {
            parseCudaHeader(arena, line, res);
        } else if (std.mem.startsWith(u8, line, "PASS 3 nested contexts")) {
            saw_nested_pass = true;
        } else if (std.mem.startsWith(u8, line, "PASS 64 MiB pinned round trip")) {
            parseBandwidthLine(line, res);
        } else if (std.mem.startsWith(u8, line, "PASS ") and std.mem.endsWith(u8, line, " CUDA kernels")) {
            const mid = std.mem.trim(u8, line["PASS ".len .. line.len - " CUDA kernels".len], " \t");
            res.cuda_kernels_passed = std.fmt.parseInt(u32, mid, 10) catch 0;
            res.kernel_accuracy_ok = res.cuda_kernels_passed > 0;
        } else if (std.mem.indexOf(u8, line, " FAIL ") != null and res.error_detail.len == 0) {
            res.kernel_accuracy_ok = false;
            res.error_detail = arena.dupe(u8, line) catch "";
        }
    }
    res.cuda_smoke_ok = saw_nested_pass and (res.upload_gbps > 0.0) and (res.download_gbps > 0.0);
}

fn parseCudaHeader(arena: Allocator, line: []const u8, res: *GpuResult) void {
    const close_bracket = std.mem.indexOf(u8, line, "] ") orelse return;
    const after = line[close_bracket + 2 ..];
    const sm_idx = std.mem.indexOf(u8, after, " sm_") orelse return;
    res.gpu_name = arena.dupe(u8, std.mem.trim(u8, after[0..sm_idx], " \t")) catch "";
    const sm_rest = after[sm_idx + 1 ..];
    const comma1 = std.mem.indexOfScalar(u8, sm_rest, ',') orelse sm_rest.len;
    res.arch = arena.dupe(u8, std.mem.trim(u8, sm_rest[0..comma1], " \t")) catch "";

    if (std.mem.indexOf(u8, sm_rest, " SMs")) |sms_end| {
        const prefix = sm_rest[0..sms_end];
        if (std.mem.lastIndexOfScalar(u8, prefix, ' ')) |sp| {
            res.sm_count = std.fmt.parseInt(u32, prefix[sp + 1 ..], 10) catch 0;
        }
    }
    if (std.mem.indexOf(u8, sm_rest, " MiB")) |mib_end| {
        const prefix = sm_rest[0..mib_end];
        if (std.mem.lastIndexOfScalar(u8, prefix, ' ')) |sp| {
            res.vram_mib = std.fmt.parseInt(u64, prefix[sp + 1 ..], 10) catch 0;
        }
    }
    if (std.mem.indexOf(u8, sm_rest, "driver CUDA ")) |drv_idx| {
        const drv_rest = sm_rest[drv_idx + "driver CUDA ".len ..];
        const comma = std.mem.indexOfScalar(u8, drv_rest, ',') orelse drv_rest.len;
        res.driver_cuda = arena.dupe(u8, std.mem.trim(u8, drv_rest[0..comma], " \t")) catch "";
    }
}

fn parseBandwidthLine(line: []const u8, res: *GpuResult) void {
    if (std.mem.indexOf(u8, line, "up ")) |up_idx| {
        const rest = line[up_idx + "up ".len ..];
        if (std.mem.indexOf(u8, rest, " GB/s")) |end| {
            res.upload_gbps = std.fmt.parseFloat(f64, std.mem.trim(u8, rest[0..end], " \t")) catch 0.0;
        }
    }
    if (std.mem.indexOf(u8, line, "down ")) |dn_idx| {
        const rest = line[dn_idx + "down ".len ..];
        if (std.mem.indexOf(u8, rest, " GB/s")) |end| {
            res.download_gbps = std.fmt.parseFloat(f64, std.mem.trim(u8, rest[0..end], " \t")) catch 0.0;
        }
    }
}

fn parseVulkanOutput(arena: Allocator, output: []const u8, res: *GpuResult) void {
    var lines = std.mem.splitScalar(u8, output, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "[0] ")) {
            const rest = line[4..];
            const end = std.mem.indexOf(u8, rest, " uuid=") orelse rest.len;
            res.vulkan_available = true;
            res.vulkan_device = arena.dupe(u8, std.mem.trim(u8, rest[0..end], " \t")) catch "";
            return;
        }
    }
}

pub fn formatReportJson(arena: Allocator, report: MatrixReport) ![]u8 {
    return std.json.Stringify.valueAlloc(arena, report, .{ .whitespace = .indent_2 });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "parseGpuList splits CSV and rejects empty or unsafe entries" {
    const t = std.testing;
    const gpus = try parseGpuList(t.allocator, "T4, L4 , A100,H100");
    defer t.allocator.free(gpus);
    try t.expectEqual(@as(usize, 4), gpus.len);
    try t.expectEqualStrings("T4", gpus[0]);
    try t.expectEqualStrings("L4", gpus[1]);
    try t.expectEqualStrings("A100", gpus[2]);
    try t.expectEqualStrings("H100", gpus[3]);
    try t.expectError(error.EmptyGpuList, parseGpuList(t.allocator, " , "));
    try t.expectError(error.InvalidGpuName, parseGpuList(t.allocator, "T4;rm -rf /"));
}

test "parseCudaTestOutput extracts GPU metadata, bandwidth, and kernel pass count" {
    const t = std.testing;
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const sample =
        \\cuda-test [0] Tesla T4 sm_75, 40 SMs, 15102 MiB, driver CUDA 12.4, seed=0x5eedc0da
        \\PASS 3 nested contexts, rejected PTX with JIT log, wrong block size and wrong arguments
        \\PASS 64 MiB pinned round trip in a stream: up 12.3 GB/s, down 11.8 GB/s
        \\copy_f32 PASS (checks=4, values=1024, max_abs=0.00000000)
        \\PASS 21 CUDA kernels
    ;
    var res = GpuResult{ .requested_gpu = "T4" };
    parseCudaTestOutput(a, sample, &res);
    try t.expectEqualStrings("Tesla T4", res.gpu_name);
    try t.expectEqualStrings("sm_75", res.arch);
    try t.expectEqual(@as(u32, 40), res.sm_count);
    try t.expectEqual(@as(u64, 15102), res.vram_mib);
    try t.expectEqualStrings("12.4", res.driver_cuda);
    try t.expect(res.cuda_smoke_ok);
    try t.expect(res.kernel_accuracy_ok);
    try t.expectEqual(@as(u32, 21), res.cuda_kernels_passed);
    try t.expectApproxEqAbs(@as(f64, 12.3), res.upload_gbps, 1e-6);
    try t.expectApproxEqAbs(@as(f64, 11.8), res.download_gbps, 1e-6);
}

test "parseUsageSummary confirms zero burn rate and zero active assignments" {
    const t = std.testing;
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const idle = try parseUsageSummary(a, "Current balance: 1996.88 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n");
    try t.expect(idle.zero_active_confirmed);
    try t.expectEqual(@as(?u32, 0), idle.active_assignments);

    const busy = try parseUsageSummary(a, "Usage rate: 1.96/hr\nActive assignments: 1\n");
    try t.expect(!busy.zero_active_confirmed);
    try t.expectEqual(@as(?u32, 1), busy.active_assignments);
}

test "formatReportJson emits valid structured JSON matrix" {
    const t = std.testing;
    var arena_state: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const results = [_]GpuResult{.{
        .requested_gpu = "T4",
        .session = "spindle-ci-T4-1",
        .status = "pass",
        .gpu_name = "Tesla T4",
        .arch = "sm_75",
        .cuda_smoke_ok = true,
        .kernel_accuracy_ok = true,
        .cuda_kernels_passed = 21,
        .upload_gbps = 12.3,
        .download_gbps = 11.8,
    }};
    const json = try formatReportJson(a, .{
        .timestamp_unix = 1798739000,
        .total_duration_ms = 42000,
        .colab_auth = "adc",
        .colab_host = "chimera",
        .results = &results,
        .cleanup = .{ .zero_active_confirmed = true, .usage_line = "Usage rate: 0.00/hr", .active_assignments = 0 },
    });
    try t.expect(std.mem.indexOf(u8, json, "\"arch\": \"sm_75\"") != null);
    try t.expect(std.mem.indexOf(u8, json, "\"zero_active_confirmed\": true") != null);
}
