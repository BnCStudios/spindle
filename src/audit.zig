//! Host tool behind `zig build audit-map` and `zig build audit-boundaries`.

const std = @import("std");
const spindle = @import("spindle");

const required = [_][]const u8{
    "LICENSE",
    "SECURITY.md",
    ".gitattributes",
    ".githooks/pre-commit",
    ".githooks/pre-push",
};
const forbidden = [_][]const u8{ "docs", ".ouroboros" };

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    var buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writerStreaming(io, &buf);
    const out = &writer.interface;

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) return error.InvalidArguments;
    if (std.mem.eql(u8, args[1], "map")) {
        try printMap(out, args[2..]);
        try out.flush();
    } else if (std.mem.eql(u8, args[1], "boundaries")) {
        const violations = try checkBoundaries(io, out);
        try out.flush();
        if (violations != 0) std.process.exit(1);
    } else return error.InvalidArguments;
}

/// `steps` holds alternating step names and descriptions from `build.zig`.
fn printMap(out: *std.Io.Writer, steps: []const [:0]const u8) !void {
    try out.writeAll("Public modules\n  spindle (src/root.zig)\n");
    inline for (comptime std.meta.declarations(spindle)) |name| {
        const decl = @field(spindle, name);
        if (@TypeOf(decl) != type) {
            try out.print("    {s}()\n", .{name});
        } else if (comptime isNamespace(decl)) {
            try out.print("    {s}\n", .{name});
            inline for (comptime std.meta.declarations(decl)) |child| {
                try out.print("      {s}\n", .{child});
            }
        } else {
            try out.print("    {s}\n", .{name});
        }
    }

    try out.writeAll("\nBuild steps\n");
    var i: usize = 0;
    while (i + 1 < steps.len) : (i += 2) {
        try out.print("  {s: <17} {s}\n", .{ steps[i], steps[i + 1] });
    }

    try out.writeAll(
        \\
        \\Entrypoints
        \\  library  src/root.zig
        \\  cli      src/main.zig
        \\  tests    src/root.zig
        \\  audit    src/audit.zig
        \\
    );
}

/// Inline namespaces in `root.zig` are named under the root type. Imported files are not.
fn isNamespace(comptime T: type) bool {
    return std.mem.startsWith(u8, @typeName(T), @typeName(spindle) ++ ".");
}

fn checkBoundaries(io: std.Io, out: *std.Io.Writer) !usize {
    var violations: usize = 0;
    for (required) |path| {
        if (!try exists(io, path)) {
            try out.print("audit-boundaries: missing required path: {s}\n", .{path});
            violations += 1;
        }
    }
    for (forbidden) |path| {
        if (try exists(io, path)) {
            try out.print("audit-boundaries: forbidden path exists: {s}\n", .{path});
            violations += 1;
        }
    }
    if (violations == 0) try out.writeAll("audit-boundaries: ok\n");
    return violations;
}

fn exists(io: std.Io, path: []const u8) !bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    return true;
}
