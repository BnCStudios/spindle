//! Choice of compute backend on the command line.
const std = @import("std");

pub const Backend = enum {
    auto,
    vulkan,
    cuda,
    hip,

    pub fn parse(name: []const u8) error{InvalidBackend}!Backend {
        return std.meta.stringToEnum(Backend, name) orelse error.InvalidBackend;
    }

    /// The backend that runs models. Only Vulkan has the engines, so it is also what `auto` means.
    pub fn forInference(self: Backend) error{UnsupportedBackend}!Backend {
        return switch (self) {
            .auto, .vulkan => .vulkan,
            .cuda, .hip => error.UnsupportedBackend,
        };
    }
};

/// Finds `--backend NAME` in `args` and moves the other arguments into `rest`, which must be as long as `args`.
pub fn extract(args: []const [:0]const u8, rest: [][:0]const u8) error{ InvalidArguments, InvalidBackend }!struct { Backend, []const [:0]const u8 } {
    var backend: ?Backend = null;
    var n: usize = 0;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--backend")) {
            i += 1;
            if (i == args.len or backend != null) return error.InvalidArguments;
            backend = try Backend.parse(args[i]);
        } else {
            rest[n] = args[i];
            n += 1;
        }
    }
    return .{ backend orelse .auto, rest[0..n] };
}

test "backend names, and Vulkan for inference by default" {
    const t = std.testing;
    try t.expectEqual(Backend.cuda, try Backend.parse("cuda"));
    try t.expectEqual(Backend.hip, try Backend.parse("hip"));
    try t.expectError(error.InvalidBackend, Backend.parse("CUDA"));
    try t.expectEqual(Backend.vulkan, try Backend.forInference(.auto));
    try t.expectEqual(Backend.vulkan, try Backend.forInference(.vulkan));
    try t.expectError(error.UnsupportedBackend, Backend.forInference(.cuda));
    try t.expectError(error.UnsupportedBackend, Backend.forInference(.hip));
}

test "extract removes the option and keeps the order of the others" {
    const t = std.testing;
    var rest: [5][:0]const u8 = undefined;
    const backend, const args = try extract(&.{ "run", "--backend", "vulkan", "m.gguf", "-n" }, &rest);
    try t.expectEqual(Backend.vulkan, backend);
    try t.expectEqual(3, args.len);
    try t.expectEqualStrings("m.gguf", args[1]);
    try t.expectEqual(Backend.auto, (try extract(&.{"run"}, &rest))[0]);
    try t.expectError(error.InvalidArguments, extract(&.{ "run", "--backend" }, &rest));
    try t.expectError(error.InvalidArguments, extract(&.{ "--backend", "cuda", "--backend", "cuda" }, &rest));
    try t.expectError(error.InvalidBackend, extract(&.{ "--backend", "metal" }, &rest));
}
