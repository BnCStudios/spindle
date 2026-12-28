const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("spindle", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const exe = b.addExecutable(.{
        .name = "spindle",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .link_libc = target.result.os.tag == .linux,
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "spindle", .module = mod },
            },
        }),
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    const run_step = b.step("run", "Run spindle CLI");
    run_step.dependOn(&run_cmd.step);

    const tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run all unit tests");
    test_step.dependOn(&run_tests.step);

    const check_step = b.step("check", "Compile-check without installing binaries");
    check_step.dependOn(&tests.step);
    check_step.dependOn(&exe.step);

    const fmt_step = b.step("fmt", "Check source formatting");
    fmt_step.dependOn(&b.addFmt(.{
        .paths = &.{ b.path("build.zig"), b.path("build.zig.zon"), b.path("src") },
        .check = true,
    }).step);

    // The audit tool runs during the build, so it always targets the host.
    const audit_exe = b.addExecutable(.{
        .name = "spindle-audit",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/audit.zig"),
            .target = b.graph.host,
            .imports = &.{
                .{ .name = "spindle", .module = b.createModule(.{
                    .root_source_file = b.path("src/root.zig"),
                    .target = b.graph.host,
                }) },
            },
        }),
    });

    const map_step = b.step("audit-map", "Print public modules, build steps and entrypoints");
    const boundaries_step = b.step("audit-boundaries", "Check required and forbidden repository paths");
    const audit_step = b.step("audit", "Run fmt, audit-boundaries, test and check");

    const run_boundaries = b.addRunArtifact(audit_exe);
    run_boundaries.addArg("boundaries");
    run_boundaries.setCwd(b.path("."));
    run_boundaries.has_side_effects = true;
    boundaries_step.dependOn(&run_boundaries.step);

    audit_step.dependOn(fmt_step);
    audit_step.dependOn(boundaries_step);
    audit_step.dependOn(test_step);
    audit_step.dependOn(check_step);

    // Every top-level step must be declared above this point to appear in the map.
    const run_map = b.addRunArtifact(audit_exe);
    run_map.addArg("map");
    for (b.top_level_steps.values()) |top_level| {
        run_map.addArgs(&.{ top_level.step.name, top_level.description });
    }
    run_map.has_side_effects = true;
    map_step.dependOn(&run_map.step);
}
