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
        .paths = &.{ b.path("build.zig"), b.path("build.zig.zon"), b.path("src"), b.path("tools") },
        .check = true,
    }).step);

    // Pure-Zig Colab GPU test matrix runner (always targets the host).
    const colab_exe = b.addExecutable(.{
        .name = "colab-gpu-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/colab_gpu_test.zig"),
            .link_libc = true,
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    b.installArtifact(colab_exe);

    const run_colab = b.addRunArtifact(colab_exe);
    if (b.option([]const u8, "colab-host", "SSH host running the colab CLI")) |v| {
        run_colab.addArgs(&.{ "--colab-host", v });
    }
    if (b.option([]const u8, "colab-gpus", "Comma-separated Colab GPU types (default: T4,L4,G4,A100,H100)")) |v| {
        run_colab.addArgs(&.{ "--gpu-list", v });
    }
    if (b.option([]const u8, "colab-out", "Output JSON matrix report path")) |v| {
        run_colab.addArgs(&.{ "--out", v });
    }
    if (b.option([]const u8, "colab-auth", "Colab auth strategy (adc or oauth2)")) |v| {
        run_colab.addArgs(&.{ "--auth", v });
    }
    if (b.option([]const u8, "colab-binary", "Path to prebuilt x86_64-linux-gnu spindle binary")) |v| {
        run_colab.addArgs(&.{ "--binary", v });
    } else {
        const linux_target = b.resolveTargetQuery(.{
            .cpu_arch = .x86_64,
            .os_tag = .linux,
            .abi = .gnu,
        });
        const linux_mod = b.addModule("spindle-colab-linux", .{
            .root_source_file = b.path("src/root.zig"),
            .target = linux_target,
            .optimize = .ReleaseFast,
        });
        const linux_exe = b.addExecutable(.{
            .name = "spindle",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/main.zig"),
                .link_libc = true,
                .target = linux_target,
                .optimize = .ReleaseFast,
                .imports = &.{.{ .name = "spindle", .module = linux_mod }},
            }),
        });
        run_colab.addArg("--binary");
        run_colab.addFileArg(linux_exe.getEmittedBin());
    }
    if (b.option(bool, "colab-vulkan", "Also probe Vulkan device availability on the Colab VM") orelse false) {
        run_colab.addArg("--vulkan");
    }
    if (b.option(bool, "colab-dry-run", "Validate flags and write a planned JSON matrix without creating VMs") orelse false) {
        run_colab.addArg("--dry-run");
    }
    run_colab.has_side_effects = true;
    const colab_step = b.step("colab-gpu-test", "Run pure-Zig CUDA/GPU test matrix on ephemeral Colab VMs");
    colab_step.dependOn(&run_colab.step);

    const colab_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/colab_gpu_test.zig"),
            .link_libc = true,
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    test_step.dependOn(&b.addRunArtifact(colab_tests).step);
    check_step.dependOn(&colab_tests.step);
    check_step.dependOn(&colab_exe.step);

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
