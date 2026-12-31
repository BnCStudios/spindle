# AGENTS.md

Pointers for coding agents. The linked files are the source of truth.

## Commands

Requires the Zig version set in [build.zig.zon](build.zig.zon). Steps are defined in [build.zig](build.zig).

- `zig fmt --check .` - check formatting
- `zig build test` - run unit tests
- `zig build audit` - run the format check, boundary checks, tests and compile check
- `zig build audit-map` - print public modules, build steps and entrypoints
- `zig build audit-boundaries` - check required and forbidden repository paths

## Code

- [src/root.zig](src/root.zig) - public library modules and test root
- [src/vk/](src/vk/) - Vulkan loader, compute runtime and SPIR-V emitter
- [src/cuda/](src/cuda/) - CUDA driver loader, runtime and PTX emitter
- [src/kernels/](src/kernels/) - compute shaders grouped by operation
- [src/models/](src/models/) - model metadata, speech recognition and text generation

## More

- [README.md](README.md) - overview, Quick Start and GPU verification
- [SECURITY.md](SECURITY.md) - vulnerability reporting and scope
- [src/audit.zig](src/audit.zig) - repository path rules
- [.github/workflows/ci.yml](.github/workflows/ci.yml) - CI checks
- [.githooks/](.githooks/) - commit and push checks
