# CLAUDE.md

## Always read the source first

Before you build, install or run third-party code, read its source. A README, docs or license is not enough.

- **Building and installing count as running.** They execute build scripts, macros and install hooks, including those of dependencies. Read these first.
- **Then read** the entry point, the code paths you will use, and everything that touches the network, starts programs, reads or writes files, or loads bundled binary data.
- **Check the dependencies:** where they come from, and whether their versions are pinned.
- **If it is too large to read in full,** say before you build or run it what you read, what you only searched, and what you skipped.
- **If you find something you cannot explain,** stop and ask.
- **Exception: the clean-room policy in [CONTRIBUTING.md](CONTRIBUTING.md) comes first.** Do not read, decompile or derive code from proprietary NVIDIA CUDA, cuBLAS, cuBLASLt, NVML or other closed-source vendor headers, binaries or internal docs. If something you want to run is closed source, say so and ask instead of inspecting it.
