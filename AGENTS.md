# Notes for AI agents

You are contributing to a performance library. Read CONTRIBUTING.md first.

- Build and test on x86: `cmake -B build && cmake --build build && ctest --test-dir build` (portable; add `-DCPUFEC_NATIVE=ON` for benchmarks).
- Arm: `cmake -B build-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake`;
  tests run under qemu-aarch64 (correctness only, never timing).
- The decoder kernel is written once against `src/vec16.h`; add an ISA by
  mapping those ops. Keep NEON semantics (saturation, |-128| = 127).
- Never edit `src/tables.c` or `include/nr5g/tables.h` by hand; regenerate
  them with `tools/gen_tables.py` from the 3GPP .docx.
- Don't report performance from qemu or from a loaded machine. Pin to one
  core (`taskset -c N`) and state CPU, clock, compiler.
- Report test failures as they are; don't weaken a test to make it pass.
- Keep PRs small and say what you measured. Mention that the change was
  AI-generated in the PR description.
