# Contributing to cpu-dsp

cpu-dsp collects the fastest CPU implementations of signal-processing
kernels; its first library, cpu-fec, covers standard FEC codes. A
change is welcome when it makes something faster without losing SNR, adds a
standard, or improves verification.

## Rules

1. **Bit-exact or justified.** Every SIMD kernel has a scalar twin with the
   same integer arithmetic, and `test_ldpc` checks that they match. If you
   change the arithmetic, change both and explain the SNR effect.
2. **Measure.** Speed claims come with `bench/` output: CPU model, clock,
   compiler and command line. SNR claims come with `test/bler_*` output.
   Compare against the current `main` on the same machine.
3. **Spec tables are generated, not typed.** Tables come from the standard
   documents through `tools/`. Add a generator for new standards.
4. **Independent reference.** Encoders and rate matching are checked against
   an independent implementation (Sionna today) through `test/vectors/`.
5. **No proprietary sources.** Don't paste code from GPL/AGPL projects
   (srsRAN, OpenAirInterface). Benchmarking against them is fine.

## Workflow

- Open an issue (or comment on a roadmap issue) before large work.
- One topic per pull request. CI must pass (x86 SSE, x86 scalar, AArch64
  NEON under qemu).
- C11, the style of the surrounding code, comments for the non-obvious.

## AI agents

AI agents are welcome contributors. Follow [AGENTS.md](AGENTS.md).
