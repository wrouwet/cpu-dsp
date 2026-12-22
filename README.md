# nr-ldpc-neon

A 5G NR (3GPP TS 38.212) LDPC decoder for Arm Cortex-A55, written for
Advanced SIMD (NEON). Goal: the highest decoded-information throughput per
A55 core while staying within ~0.3 dB of a floating-point layered
belief-propagation reference.

Status: **design / scaffolding** — no decoder code yet.

## Design in one paragraph

Layered offset-min-sum on int8 LLRs, 16 lanes per 128-bit register,
vectorised *along the lifting size Z* (intra-frame) with a duplicated 2Z
column buffer so every circulant shift is one unaligned load. Degree-1
extension parity columns stay read-only channel LLRs, only the base-graph
rows reachable at the current code rate are processed, check-to-variable
messages are stored compressed (min1/min2/index/signs), orthogonal rows are
merged into wider layers, and early termination is folded into the layer
sweep. Inter-frame packing is used only for Z < 16. See
[docs/design.md](docs/design.md).

## Throughput targets (per A55 core, 1.8 GHz, information bits)

| Case | Expected |
|---|---|
| BG1, Z=384, R≈1/3, ~5 iterations | ~20 Mbps |
| BG1, Z=384, R≈0.9, ~3–5 iterations | ~80–130 Mbps |

These are first-principles estimates, to be replaced by measurements.

## Layout

```
include/   public API
src/       decoder (portable C reference + NEON kernels)
test/      AWGN/BLER harness, float BP reference, bit-exactness tests
bench/     throughput benchmark
docs/      design notes
cmake/     toolchain files
```

## Building

```
cmake -B build && cmake --build build                      # host
cmake -B build-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake
cmake --build build-a64                                    # cross, run on target or qemu-aarch64
```

## License

Apache-2.0
