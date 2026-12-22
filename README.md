# turbo-nr5g-neon

Turbo-fast 3GPP TS 38.212 channel coding for Arm Cortex-A55 with NEON:
LDPC and polar, encoder and decoder, for both UE and gNB. The aim is the
highest throughput per A55 core while staying within ~0.3 dB of
floating-point belief propagation.

("Turbo" refers to speed. 5G NR uses LDPC and polar codes; there are no LTE
turbo codes in this library.)

Contributions are welcome. Open an issue or a discussion before starting
something large.

## Status

| Block | Encode | Decode | Verified |
|---|---|---|---|
| CRC 24A/24B/24C/16/11/6 | done | done | self-check |
| LDPC segmentation, BG selection | done | n/a | Sionna |
| LDPC encoder (BG1/BG2, all 51 Z) | done | n/a | H·c = 0 for all (BG, Z); Sionna bit-exact |
| LDPC rate matching (rv0-3, Qm 1-8, LBRM, filler) | done | done (HARQ combining) | Sionna (rv0), round-trip |
| LDPC decoder: layered offset min-sum, int8, NEON | n/a | done, tuning | NEON == scalar bit-exact; BLER vs float BP |
| Polar (PBCH, PDCCH, UCI) | planned | planned (CA-SCL) | |
| Small block codes (UCI 1-11 bits) | planned | planned | |

Throughput numbers come once the code runs on real A55 hardware (i.MX 95
class). qemu only checks correctness.

## Design

The LDPC decoder is vectorised along the lifting size Z: 16 checks per NEON
vector. The kernel is specialised per row degree, so a row's messages stay
in registers. Each edge reaches the end of its column in at most one chunk
per layer, and that chunk is handled on a cold path. Degree-1 parity columns
stay as read-only channel LLRs. Rows beyond the received part of the
circular buffer are skipped. Early termination uses a per-row check
confirmed by a full syndrome pass. See [docs/design.md](docs/design.md).

## Layout

```
include/nr5g/   public API (nr5g.h) and generated 3GPP tables
src/            library
test/           unit tests, reference vectors (Sionna), BLER harness
tools/          table generator (from the 3GPP .docx), vector generators
docs/           design notes
cmake/          toolchain files
```

## Build and test

```
cmake -B build && cmake --build build && ctest --test-dir build       # host, scalar path
cmake -B build-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake
cmake --build build-a64 && ctest --test-dir build-a64                 # NEON, under qemu-aarch64
./build/bler_ldpc 1 8448 25344 -1.5 0 0.25 1000                       # BLER vs float BP
```

Tables in `src/tables.c` are generated from the TS 38.212 .docx with
`tools/gen_tables.py`. Don't edit them by hand.

## License

Apache-2.0
