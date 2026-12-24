# Integrating cpu-fec

cpu-fec is a C11 library with a plain C API. A 5G (or LTE, or DVB-S2)
stack calls ordinary C functions; which kernels run underneath (scalar C,
SSE4.1, AVX2, AVX-512BW, NEON, the generated Cortex-A55 assembly, SVE) is
decided inside the library at run time and is invisible to the caller. All
implementations produce bit-identical results, so a stack can be developed
and tested on x86 and deployed on Arm without behavioral differences.

## Headers and library

| Header | Contents |
|---|---|
| `nr5g/nr5g.h` | 5G NR (TS 38.212): CRC, bit packing, LDPC (segmentation, encoder, rate matching, decoder), polar (DCI, PBCH, UCI), small-block UCI codes |
| `lte/lte.h` | LTE (TS 36.212): turbo segmentation, encoder, rate matching, max-log-MAP decoder |
| `dvb/dvb.h` | DVB-S2/S2X (EN 302 307-1/-2): BCH, LDPC encoder and decoder, bit interleaver, VL-SNR |
| `nr5g/tables.h`, `lte/tables.h`, `dvb/tables.h` | the standard's tables, for callers that need them (not required for normal use) |

Everything else under `src/` is internal. Exported symbols are limited to
the `nr5g_`, `lte_` and `dvb_` prefixes declared in these headers.

The library is `libnr5g.a`, or `libnr5g.so` with `-DBUILD_SHARED_LIBS=ON`.
In the static archive the internal symbols are made local after the build
(`CPUFEC_LOCALIZE`, needs `objcopy`), and the shared library is built
with hidden visibility, so a stack cannot link against internals by
accident and the library's private names cannot clash with the stack's.

Installed (`cmake --install build --prefix <dir>`), it provides a CMake
package and a pkg-config file:

```cmake
find_package(cpufec REQUIRED)
target_link_libraries(my_phy PRIVATE cpufec::nr5g)
```

```
cc app.c $(pkg-config --cflags --libs --static cpufec)
```

As a subproject, `add_subdirectory(cpu-fec)` and link `cpufec::nr5g`.
`examples/nr_chains.c` is a complete PDSCH/PUSCH LDPC chain with HARQ
retransmissions and a DCI round trip against the installed library
(`examples/CMakeLists.txt`). C++ callers can include the headers directly
(they carry `extern "C"`).

## Build options and target CPUs

| Option | Default | Effect |
|---|---|---|
| `CPUFEC_NATIVE` | OFF | x86: OFF builds a portable library (SSE4.2 baseline; the AVX2 and AVX-512 kernels are still selected at run time). ON compiles everything with `-march=native`, for benchmarks on the build host only: the binary may not run on other CPUs. |
| `BUILD_SHARED_LIBS` | OFF | ON builds `libnr5g.so` (hidden visibility, versioned SONAME). |
| `CPUFEC_LOCALIZE` | ON | static library: make internal symbols local. |
| `CPUFEC_SVE` | ON | AArch64: add the 256-bit and 512-bit SVE LDPC kernels (used only when the CPU reports that vector length). |
| `CPUFEC_ARM_CPU` | cortex-a55 | AArch64: `-mcpu` for the C code. The assembly kernels for both core types are always built. Compiling the C code with `cortex-a78` changes the A78 model cycles by less than 1%, so the default serves both. |
| `-DNR5G_NO_SIMD` (C flag) | off | portable scalar build, same results; for unusual targets and for reference testing. |

On AArch64 the library is compiled with `-mcpu=cortex-a55` (Armv8.2-A;
`-DCPUFEC_ARM_CPU=...` changes it). It runs on any Armv8.2-A or later core
(Cortex-A55/A76/A78/X1, Neoverse N1/N2/V1/V2, Apple M-series under Linux).
Armv8.0 cores (Cortex-A53/A72) need a different `-mcpu`.

Run-time selection:

| CPU | LDPC decoder | Turbo decoder |
|---|---|---|
| x86 with AVX-512BW | 64 lanes (Z >= 64), else AVX2 / SSE4.1 | AVX2 |
| x86 with AVX2 | 32 lanes (Z >= 32), else SSE4.1 | AVX2 |
| x86 SSE4.1 | 16 lanes | SSE4.1 |
| AArch64, SVE vector length 512 / 256 bit | SVE 64 / 32 lanes | NEON assembly |
| AArch64 in-order core (Cortex-A53/A55/A510/A520) | NEON with Cortex-A55 assembly row kernels | NEON assembly |
| AArch64 out-of-order core (Cortex-A7x/X, Neoverse, others) | NEON with Cortex-A78 assembly row kernels | NEON assembly |

### Big.LITTLE: in-order and out-of-order kernels

Where the best code differs between core types (today: the 16-lane LDPC
row kernels), the library carries both variants and chooses **per call**
from the core the calling thread is running on:

- At first use it reads every CPU's `MIDR_EL1` from
  `/sys/devices/system/cpu/cpuN/regs/identification/midr_el1` (once per
  process). If all CPUs are of one kind the choice is a constant: about 20
  instructions per decode.
- On a big.LITTLE system each decode calls `sched_getcpu()` (glibc 2.35 or
  later reads it from the thread's rseq area, no system call) and looks
  the CPU up: about 50 instructions, 30-90 cycles in the llvm-mca models,
  against tens of thousands of cycles per code block.
- Without sysfs (some containers) the library reads `MIDR_EL1` of the
  current CPU once (the kernel emulates the instruction) and treats the
  system as homogeneous.
- A thread that knows where it runs can fix the choice:
  `nr5g_set_core(NR5G_CORE_BIG)` (or `NR5G_CORE_LITTLE`, back to
  `NR5G_CORE_AUTO`) applies to the calling thread's subsequent nr5g_,
  lte_ and dvb_ calls and skips the lookup.

The scheduler may move a thread to the other cluster right after the
check; that call then runs the other variant on the wrong core, more
slowly but with **identical results**: both variants are bit-exact to the
scalar model. Nothing needs to be re-initialised when a thread migrates,
and contexts can be shared across core types.

Lifting sizes Z < 16 use a dedicated small-Z SIMD path. Elsewhere: the
LDPC encoders use generated A55 assembly for Z > 64 on AArch64; CRCs use
carry-less multiply when the CPU has it (PMULL, probed with
`getauxval(AT_HWCAP)`; PCLMULQDQ on x86) and tables otherwise; the
DVB-S2 BCH encoder folds with PMULL when present. None of this changes
results.

## Conventions

- **Hard bits** are one bit per byte unless a function says *packed*,
  and each byte must be exactly 0 or 1: the SIMD paths use the whole byte,
  so other values give undefined (and target-dependent) results. Packed means 8 bits per byte, MSB first (`nr5g_pack` /
  `nr5g_unpack` convert).
- **LLRs** are `int8_t`, positive means bit 0, range -127..127 (-128 is
  not used). The polar decoder takes `int16_t` LLRs after
  `nr5g_polar_rate_recover`.
- **LLR scale.** The decoders are tuned for LLRs of about
  4 x (2y / sigma^2) for BPSK/QPSK, i.e. 1 LSB = 0.25 in natural LLR
  units, saturated to +-127. With the LDPC decoder use `offset = 2` and the
  default `c2v_max` (31). A demapper that produces a different scale still
  works, but the error rate is best near this scale.
- **Lengths** are in bits unless stated otherwise; packed buffers are
  rounded up to whole bytes.
- **Return values.** Functions that can fail return a negative value (or
  `NULL` for constructors) on invalid parameters. Decoders return the
  number of iterations used, negated when the code did not converge.

## Threads and memory

- **Decoder contexts** (`nr5g_ldpc_dec`, `nr5g_polar_dec`,
  `lte_turbo_dec`, `dvb_ldpc_dec`) hold scratch memory. Use one context
  per thread; a context can be reused for any code size and never needs to
  be reset between code blocks. Contexts allocate at creation only.
- **Everything else is reentrant**: encoders, rate matching, CRC,
  segmentation take all state through their arguments.
- **One-time tables.** LDPC graphs (per base graph and lifting size) and
  DVB code graphs are built on first use and cached for the life of the
  process. Their construction is thread-safe (atomic publish), so any
  thread may be first. To keep first-use latency off the real-time path,
  decode one dummy block per configuration at start-up.
- **No allocation in the hot path** for LDPC, polar and turbo
  encode/decode, CRC and rate matching (encoder tables, like the graphs,
  are built once per configuration and cached). `dvb_vlsnr_encode` / `dvb_vlsnr_decode` allocate
  temporary frame buffers per call.
- HARQ soft buffers belong to the caller (`w` arrays): the library never
  keeps per-UE or per-process state.

## 5G NR LDPC: shared channel (PDSCH/PUSCH)

Transmit, per transport block:

```c
struct nr5g_ldpc_seg s;
int bg = nr5g_ldpc_select_bg(A, R_x1024);          /* TS 38.212 7.2.2 */
nr5g_crc_attach(NR5G_CRC24A, tb, A);               /* A > 3824; CRC16 otherwise */
nr5g_ldpc_segment(A + 24, bg, &s);
for (int r = 0; r < s.C; r++) {
    uint8_t c[8448], d[68 * 384], e[...];
    nr5g_ldpc_cb_get(&s, tb, r, c);                /* adds CB CRC24B when C > 1 */
    nr5g_ldpc_encode(&s, c, d);                    /* or nr5g_ldpc_encode_packed */
    struct nr5g_ldpc_rm rm;
    nr5g_ldpc_rm_params(&s, rv, E_r, Qm, N_ref, &rm);
    nr5g_ldpc_rate_match(&s, &rm, d, e);
}
```

Receive, per code block, with a caller-owned HARQ buffer `w[r]` of
`s.N` bytes (zero it before the first transmission of the block):

```c
struct nr5g_ldpc_dec *dec = nr5g_ldpc_dec_new();   /* once per thread */
struct nr5g_ldpc_dec_cfg cfg = { .max_iter = 10, .offset = 2 };

nr5g_ldpc_rate_recover(&s, &rm, llr_e, w[r]);      /* deinterleave + soft-combine */
cfg.n_rx = rm.Ncb;                                 /* or E + k0 on a first transmission */
int it = nr5g_ldpc_decode(dec, &s, &cfg, w[r], c);
/* it < 0: no valid codeword within max_iter. Check the CB CRC24B (C > 1)
 * or, for the last block, the TB CRC with nr5g_crc() to accept the block. */
```

`n_rx` lets the decoder skip parity rows that carry no energy yet (high
code rate, first transmission); 0 means "all N". Track it with
`nr5g_ldpc_rx_extent` (below).

## HARQ and soft combining

Both channel decoders combine retransmissions in a soft buffer that the
caller owns, one per code block per HARQ process:

| | 5G NR LDPC | LTE turbo |
|---|---|---|
| Soft buffer | `int8_t w[s.N]` | `int8_t w[3 * (K + 4)]` |
| Combine a transmission | `nr5g_ldpc_rate_recover(&s, &rm, llr, w)` | `lte_turbo_rate_recover(&rm, llr, w)` |
| Redundancy version | `rv` in `nr5g_ldpc_rm_params` | `rv` in `lte_turbo_rm_params` |
| Limited soft buffer | `N_ref = nr5g_ldpc_lbrm_nref(TBS_LBRM, C)` | `Ncb = lte_turbo_ncb(N_soft, K_C, K_MIMO, M, C, Kw)` (downlink) |
| Decoder input | `nr5g_ldpc_decode(dec, &s, &cfg, w, c)` | `lte_turbo_decode(td, K, w, iters, crc, ctx, c)` |

Per transmission:

```c
if (new_data)                                   /* NDI toggled */
    memset(w, 0, s.N), n_rx = 0;
nr5g_ldpc_rm_params(&s, rv, E, Qm, N_ref, &rm);
nr5g_ldpc_rate_recover(&s, &rm, llr, w);        /* adds into w, saturating */
n_rx = nr5g_ldpc_rx_extent(&s, &rm, n_rx);      /* keep per HARQ process */
cfg.n_rx = n_rx;
nr5g_ldpc_decode(dec, &s, &cfg, w, c);
ack = nr5g_crc(s.C > 1 ? NR5G_CRC24B : tb_crc, c, s.K_prime) == 0;
```

- Incremental redundancy (different rv) and chase combining (same rv)
  both work this way; `test/test_harq.c` checks both, including the
  combining gain.
- **LLRs must be on an absolute scale**, proportional to the true LLR (the
  recommended 4 x 2y/sigma^2 with per-RE noise variance), so that adding
  them weights each transmission by its SNR. A demapper that normalises
  LLRs per block or per transmission breaks combining.
- Decide ACK/NACK on the CRC, not on the decoder's return value: the
  return value says whether the decoder's own parity check converged.
- The buffer is int8 and saturates at +-127 (about 32 in natural LLR
  units); combining beyond that adds no information.
- Memory per HARQ process and code block: N bytes (LDPC, up to 25344 for
  BG1 Z=384, or N_ref with limited buffer rate matching) or 3(K+4) bytes
  (turbo).

## 5G NR polar: control channels

```c
struct nr5g_polar_dec *pd = nr5g_polar_dec_new(8); /* list size, once per thread */
nr5g_dci_encode(a, A, rnti, E, f);                 /* PDCCH */
int ok = nr5g_dci_decode(pd, llr, A, rnti, E, a);  /* 0 = CRC passed */
nr5g_pbch_encode(a32, f);  nr5g_pbch_decode(pd, llr, a32);
nr5g_uci_polar_encode(a, A, E_uci, g);  nr5g_uci_polar_decode(pd, llr, A, E_uci, a);
```

For UCI with A <= 11 bits use `nr5g_uci_small_encode` /
`nr5g_uci_small_decode` (repetition, simplex, Reed-Muller; ML decoding).

The lower-level `nr5g_polar_setup` / `nr5g_polar_encode` /
`nr5g_polar_dec_code` / `nr5g_polar_decode` give direct access to the
code construction and the CA-SCL decoder with a caller-supplied CRC check.

## LTE turbo

```c
struct lte_seg s;  lte_turbo_segment(B, &s);
lte_turbo_cb_get(&s, b, r, c);
lte_turbo_encode(K, c, d);
struct lte_rm rm;  lte_turbo_rm_params(K, F, rv, E, Ncb, &rm);
lte_turbo_rate_match(&rm, d, e);

struct lte_turbo_dec *td = lte_turbo_dec_new();    /* once per thread */
lte_turbo_rate_recover(&rm, llr_e, w);             /* w: [3][K+4], caller-owned */
int it = lte_turbo_decode(td, K, w, 6, crc_check, ctx, c);
```

`lte_turbo_dec_set_bits(td, 8)` selects 8-bit metrics: twice the
windows per vector (faster, see README), about 0.15-0.2 dB worse.

## DVB-S2 / S2X

```c
const struct dvb_code *code = dvb_code_find(2, 0, 3, 4);  /* S2X normal 3/4 */
dvb_bch_encode(code, m, bch);  dvb_ldpc_encode(code, bch, cw);
struct dvb_ldpc_dec *dd = dvb_ldpc_dec_new();
int it = dvb_ldpc_decode(dd, code, &cfg, llr, info);
int corrected = dvb_bch_decode(code, info);              /* -1: uncorrectable */
```

## Testing an integration

The library's own tests (`ctest`) check every SIMD path against the scalar
model, and the encoders against reference vectors from Sionna
(`test/vectors`, generated by `tools/gen_*_vectors.py`). A stack can use the scalar build
(`-DNR5G_NO_SIMD`) as a reference for its own tests; outputs are
identical on every target.
