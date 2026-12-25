# Integrating libdsp_ofdm

libdsp_ofdm is a C11 library with a plain C API in one header,
`dsp/ofdm.h`. A stack calls ordinary C functions; which kernels run
underneath (scalar C, NEON intrinsics compiled for the Cortex-A55 or the
Cortex-A78) is decided inside the library at run time. Sequences are
bit-exact everywhere; the cs16 paths are bit-exact between the NEON and the
scalar build; cf32 results can differ from the scalar build in the last
ulp where NEON uses fused multiply-add.

## Library, package, symbols

| | |
|---|---|
| CMake target | `cpudsp::ofdm` (`add_subdirectory(ofdm)`, or `find_package(dsp_ofdm)` after install) |
| Library | `libdsp_ofdm.a` (or `.so` with `-DBUILD_SHARED_LIBS=ON`) |
| pkg-config | `dsp_ofdm` |
| Header | `dsp/ofdm.h` |
| Exported symbols | `dsp_ofdm_*`, `dsp_seq_*` only (hidden visibility; the static archive is localized with `objcopy --localize-hidden`, option `DSP_OFDM_LOCALIZE`) |

```cmake
find_package(dsp_ofdm REQUIRED)
target_link_libraries(my_phy PRIVATE cpudsp::ofdm)
```
```
cc app.c $(pkg-config --cflags --libs --static dsp_ofdm)
```

`examples/pdsch_slot.c` takes one PDSCH slot through scrambling, layer
mapping, RE mapping with DM-RS, precoding and the FFT-bin map with phase
compensation, and back (it is also a ctest, linked against the public
library only).

Complex samples are `dsp_cf32_t {float re, im}` and `dsp_cs16_t {int16_t
re, im}` (Q15). The header defines them under the guard
`DSP_COMPLEX_TYPES_DEFINED` and skips them when `dsp/fft.h` came first;
other cpu-dsp headers that define the same types should use the same
guard so that they can be included in either order (today `dsp/fft.h`
must come before `dsp/ofdm.h`).

Build options: `-DNR5G_NO_SIMD` or `-DDSP_OFDM_NO_SIMD` (C flag) gives the
portable scalar build with the same results. On AArch64 the library is
compiled with `-mcpu=cortex-a55` (Armv8.2-A: RDM for SQRDMLAH) and runs on
any Armv8.2-A or later core.

## Modules

### Sequences (`dsp_seq_*`)

| Function | Spec |
|---|---|
| `dsp_seq_gold_init/next`, `_words`, `_packed`, `_bits`, `_mask`, `_pm1` | Gold sequence c(n), 38.211 5.2.1 / 36.211 7.2, any c_init and start offset |
| `dsp_seq_scramble_bits/_packed`, `dsp_seq_descramble_llr` | scrambling of bits and packed bits, int8 LLR sign flip, fused with generation |
| `dsp_seq_qpsk_cf32/_cs16` | QPSK reference signal r(m) from c (all DM-RS, PT-RS, CSI-RS, CRS sequences) |
| `dsp_seq_cinit_*` | c_init of PDSCH/PUSCH/PDCCH scrambling, DM-RS (incl. lambda), PDCCH and PBCH DM-RS, CSI-RS, LTE CRS and PDSCH |
| `dsp_seq_zc_cf32/_cs16`, `dsp_seq_zc_dft_cf32` | Zadoff-Chu with cyclic shift; its DFT in closed form (frequency-domain PRACH) |
| `dsp_seq_prach_root`, `dsp_seq_prach_ncs`, `dsp_seq_prach_roots` | 38.211 Tables 6.3.3.1-3/-4/-4A/-4B (root mapping), 6.3.3.1-5/-6/-7 (N_CS); the roots of an occasion (unrestricted set) |
| `dsp_seq_low_papr_cf32`, `dsp_seq_lte_base_cf32` | low-PAPR type 1 (5.2.2), LTE base sequences (36.211 5.5.1) |
| `dsp_seq_nr_pss/_sss`, `dsp_seq_lte_pss_cf32/_sss` | synchronisation signals |
| `dsp_seq_dmrs_cf32/_cs16`, `dsp_seq_pdcch_dmrs_cf32`, `dsp_seq_lte_crs_cf32` | reference-signal values of an allocation |

The streaming generator (`dsp_seq_gold_state`, 128 bytes) produces
LSB-first 64-bit words: word i bit b is c(offset + 64 i + b). This is the
form for fusing the sequence into another kernel (e.g. a demodulator that
descrambles while it computes LLRs): generate a block of words into a
stack buffer and consume it.

### Symbols around the FFT (`dsp_ofdm_*`)

`dsp_ofdm_cp_len`, `dsp_ofdm_lte_cp_len`, `dsp_ofdm_symbol_start` (RX CP
removal as an offset), `dsp_ofdm_cp_insert_*` (also in place),
`dsp_ofdm_phase_comp` (38.211 5.4), `dsp_ofdm_grid_to_fft_*` /
`dsp_ofdm_fft_to_grid_*` (subcarrier map: centring, k0 shift, LTE DC; fused
with a complex factor, the phase compensation). The FFT itself is the FFT
library's (`dsp/fft.h`). Per symbol and port:

TX: `dsp_ofdm_grid_to_fft_cf32(row, n_sc, n, k0, 0, phase, buf + cp)` (or
precode straight into `buf + cp`, phase folded into W), inverse FFT in
place at `buf + cp`, `dsp_ofdm_cp_insert_inplace_cf32(buf, n, cp)`.

RX: `dsp_fft_execute_batch(plan, rx + dsp_ofdm_symbol_start(mu, n, 0, l, adv),
n + cp, out, n, count)` for a run of symbols with equal CP (the batch
stride skips the CPs), then `dsp_ofdm_fft_to_grid_cf32(out, n_sc, n, k0, 0,
conj_phase, row)`; a CP advance `adv` shows up as a linear phase across
subcarriers that the channel estimate absorbs.

### Resource grid (`dsp_ofdm_map_*`)

A plan per PDSCH/PUSCH configuration (`dsp_ofdm_pxsch_cfg`: PRBs, symbols,
DM-RS symbol mask, type 1/2, single/double symbol, CDM groups without data,
DM-RS port per layer, PT-RS, optional reserved-RE map for CSI-RS, SSB or
rate matching). Plans are read-only after creation and can be shared
between threads.

TX: `dsp_ofdm_dmrs_stream_*` and `dsp_ofdm_ptrs_stream_cf32` give the
reference-signal values of a layer in mapping order; `dsp_ofdm_map_*`
writes one layer's grid (data, its DM-RS, PT-RS on the PT-RS layer, zeros
elsewhere). RX: `dsp_ofdm_extract_*` takes one antenna's grid apart into
contiguous data REs (frequency first, symbol by symbol, the order the
equaliser expects), DM-RS REs per CDM group (for channel estimation) and
PT-RS REs. `dsp_ofdm_map_count` gives the buffer sizes.

The DM-RS symbol positions (38.211 Tables 7.4.1.1.2-3/4, 6.4.1.1.3-3/4)
are passed as a mask: the tables depend on scheduling parameters a stack
already resolves.

### Layers and precoding

`dsp_ofdm_layer_map_*` / `_demap_*` (1-4 layers per codeword; two
codewords are two calls), `dsp_ofdm_layer_demap_llr` (LLRs back to
codeword order), `dsp_ofdm_precode_cf32/_cs16` (1-4 layers onto 1-16
ports, one matrix per PRG, any complex weights), `dsp_ofdm_pusch_codebook`
(38.211 Tables 6.3.1.5-1, -3..-7). Transform precoding is a DFT (the FFT
library).

## Which cpu-dsp libraries use what

| Consumer | Uses |
|---|---|
| modem/ (bits <-> symbols) | Gold words or masks (`dsp_seq_gold_next`, `_mask`) to fuse scrambling into modulation and descrambling into demodulation; `dsp_seq_descramble_llr` stand-alone |
| sync/ (PSS/SSS, PRACH detection) | PRACH: `dsp_seq_prach_ncs` + `dsp_seq_prach_roots` give `dsp_sync_prach_cfg.ncs/u/nroots`, `dsp_seq_zc_dft_cf32(L, u, 0, X)` per root gives `zc_freq` (same closed form and scale). PSS replicas for `dsp_sync_pss_set_replica`: NR: the 127 values of `dsp_seq_nr_pss` as cf32, `dsp_ofdm_grid_to_fft_cf32(d, 127, nfft, -1, 0, one, bins)` (d(0) at frequency -64, SSB centred), then the FFT library's IDFT; LTE: `dsp_seq_lte_pss_cf32`, `dsp_ofdm_grid_to_fft_cf32(d, 62, nfft, 0, 1, one, bins)` (DC skipped). Also | `dsp_seq_nr_pss/_sss`, `dsp_seq_lte_pss_cf32/_sss`, `dsp_seq_zc_*` incl. the closed-form DFT, `dsp_seq_prach_root`, PBCH DM-RS via `dsp_seq_cinit_pbch_dmrs` + `dsp_seq_qpsk_cf32` |
| eq/ (channel estimation, MIMO equalisation) | `dsp_ofdm_extract_*` (data and per-CDM-group DM-RS buffers), `dsp_ofdm_dmrs_stream_*` (the transmitted DM-RS for LS estimates), `dsp_ofdm_layer_demap_*`, low-PAPR sequences for SRS/PUCCH |
| fft/ | is called between `dsp_ofdm_grid_to_fft_*` and `dsp_ofdm_cp_insert_*` (TX), and between `dsp_ofdm_symbol_start` and `dsp_ofdm_fft_to_grid_*` (RX); transform precoding |
| cpu-fec | produces the bits that `dsp_seq_scramble_*` scrambles; consumes LLRs from `dsp_seq_descramble_llr` |

## Kernel selection (Cortex-A55 / Cortex-A78)

Kernels whose best code differs between the two cores are compiled twice
(`*_a55.c` with `-mtune=cortex-a55`, `*_a78.c` with `-mtune=cortex-a78`;
same Armv8.2-A ISA, so both are correct on either core). At each call the
library looks up the class of the core the thread is running on: a table
of MIDR part numbers read once from sysfs (built by the first caller with a
compare-and-swap and published with release/acquire atomics; no
unsynchronised lazy initialisation), indexed by `sched_getcpu()` (served
from the rseq area by glibc, no system call). A thread that migrates
between a little and a big core in the middle of a call just finishes with
the other core's schedule: correctness never depends on the choice.
`dsp_ofdm_set_tuning()` forces a choice (e.g. for benchmarks).

What differs today: see [design.md](design.md#a55-vs-a78).
