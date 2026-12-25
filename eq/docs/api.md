# dsp_eq API guide

`dsp_eq` is the channel estimation and MIMO equalization library of
cpu-dsp. It has a plain C API (`#include <dsp/eq.h>`), no global state
and no allocation outside `dsp_eq_fi_new`. Kernels are chosen inside the
library (generated Cortex-A55 assembly, C with NEON intrinsics, or
portable scalar C) and do not change the interface.

```cmake
find_package(cpudsp_eq REQUIRED)            # installed package
target_link_libraries(my_phy PRIVATE cpudsp::eq)
# or, inside the cpu-dsp tree / as a subproject: add_subdirectory(eq)
```

```
cc app.c $(pkg-config --cflags --libs --static dsp_eq)
```

`eq/examples/eq_example.c` runs a small receiver chain against the
installed library (`eq/examples/CMakeLists.txt`); `eq/test/chain_eq.c` is
the full slot simulation.

## Data conventions

- **Complex type**: `dsp_cf32_t` (`struct { float re, im; }`, the layout
  of `float _Complex`), defined once for all cpu-dsp headers under
  `DSP_COMPLEX_TYPES_DEFINED`, so `dsp/eq.h`, `dsp/fft.h` and
  `dsp/ofdm.h` can be included together in any order.
- **One pointer per antenna or layer.** Arrays of resource elements (REs)
  are contiguous per receive antenna (`y[r]`), per channel coefficient
  (`h[r * n_layers + l]`) and per layer (`x[l]`, `nvar[l]`). Pointers may
  point anywhere (into one big buffer with any stride between antennas).
- No alignment requirement. Outputs must not overlap inputs.
- REs are processed in the order given; the library does not know about
  subcarrier indices except in the channel estimation helpers.

## MIMO equalization: `dsp_eq_mimo`

```c
struct dsp_eq_cfg cfg = {
    .n_rx = 4, .n_layers = 2, .algo = DSP_EQ_MMSE,
    .sc_per_h = 1,      /* channel matrix per RE */
    .sc_per_rnn = 0,    /* white noise */
};
dsp_eq_mimo(&cfg, n_re, y, h, noise_var, NULL, x, nvar);
```

| field | values |
|---|---|
| `n_rx` | 1, 2, 4, 8 |
| `n_layers` | 1 to 4, at most `n_rx` |
| `algo` | `DSP_EQ_ZF`, `DSP_EQ_MMSE` |
| `sc_per_h` | REs that share one channel matrix: 1 = per RE; any n >= 1 (multiples of 4 use the grouped path: W computed once per group) |
| `sc_per_rnn` | 0 = white noise of variance `noise_var`; > 0 = IRC with one covariance per `sc_per_rnn` REs (multiple of 4 and of `sc_per_h`) |

Inputs: `y[r]` (`n_re` cf32), `h[r*n_layers+l]` (one cf32 per group,
`ceil(n_re / sc_per_h)`), `noise_var` (noise variance per receive
antenna, same units as `|y|^2`), `rnn` (IRC: per covariance group the
full `n_rx x n_rx` Hermitian matrix, row-major cf32; the lower triangle
and the real diagonal are read).

Outputs: `x[l]` (`n_re` cf32) and `nvar[l]` (`n_re` float).

### Interface to the soft demapper

The equalizer delivers, per RE and per layer, an **unbiased** symbol
estimate and the variance of its error:

    x = s + e,   E[x | s] = s,   E|e|^2 = nvar,   SINR = 1 / nvar

for a unit-energy constellation `s` (TS 38.211 5.1 normalization). The
max-log LLR of bit `b` (positive = bit 0, the convention of cpu-fec) is

    LLR(b) = ( min_{s: b=1} |x - s|^2  -  min_{s: b=0} |x - s|^2 ) / nvar

so the demapper needs nothing but `x` and `nvar` (or `1/nvar`, one
reciprocal per RE and layer). For the per-axis Gray demappers of QPSK to
1024QAM this is the usual piecewise-linear LLR in `Re x` and `Im x`
scaled by `1 / nvar`.

- **MMSE** (`W = (H^H H + s2 I)^-1 H^H`, `mu_l = (W H)_ll`):
  `x_l = (W y)_l / mu_l`, `nvar_l = 1/mu_l - 1`. Dividing by `mu`
  removes the MMSE bias, which the LLR formula above requires.
- **ZF**: `x = (H^H H)^-1 H^H y`, `nvar_l = s2 [(H^H H)^-1]_ll`.
- **One layer** (any `n_rx`): both are maximum ratio combining,
  `x = h^H y / |h|^2`, `nvar = s2 / |h|^2`.
- **IRC**: the noise is whitened with `rnn` first (the interference is
  part of `nvar`).
- `nvar` is always finite and positive. Deep fades produce large `nvar`
  (hence LLRs near 0): ZF noise enhancement is capped at 60 dB (pivot
  floor `2^-20` relative to the diagonal), MMSE at `nvar <= 2^20`.

**Absolute scale (HARQ).** `x` and `nvar` are absolute per RE. Nothing is
normalised per call, code block or slot, so the LLRs are true
log-likelihood ratios whose magnitudes are comparable between REs, slots
and retransmissions: cpu-fec's HARQ soft combining (adding the LLRs of
retransmissions) is correct. The condition is that `noise_var` (or
`rnn`) is the estimated absolute noise power in the units of `|y|^2`,
and that `y`, `h` and `noise_var` see the same gains (scale all three if
the front end rescales a slot). `nvar` excludes the channel estimation
error; the chain test measures `E|x-s|^2 / nvar` at about 1.1 to 1.3 with
LS estimates (see the README), which a demapper may correct with a
constant factor if it wants calibrated LLRs.

### Precision

cf32 throughout. Reciprocals use FRECPE plus Newton steps: two for the
LDL^H pivots (full float precision; their error is amplified by the
condition number), one for the final per-layer scaling (relative error
below 1e-5, i.e. an error power 100 dB below the signal). The
implementation error is measured against a double-precision reference
(`eq_test`): see the README for the table. ZF on channels with
`cond(H) > ~300` loses accuracy because `H^H H` squares the condition
number in float; MMSE does not have this problem (its regularization
bounds `cond(H^H H + s2 I)` by the SNR) and is the recommended mode.

A fixed-point (cs16) path was not added: the equalizer is bound by
multiplies, and Q15 arithmetic for a matrix inverse needs block scaling
that costs what the narrower lanes would save; see `eq/docs/design.md`.

## Channel estimation helpers

The ofdm library extracts REs; the helpers take contiguous arrays.

| function | input layout (one receive antenna, one OFDM symbol) |
|---|---|
| `dsp_eq_ls(n, y, ref, scale, out)` | `n` received pilot REs and the `n` reference symbols on them; `out = y conj(ref) scale` |
| `dsp_eq_dmrs_ls(n_pilot, y0, y1, ref0, ref1, scale, wf, wt, cdm, out)` | NR DMRS of one CDM group in ascending subcarrier order: type 1 `k = 4n + 2k' + delta` (6 REs per PRB), type 2 `k = 6n + k' + delta` (4 per PRB); `y1` = second symbol of a double-symbol DMRS or NULL; `ref0`, `ref1` = the reference values of each symbol (r(.) depends on the symbol through c_init); `wf`, `wt` = the port's w_f(1), w_t(1) (+1/-1) |
| `dsp_eq_interp_freq(n_est, est, p0_half, step_half, n_sc, out)` | estimates on subcarriers `p0 + i step` given in **half** subcarriers; output for subcarriers `0..n_sc-1` of the allocation |
| `dsp_eq_fi_new/run/free` | same grid; Wiener weights designed once for a delay spread and SNR |
| `dsp_eq_time_weights` + `dsp_eq_combine` | estimates at the DMRS symbols -> each data symbol (average, or linear inter/extrapolation) |
| `dsp_eq_noise_est(n, ls, &pwr)` | LS estimates on a uniform grid; second-difference noise estimate |
| `dsp_eq_cov(n_rx, n, e, rnn)` | residual vectors (per antenna arrays) -> covariance for IRC |

With the ofdm library (`dsp/ofdm.h`):

- `dsp_ofdm_extract_cf32(plan, grid, stride, data, dmrs, ptrs)` returns,
  per receive antenna, the DM-RS REs of CDM group `g` for the whole slot
  in mapping order (symbol after symbol, ascending subcarrier). DM-RS
  symbol `d` of the group starts at `dmrs[g] + d * n_pilot` with
  `n_pilot = 6 n_PRB` (type 1) or `4 n_PRB` (type 2), as `y0`/`y1` above
  (no reserved REs on DM-RS positions).
- `dsp_ofdm_dmrs_stream_cf32(plan, layer, ...)` gives the layer's
  transmitted DM-RS values in the same order, amplitude and OCC included
  (`beta w_f(k') w_t(l') r(2n+k')`). Use them as `ref0`/`ref1` with
  `wf = wt = +1` and `scale = 1/beta^2` (`beta = amp * sqrt(2)`): the
  conjugate multiplication then applies the port's OCC, and the CDM
  despreading (`cdm = 1`) cancels the other port of the group.
- the data REs (`data`) are contiguous in mapping order per antenna. In
  symbols without DM-RS they are the allocation's subcarriers in order,
  so `y` and the interpolated channel line up directly; in DM-RS symbols
  that carry data (`n_cdm_no_data = 1`) only the other CDM group's
  subcarriers carry data, and the channel must be taken on those
  subcarriers (one gather) before `dsp_eq_mimo`.

Estimate positions for NR DMRS type 1 (`delta` = CDM group):

| case | estimates | `p0_half` | `step_half` |
|---|---|---|---|
| one port in the CDM group (`cdm = 0`) | one per pilot, `k = 2i + delta` | `2 delta` | 4 |
| two ports (`cdm = 1`) | one per pilot pair, centre `k = 4i + 1 + delta` | `2 (1 + delta)` | 8 |

Type 2: one port `k = 6n + k' + delta` is not uniform (pairs of adjacent
pilots); use `cdm = 1` (centre `k = 6n + delta + 0.5`, `p0_half = 2 delta +
1`, `step_half = 12`). LTE CRS: pilots every 6 subcarriers with offset
`v_shift` (`p0_half = 2 v_shift`, `step_half = 12`) and `dsp_eq_ls`.

Noise variance: with `cdm = 1` each estimate averages two pilots, so
`dsp_eq_noise_est` of the despread estimates returns half the per-RE
noise; multiply by 2 (and in general by the number of pilots averaged).

The equalizer accepts the channel at any granularity: per RE after
interpolation (`sc_per_h = 1`), or per PRB / per pilot group without
interpolation (`sc_per_h = 12`, 4, 6, ...).

## Thread safety and CPU selection

All functions are reentrant. Nothing is initialized lazily: the kernel
family is fixed at build time (`dsp_eq_impl()` reports it), so there is
no CPU detection that could race or go stale when a thread migrates
between big and LITTLE cores. See the README for why one kernel set
serves both the Cortex-A55 and the Cortex-A78.
