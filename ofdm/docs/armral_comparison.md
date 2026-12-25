# libdsp_ofdm and ArmRAL

[ArmRAL](https://gitlab.arm.com/networking/ral) 26.10 (NEON build) overlaps
with this library in the Gold sequence generator, complex vector multiply
and batched complex matrix-vector products (the shape of precoding).
`bench/armral_vs_ofdm.c` runs both on identical memory.

## Same results

`armral_vs_ofdm check`:

- Gold: `dsp_seq_gold_packed` equals `armral_seq_generator` bit for bit
  for 200 c_init values and lengths 8..12000 (ArmRAL leaves the bits after
  the requested length in the last byte unmasked; the comparison masks
  them).
- Precoding cf32 4x4: max |difference| 1.2e-7.
- Precoding cs16 4x4: max 3 LSB. ArmRAL accumulates in 64 bits and rounds
  once; libdsp_ofdm rounds each product (SQRDMLAH), within 2L LSB of the
  exact result.

## Cycles

llvm-mca on the qemu trace of one call, `-mcpu=cortex-a55` / `-mcpu=cortex-a78`
(see the README for the caveat on the A78 model; Neoverse-N1 model for
the Gold sequence: 0.064 ours vs 0.169 ArmRAL per bit):

| Operation | Size | libdsp_ofdm A55 | ArmRAL A55 | libdsp_ofdm A78 | ArmRAL A78 |
|---|---|---|---|---|---|
| Gold sequence, packed | per bit | 0.144 | 0.387 | 0.061 | 0.223 |
| precoding cf32 2x2 | per RE | 8.4 | 46.0 | 5.0 | 15.0 |
| precoding cf32 4x4 | per RE | 24.2 | 124.0 | 18.1 | 44.0 |
| precoding cs16 4x4 | per RE | 12.2 | 113.5 | 5.6 | 36.1 |
| complex scale (ours: FFT bins -> grid with phase) | per sample | 2.86 | 7.3 | 1.52 | 2.5 |

ArmRAL calls: `armral_seq_generator(n, c_init, out)`;
`armral_cmplx_mat_vec_mult_batch_f32/_i16(1, n_re, P, L, W, x, y)` (one
matrix, n_re vectors; its element-major layout is exactly per-layer and
per-port buffers stacked); `armral_cmplx_vecmul_f32(n, x, w, y)` against a
constant vector (it also loads the second operand, which the fused
libdsp_ofdm path does not need).

Why the differences: ArmRAL's Gold generator does 64 bits per step with
three PMULLs per m-sequence and a serial dependency between steps;
libdsp_ofdm advances 128 bits with 11 EXT/EOR from a 512-bit window with
no dependency between consecutive blocks. ArmRAL's batched matrix-vector
product is general over the batch layout and reloads matrix elements per
vector pair; libdsp_ofdm keeps the weights of up to four ports in
registers and uses the interleaved complex form without LD2/ST2.

## Reproducing

Cross-built ArmRAL (NEON): `armral/build-a64/libarmral.a`.

```
aarch64-linux-gnu-gcc -O2 -mcpu=cortex-a55 -c ofdm/bench/armral_vs_ofdm.c \
    -Iofdm/include -Iarmral/include -o armral_vs_ofdm.o
aarch64-linux-gnu-g++ -static armral_vs_ofdm.o build-ofdm-a64/libdsp_ofdm.a \
    armral/build-a64/libarmral.a -lm -o armral_vs_ofdm
qemu-aarch64 -L /usr/aarch64-linux-gnu ./armral_vs_ofdm check
python3 ofdm/tools/mca_trace.py --units 3276 ./armral_vs_ofdm pc4x4_armral
```

On a native Arm machine (e.g. GitHub's Arm runner) build with `gcc ...
-lstdc++ -lm` and time with `./armral_vs_ofdm --time <case>`.
