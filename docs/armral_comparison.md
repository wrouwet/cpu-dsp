# cpu-fec against the Arm RAN Acceleration Library (ArmRAL)

ArmRAL 26.10 (BSD-3-Clause, gitlab.arm.com/networking/ral, tag
`armral-26.10`), NEON build, and cpu-fec on identical code blocks and
noise. ArmRAL builds for AArch64 only, so the harness
(`bench/armral/armral_vs_cpufec.c`) runs on Arm: error rates below were
taken under qemu (bit-exact, timing irrelevant); throughput comes from
the native Arm CI job and from Cortex-A55 hardware.

## Same codes, same results where they should be

`armral_vs_cpufec check` confirms, before anything is timed:

- the LDPC encoders produce the same codeword (BG1 and BG2, Z = 384),
- the polar frozen/parity sets are the same (UCI configurations),
- the LTE turbo encoders produce the same three streams,
- CRC24A over a packed 8448-bit block is the same,
- both decoders decode noiseless input.

## Error rate

QPSK, AWGN, Es/N0 per symbol; both libraries get the same int8 LLRs,
8y/sigma^2 (1 LSB = 0.25). This is cpu-fec's recommended scale and also
ArmRAL's own: its QPSK demodulator with the `ulp = 2^10 sigma^2 sqrt2`
recommended in armral.h produces the same values. Because a decoder can
prefer another scale, ArmRAL was also run with its LLRs multiplied by
0.5, 1.25, 1.5 and 2. 200 frames per point; LDPC up to 10 iterations
with early termination on both sides; turbo 6 iterations; polar CA-SCL
with CRC11 selection over the list.

Frame error rate:

| Case | Es/N0 | cpu-fec | ArmRAL x1 | ArmRAL x1.5 (its best) | ArmRAL x2 |
|---|---|---|---|---|---|
| LDPC BG1 Z=384 R=1/3 | -0.9 | 0.065 | 0.690 | 0.105 | 0.085 |
| LDPC BG1 Z=384 R=1/3 | -0.7 | 0.000 | 0.035 | 0.000 | 0.025 |
| LDPC BG1 Z=384 R=1/3 | +0.3 | 0.000 | 0.000 | 0.010 | 0.080 |
| LDPC BG2 Z=384 R=1/5 | -3.3 | 0.125 | 0.980 | 0.250 | 0.095 |
| LDPC BG2 Z=384 R=1/5 | -3.1 | 0.000 | 0.505 | 0.020 | 0.005 |
| LDPC BG2 Z=384 R=2/3 | 3.9 | 0.000 | 0.030 | 0.005 | 0.005 |
| Turbo K=6144 R=1/3 | -1.2 | 0.135 | 0.860 | 0.825 | 0.840 |
| Turbo K=6144 R=1/3 | -1.0 | 0.005 | 0.210 | 0.165 | 0.175 |
| Turbo K=1024 R=1/3 | -1.0 | 0.065 | 0.285 | 0.285 | 0.275 |
| Polar A=40 E=180 L=8 | -2.0 | 0.080 | 0.085 | | |
| Polar A=200 E=864 L=8 | -2.5 | 0.065 | 0.065 | | |
| Polar A=40 E=180 L=1 | -1.0 | 0.230 | 0.230 | | |

- **LDPC**: at the shared scale ArmRAL needs about 0.2 dB (BG1 R=1/3)
  to 0.4 dB (BG2 R=1/5) more. Scaling its LLRs up closes part of the
  gap (x1.5: about 0.1 / 0.15 dB) but introduces failures at high SNR,
  which grow at x2 (5-8% of frames at BG1 R=1/3 above 0 dB). cpu-fec had
  no failures above its waterfall in any run.
- **Turbo**: ArmRAL needs about 0.2-0.3 dB more at 6 iterations, at every
  scale tried.
- **Polar**: the same within the statistics (200 frames per point); both
  are CA-SCL on the same code construction.

Polar uses i_il = 0 (UCI) because ArmRAL's subchannel functions do not
include the input interleaver; the CRC check is done with cpu-fec's CRC
on ArmRAL's candidates, in list order.

## Throughput

Pending: the native Arm CI job (`ci.yml`, job `arm64`) runs
`armral_vs_cpufec speed` on GitHub's Arm runner, and the Cortex-A55
board will give the target numbers. Results will be added here; qemu
timings are not meaningful.

## Reproducing

```
git clone --branch armral-26.10 https://gitlab.arm.com/networking/ral.git armral
cmake -S armral -B armral/build -DCMAKE_BUILD_TYPE=Release -DARMRAL_ARCH=NEON
cmake --build armral/build -j
gcc -O2 bench/armral/armral_vs_cpufec.c -Iarmral/include -Iinclude \
    build/libnr5g.a armral/build/libarmral.a -lstdc++ -lm -o armral_vs_cpufec
./armral_vs_cpufec check
./armral_vs_cpufec fer 200 10                 # SCALE_ARMRAL=1.5 to scale ArmRAL's LLRs
taskset -c 1 ./armral_vs_cpufec speed 1 10
```

Cross-built here with `aarch64-linux-gnu-gcc`/`g++` 15 and run with
`qemu-aarch64`.
