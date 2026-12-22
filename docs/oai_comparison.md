# cpu-fec against OpenAirInterface (LDPC decoder)

OpenAirInterface's `nrLDPC_decoder` (`libldpc.so`, AVX2) and cpu-fec
(AVX2) on one i7-7600U core at 3.9 GHz on AC power, same code blocks, same
noise. Each decoder gets its own LLR quantization: OAI the one from its
`ldpctest` (`quantize8bit` with D = sigma/16; scalings from sigma/8 to
sigma/32 give the same error rates, so it is close to OAI's best), cpu-fec
2y/sigma^2 x 4. QPSK/AWGN, Es/N0 as shown, throughput on K = 22Z / 10Z.

OAI's decoder is a two-pass flooding min-sum (no offset or scaling);
cpu-fec is layered offset min-sum. OAI supports rates 1/3, 2/3, 8/9 (BG1)
and 1/5, 1/3, 2/3 (BG2); the four cases below are the ones both run.

## Fixed iterations

10 iterations on random +-10 LLRs, which never satisfy the checks:

| Case (Z = 384) | OAI | cpu-fec | Ratio |
|---|---|---|---|
| BG1 R=1/3 | 25.6 Mbps | 54.0 Mbps | 2.1x |
| BG1 R=8/9 | 100.8 Mbps | 184.8 Mbps | 1.8x |
| BG2 R=1/5 | 18.6 Mbps | 39.7 Mbps | 2.1x |
| BG2 R=2/3 | 67.1 Mbps | 143.2 Mbps | 2.1x |

## Error rate

Frame error rate, 200 frames per point (`oai_vs_cpufec 0 <iter> 200`):

| Case | Es/N0 | OAI, 10 it | cpu-fec, 10 it | OAI, 25 it | cpu-fec, 25 it |
|---|---|---|---|---|---|
| BG1 R=1/3 | -0.9 | 1.000 | 0.095 | 1.000 | 0.000 |
| BG1 R=1/3 | -0.3 | 1.000 | 0.000 | 0.535 | 0.000 |
| BG1 R=1/3 | 0.1 | 0.680 | 0.000 | 0.000 | 0.000 |
| BG1 R=8/9 | 6.9 | 0.110 | 0.000 | 0.000 | 0.000 |
| BG2 R=1/5 | -3.3 | 1.000 | 0.110 | 0.995 | 0.000 |
| BG2 R=1/5 | -2.9 | 1.000 | 0.000 | 0.460 | 0.000 |
| BG2 R=1/5 | -2.5 | 0.970 | 0.000 | 0.000 | 0.000 |
| BG2 R=2/3 | 4.1 | 0.370 | 0.000 | 0.000 | 0.000 |

At 10 iterations OAI needs about 1 dB more than cpu-fec at the low rates
and 0.3-0.5 dB more at the high rates; at 25 iterations it is still about
0.8 dB (BG1 R=1/3) and 1.2 dB (BG2 R=1/5) behind cpu-fec at 25 iterations.

## Same operating point

Each case at an Es/N0 where both decoders decode all 32 frames, OAI with
up to 25 iterations (it needs them), cpu-fec with up to 10, both stopping
early (OAI on its parity check, cpu-fec on its syndrome):

| Case | Es/N0 | OAI us/CB (avg it) | cpu-fec us/CB (avg it) | Ratio |
|---|---|---|---|---|
| BG1 R=1/3 | 0.3 | 473.5 (10.3) | 118.1 (5.5) | 4.0x |
| BG1 R=8/9 | 8.3 | 54.8 (5.1) | 20.9 (3.0) | 2.6x |
| BG2 R=1/5 | -2.7 | 407.4 (16.8) | 82.9 (7.1) | 4.9x |
| BG2 R=2/3 | 5.3 | 40.5 (5.8) | 15.9 (4.3) | 2.5x |

## Reproducing

OAI commit c5d3ed2 (2026-12-19), `cmake -GNinja -DCMAKE_BUILD_TYPE=Release
-DAUTO_DOWNLOAD_ASN1C=ON`, then `ninja ldpc` (the full `ldpctest` target
did not build here: OAI's bundled asn1c crashes with GCC 15, and the
decoder does not need it). SIMDe at 1c68d9a as OAI's build helper pins.
GCC 15.2, `-march=native` for both.

```
gcc -O2 -march=native bench/oai/oai_vs_cpufec.c bench/oai/oai_stubs.c \
    -I$OAI -I$OAI/openair1 -I$OAI/common/utils -I$OAI/openair2 -I$OAI/openair3/UTILS \
    -I$OAI/build -I$OAI/common/utils/T -I$OAI/build/common/utils/T \
    -I$OAI/nfapi/open-nFAPI/nfapi/public_inc -I$SIMDE -Iinclude \
    build/libnr5g.a $OAI/build/libldpc.so -Wl,-rpath,$OAI/build -lm -o oai_vs_cpufec
taskset -c 1 ./oai_vs_cpufec 1 10                       # fixed + early termination
SNR_ADD=0.8 OAI_IT=25 taskset -c 1 ./oai_vs_cpufec 1 10 # same operating point
taskset -c 1 ./oai_vs_cpufec 0 10 200                   # FER sweep
```

`oai_stubs.c` supplies the logging, tracer and thread-pool symbols that
`libldpc.so` references from the rest of OAI; `LDPCdecoder()` does not
call them. Note that OAI writes its hard decisions in 32-bit words past
the K output bits, so its output buffer must be larger than K/8 bytes.
