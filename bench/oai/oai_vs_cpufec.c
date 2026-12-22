/* OAI nrLDPC_decoder vs cpu-fec on identical code blocks and noise, one core.
 * Each decoder gets its own native LLR quantization (OAI: ldpctest's
 * quantize8bit with D = sigma/16; cpu-fec: 2y/sigma^2 * 4). OAI is built from
 * openairinterface5g (libldpc.so, AVX2), called through LDPCdecoder(). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nr5g/nr5g.h"
#include "openair1/PHY/CODING/nrLDPC_defs.h"
#include "openair1/PHY/CODING/coding_defs.h"
LDPC_initfunc_t LDPCinit;
LDPC_decoderfunc_t LDPCdecoder;

static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint64_t rs = 88172645463325252ull;
static double gauss(void){
  rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;double u=((rs>>11)+1.0)/9007199254740993.0;
  rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;double v=((rs>>11)+1.0)/9007199254740993.0;
  return sqrt(-2*log(u))*cos(6.283185307179586*v);}
static int8_t q8(double D,double x){double q=floor(x/D);return q<=-128?-128:q>=127?127:(int8_t)q;}

static double oai_k = 16.0;   /* ldpctest: D = sigma / 16; OAI_K overrides */
struct bcase { const char *name; int bg, R; uint32_t Kp, E; double snr; };

int main(int argc, char **argv)
{
  double secs = argc > 1 ? atof(argv[1]) : 1.0;
  int iters = argc > 2 ? atoi(argv[2]) : 10;
  if (getenv("OAI_K")) oai_k = atof(getenv("OAI_K"));
  int oai_it = getenv("OAI_IT") ? atoi(getenv("OAI_IT")) : iters;      /* OAI max iterations (ET table) */
  double snr_add = getenv("SNR_ADD") ? atof(getenv("SNR_ADD")) : 0;   /* shift every case */
  static const struct bcase cases[] = {
    {"BG1 Z=384 R=1/3", 1, 13, 8448, 25344, -0.5},
    {"BG1 Z=384 R=8/9", 1, 89, 8448, 9504, 7.5},
    {"BG2 Z=384 R=1/5", 2, 15, 3840, 19200, -3.5},
    {"BG2 Z=384 R=2/3", 2, 23, 3840, 5760, 4.5},
  };
  enum { NF = 32 };
  LDPCinit();
  struct nr5g_ldpc_dec *dec = nr5g_ldpc_dec_new();
  static uint8_t c[8448], d[68 * 384], out[8448], cp[NF][1056], oo[68 * 384];   /* OAI writes past K bits */
  int8_t (*wo)[68 * 384] = aligned_alloc(64, sizeof(int8_t[NF][68 * 384]));
  int8_t (*wc)[68 * 384] = aligned_alloc(64, sizeof(int8_t[NF][68 * 384]));
  t_nrLDPC_time_stats ts; memset(&ts, 0, sizeof ts);
  decode_abort_t ab; init_abort(&ab);
  if (argc > 3) {   /* sweep: FER vs Es/N0, both decoders, same frames */
    int nfr = atoi(argv[3]);
    printf("FER, %d max iterations, %d frames per point\n%-16s %6s %10s %10s\n", iters, nfr, "case", "Es/N0", "OAI", "cpu-fec");
    for (unsigned ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
      const struct bcase *b = &cases[ci];
      struct nr5g_ldpc_seg s;
      nr5g_ldpc_segment(b->Kp, b->bg, &s);
      t_nrLDPC_dec_params p = {.BG = b->bg, .Z = s.Z, .R = b->R, .numMaxIter = iters,
                               .Kprime = s.K, .outMode = nrLDPC_outMode_BIT, .n_segments = 1};
      struct nr5g_ldpc_dec_cfg cfg = {.max_iter = iters, .offset = 2, .n_rx = b->E};
      for (double snr = b->snr - 0.6; snr <= b->snr + 1.01; snr += 0.2) {
        double sigma = sqrt(1.0 / pow(10, snr / 10));
        int fo = 0, fc = 0;
        for (int f = 0; f < nfr; f++) {
          for (int i = 0; i < s.K; i++) c[i] = rand() & 1;
          nr5g_ldpc_encode(&s, c, d);
          nr5g_pack(c, cp[0], s.K);
          memset(wo[0], 0, sizeof wo[0]); memset(wc[0], 0, sizeof wc[0]);
          for (uint32_t i = 0; i < b->E; i++) {
            double y = (d[i] ? -1 : 1) + sigma * gauss();
            wo[0][2 * s.Z + i] = q8(sigma / oai_k, y);
            long q = lrint(2 * y / (sigma * sigma) * 4);
            wc[0][i] = q > 127 ? 127 : q < -127 ? -127 : q;
          }
          set_abort(&ab, false);
          LDPCdecoder(&p, wo[0], oo, &ts, &ab);
          fo += memcmp(oo, cp[0], s.K / 8) != 0;
          nr5g_ldpc_decode(dec, &s, &cfg, wc[0], out);
          uint8_t pk[1056]; nr5g_pack(out, pk, s.K);
          fc += memcmp(pk, cp[0], s.K / 8) != 0;
        }
        printf("%-16s %6.1f %10.3f %10.3f\n", b->name, snr, (double)fo / nfr, (double)fc / nfr);
      }
    }
    return 0;
  }
  printf("%d max iterations, %d frames per case at the SNR shown, plus all-random LLRs (fixed iterations)\n", iters, NF);
  printf("%-16s %5s | %-24s | %-24s | %-18s\n", "case", "Es/N0", "OAI us/CB Mbps it fer", "cpu-fec us/CB Mbps it fer",
         "fixed: OAI / cpu-fec Mbps");
  for (unsigned ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
    const struct bcase *b = &cases[ci];
    struct nr5g_ldpc_seg s;
    nr5g_ldpc_segment(b->Kp, b->bg, &s);
    double sigma = sqrt(1.0 / pow(10, (b->snr + snr_add) / 10));
    for (int f = 0; f < NF; f++) {
      for (int i = 0; i < s.K; i++) c[i] = rand() & 1;
      nr5g_ldpc_encode(&s, c, d);
      nr5g_pack(c, cp[f], s.K);                                       /* MSB first, as OAI */
      memset(wo[f], 0, sizeof wo[f]); memset(wc[f], 0, sizeof wc[f]);
      for (uint32_t i = 0; i < b->E; i++) {
        double y = (d[i] ? -1 : 1) + sigma * gauss();
        wo[f][2 * s.Z + i] = q8(sigma / oai_k, y);
        long q = lrint(2 * y / (sigma * sigma) * 4);
        wc[f][i] = q > 127 ? 127 : q < -127 ? -127 : q;
      }
    }
    t_nrLDPC_dec_params p = {.BG = b->bg, .Z = s.Z, .R = b->R, .numMaxIter = oai_it,
                             .Kprime = s.K, .outMode = nrLDPC_outMode_BIT, .n_segments = 1};
    struct nr5g_ldpc_dec_cfg cfg = {.max_iter = iters, .offset = 2, .n_rx = b->E};
    double us[2], it[2]; int fe[2];
    for (int m = 0; m < 2; m++) {
      long n = 0, itsum = 0; fe[m] = 0;
      double t0 = now(), t;
      do {
        for (int f = 0; f < NF; f++, n++) {
          if (m == 0) {
            set_abort(&ab, false);
            itsum += LDPCdecoder(&p, wo[f], oo, &ts, &ab);
            if (n < NF) fe[m] += memcmp(oo, cp[f], s.K / 8) != 0;
          } else {
            itsum += abs(nr5g_ldpc_decode(dec, &s, &cfg, wc[f], out));
            if (n < NF) { uint8_t pk[1056]; nr5g_pack(out, pk, s.K); fe[m] += memcmp(pk, cp[f], s.K / 8) != 0; }
          }
        }
        t = now() - t0;
      } while (t < secs);
      us[m] = t / n * 1e6; it[m] = (double)itsum / n;
    }
    /* Fixed iterations: random +-10 LLRs never satisfy the parity checks. */
    for (uint32_t i = 0; i < b->E; i++) {
      int8_t v = (rand() & 1) ? 10 : -10;
      wo[0][2 * s.Z + i] = v; wc[0][i] = v;
    }
    double fx[2];
    for (int m = 0; m < 2; m++) {
      long n = 0; double t0 = now(), t;
      do {
        for (int f = 0; f < 8; f++, n++) {
          if (m == 0) { set_abort(&ab, false); LDPCdecoder(&p, wo[0], oo, &ts, &ab); }
          else nr5g_ldpc_decode(dec, &s, &cfg, wc[0], out);
        }
        t = now() - t0;
      } while (t < secs);
      fx[m] = s.K / (t / n * 1e6);
    }
    printf("%-16s %5.1f | %7.1f %6.1f %4.2f %2d/%d | %7.1f %6.1f %4.2f %2d/%d | %7.1f / %7.1f (x%.2f)\n",
           b->name, b->snr + snr_add, us[0], s.K / us[0], it[0], fe[0], NF, us[1], s.K / us[1], it[1], fe[1], NF,
           fx[0], fx[1], fx[1] / fx[0]);
  }
  return 0;
}
