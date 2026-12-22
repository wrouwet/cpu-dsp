/* DVB-S2/S2X frame error rate, full chain (BCH + LDPC), QPSK over AWGN.
 * bler_dvb <std> <frame> <num> <den> <snr_lo> <snr_hi> <step> <frames> [iterations]
 * SNR is Es/N0 (dB). Prints FER after LDPC and after BCH. */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dvb/dvb.h"

static const struct dvb_code *code;
static int frames, iters = 30, next;
static double sigma;
static long err_ldpc, err_bch;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

static void *worker(void *arg)
{
    (void)arg;
    struct dvb_ldpc_dec *d = dvb_ldpc_dec_new();
    uint8_t *m = malloc(64800), *b = malloc(64800), *cw = malloc(64800), *o = malloc(64800);
    int8_t *llr = malloc(64800);
    struct nr5g_ldpc_dec_cfg cfg = {.max_iter = iters, .offset = 2};
    for (;;) {
        pthread_mutex_lock(&mu);
        int f = next++;
        pthread_mutex_unlock(&mu);
        if (f >= frames)
            break;
        uint64_t s = 0x9E3779B97F4A7C15ull * (f + 1) ^ (uint64_t)(sigma * 1e7);
#define XS() (s ^= s << 13, s ^= s >> 7, s ^= s << 17, s)
        for (uint32_t k = 0; k < code->Kbch; k++)
            m[k] = XS() & 1;
        /* Codes with Nbch < K (VL-SNR) are shortened: the first K - Nbch
         * information bits are zero. */
        memset(b, 0, code->K - code->Nbch);
        dvb_bch_encode(code, m, b + code->K - code->Nbch);
        dvb_ldpc_encode(code, b, cw);
        for (uint32_t k = 0; k < code->N; k++) {
            double u = ((XS() >> 11) + 1.0) / 9007199254740993.0, v = ((XS() >> 11) + 1.0) / 9007199254740993.0;
            double y = (cw[k] ? -1 : 1) + sigma * sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
            long q = lrint(2 * y / (sigma * sigma) * 4);
            llr[k] = q > 127 ? 127 : q < -127 ? -127 : q;
        }
        dvb_ldpc_decode(d, code, &cfg, llr, o);
        uint8_t *ob = o + code->K - code->Nbch;
        int el = memcmp(o, b, code->K) != 0;
        int eb = dvb_bch_decode(code, ob) < 0 || memcmp(ob, m, code->Kbch) != 0;
        pthread_mutex_lock(&mu);
        err_ldpc += el;
        err_bch += eb;
        pthread_mutex_unlock(&mu);
    }
    free(m); free(b); free(cw); free(o); free(llr);
    dvb_ldpc_dec_free(d);
    return NULL;
}

int main(int argc, char **argv)
{
    if (argc < 9) {
        fprintf(stderr, "usage: %s std frame num den snr_lo snr_hi step frames [iterations]\n", argv[0]);
        return 1;
    }
    code = dvb_code_find(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
    if (!code) {
        fprintf(stderr, "no such code\n");
        return 1;
    }
    double lo = atof(argv[5]), hi = atof(argv[6]), step = atof(argv[7]);
    frames = atoi(argv[8]);
    if (argc > 9)
        iters = atoi(argv[9]);
    printf("# DVB-S2%s %d/%d N=%u K=%u Kbch=%u t=%d, QPSK, %d iterations, %d frames\n",
           code->std == 2 ? "X" : "", code->num, code->den, code->N, code->K, code->Kbch, code->t,
           iters, frames);
    printf("# EsN0_dB  FER_LDPC  FER_BCH\n");
    for (double snr = lo; snr <= hi + 1e-9; snr += step) {
        sigma = sqrt(1.0 / pow(10, snr / 10));
        err_ldpc = err_bch = 0;
        next = 0;
        pthread_t th[4];
        for (int t = 0; t < 4; t++)
            pthread_create(&th[t], NULL, worker, NULL);
        for (int t = 0; t < 4; t++)
            pthread_join(th[t], NULL);
        printf("%7.2f  %8.5f  %8.5f\n", snr, (double)err_ldpc / frames, (double)err_bch / frames);
        fflush(stdout);
    }
    return 0;
}
