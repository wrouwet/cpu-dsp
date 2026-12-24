#ifndef REF_DFT_H
#define REF_DFT_H
/* X[k] = sum_t x[t] exp(sign 2 pi i k t / n), interleaved complex double. */
void ref_dft(int n, const double *x, double *X, int sign);
#endif
