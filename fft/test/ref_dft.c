/* Double-precision reference DFT (recursive mixed radix, any n). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "ref_dft.h"

static void rec(int n, const double *x, int stride, double *X, int sign)
{
    int p = 2;
    while (n % p) p++;
    if (p == n || n <= 5) {
        for (int k = 0; k < n; k++) {
            double sr = 0, si = 0;
            for (int t = 0; t < n; t++) {
                double a = sign * 2.0 * M_PI * (double)((long)k * t % n) / n;
                double c = cos(a), s = sin(a);
                double xr = x[2 * t * stride], xi = x[2 * t * stride + 1];
                sr += xr * c - xi * s;
                si += xr * s + xi * c;
            }
            X[2 * k] = sr;
            X[2 * k + 1] = si;
        }
        return;
    }
    int m = n / p;
    double *Y = malloc(sizeof(double) * 2 * n);
    for (int r = 0; r < p; r++)
        rec(m, x + 2 * r * stride, stride * p, Y + 2 * r * m, sign);
    for (int k = 0; k < n; k++) {
        double sr = 0, si = 0;
        for (int r = 0; r < p; r++) {
            double a = sign * 2.0 * M_PI * (double)((long)r * k % n) / n;
            double c = cos(a), s = sin(a);
            double yr = Y[2 * (r * m + k % m)], yi = Y[2 * (r * m + k % m) + 1];
            sr += yr * c - yi * s;
            si += yr * s + yi * c;
        }
        X[2 * k] = sr;
        X[2 * k + 1] = si;
    }
    free(Y);
}

void ref_dft(int n, const double *x, double *X, int sign)
{
    rec(n, x, 1, X, sign);
}
