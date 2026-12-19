/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Linear layers of the cpu profile through a host BLAS. PoCL
 *             runs the gemm_cpu kernels at 30-200 GFLOP/s; for prefill and
 *             the ViT (M >= BLAS_MIN_ROWS) the buffers, which live in host
 *             memory on CPU devices, are mapped, the weights dequantised to
 *             float in wide slabs of rows, and each slab goes through
 *             cblas_sgemm straight into the output (a residual through
 *             beta = 1), followed by the kernels' epilogue (bias, GELU,
 *             SiLU gate). Decode stays on the kernels.
 *
 * SPDX-License-Identifier: Unlicense
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "internal.h"

#ifdef EDCL_HAVE_BLAS
#include <cblas.h>

#define BLAS_MIN_ROWS 16
/* Weight rows per sgemm (a multiple of 8). OpenBLAS on a Ryzen 3950X ran
 * a 340 x N x 3072 product at 31, 43, 152 and 246 GFLOP/s for N = 256,
 * 512, 2048 and 16384: wide chunks matter more than cache residency, and
 * dequantising 16384 x 3072 weights takes about 20 ms. */
#define BLAS_SLAB 4096

/* OpenBLAS's thread count (absent from other BLAS libraries). */
extern void openblas_set_num_threads(int n) __attribute__((weak));
extern int openblas_get_num_threads(void) __attribute__((weak));

/* Physical cores: sgemm gains nothing from SMT siblings, and on a Ryzen 9
 * 3950X 32 BLAS threads next to PoCL's workers ran the prefill products at
 * 70-90 GFLOP/s against 170-250 with 16 or 8. */
static int physical_cores(void)
{
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int n = 0;
    long i;

    for (i = 0; i < ncpu; i++) {
        char path[96];
        FILE *f;
        int first = -1;

        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%ld/topology/thread_siblings_list",
                 i);
        if (!(f = fopen(path, "r")))
            return ncpu > 0 ? (int)ncpu : 1;
        if (fscanf(f, "%d", &first) != 1)
            first = (int)i;
        fclose(f);
        n += first == i;
    }
    return n > 0 ? n : 1;
}

/* Threads for the BLAS and the loops of this file: the user's
 * $OPENBLAS_NUM_THREADS or $OMP_NUM_THREADS when set, else one per
 * physical core. */
static int blas_threads(edcl_ctx *c)
{
    static int n = 0;

    if (!n) {
        const char *e = getenv("OPENBLAS_NUM_THREADS");

        if (!e || !*e)
            e = getenv("OMP_NUM_THREADS");
        n = e && atoi(e) > 0 ? atoi(e) : physical_cores();
        log_msg(c, 2, "host BLAS: %d threads", n);
    }
    return n;
}

/* The thread counts in force around one call, set to nt and put back
 * afterwards so that the host program keeps its own. The OpenMP build of
 * OpenBLAS takes omp_get_max_threads() of the calling thread on every
 * call (overriding openblas_set_num_threads); the pthread build takes
 * openblas_set_num_threads. */
struct tsave {
    int omp, ob;
};

static void threads_enter(struct tsave *t, int nt)
{
#ifdef _OPENMP
    t->omp = omp_get_max_threads();
    omp_set_num_threads(nt);
#endif
    t->ob = openblas_get_num_threads ? openblas_get_num_threads() : 0;
    if (openblas_set_num_threads && t->ob != nt)
        openblas_set_num_threads(nt);
}

static void threads_leave(const struct tsave *t, int nt)
{
#ifdef _OPENMP
    omp_set_num_threads(t->omp);
#endif
    if (openblas_set_num_threads && t->ob > 0 && t->ob != nt)
        openblas_set_num_threads(t->ob);
}

/* One mapping per distinct buffer of the call. */
struct bmap {
    cl_mem b;
    cl_map_flags fl;
    size_t bytes;
    void *p;
};

static void want(struct bmap *m, int *n, cl_mem b, cl_map_flags fl,
                 size_t bytes)
{
    int i;

    if (!b)
        return;
    for (i = 0; i < *n; i++)
        if (m[i].b == b) {
            m[i].fl |= fl;
            if (bytes > m[i].bytes)
                m[i].bytes = bytes;
            return;
        }
    m[*n].b = b;
    m[*n].fl = fl;
    m[*n].bytes = bytes;
    m[*n].p = NULL;
    (*n)++;
}

static void *ptr(const struct bmap *m, int n, cl_mem b)
{
    int i;

    for (i = 0; b && i < n; i++)
        if (m[i].b == b)
            return m[i].p;
    return NULL;
}

/* Rows n0 .. n0 + ns - 1 of W as float into F [ns, K]. */
static void dequant(const struct dmat *W, const void *w, const uint16_t *s,
                    int n0, int ns, float *F, int nt)
{
    const int K = W->k, nb = K / 32;
    int r;

#pragma omp parallel for schedule(static) num_threads(nt)
    for (r = 0; r < ns; r++) {
        const long n = n0 + r;
        float *f = F + (size_t)r * K;
        int k, b;

        switch (W->type) {
        case W_BF16: {
            const uint16_t *q = (const uint16_t *)w + n * K;

            for (k = 0; k < K; k++) {
                uint32_t u = (uint32_t)q[k] << 16;

                memcpy(f + k, &u, 4);
            }
            break;
        }
        case W_Q8: {
            const int8_t *q = (const int8_t *)w + n * K;

            for (b = 0; b < nb; b++) {
                const float d = half_to_f32(s[n * nb + b]);

                for (k = 0; k < 32; k++)
                    f[b * 32 + k] = d * q[b * 32 + k];
            }
            break;
        }
        case W_Q4: {
            const uint8_t *q = (const uint8_t *)w + n * nb * 16;

            for (b = 0; b < nb; b++) {
                const float d = half_to_f32(s[n * nb + b]);

                for (k = 0; k < 16; k++) {
                    f[b * 32 + k] = d * ((q[b * 16 + k] & 15) - 8);
                    f[b * 32 + 16 + k] = d * ((q[b * 16 + k] >> 4) - 8);
                }
            }
            break;
        }
        default:
            break;
        }
    }
}

/* Scratch kept in the context between calls (page faults on 100 MB per
 * call would cost more than the dequantisation). */
static float *scratch(edcl_ctx *c, int which, size_t n)
{
    if (c->blas_n[which] < n) {
        float *p = realloc(c->blas_buf[which], n * sizeof(float));

        if (!p)
            return NULL;
        c->blas_buf[which] = p;
        c->blas_n[which] = n;
    }
    return c->blas_buf[which];
}

static float silu_h(float x) { return x / (1.0f + expf(-x)); }

static float gelu_h(float x)
{
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}

int blas_linear(edcl_ctx *c, int M, const struct dmat *W, cl_mem X, int lda,
                cl_mem bias, int act, cl_mem R, int ldr, cl_mem Y, int ldc)
{
    static int enabled = -1;
    const int N = W->n, K = W->k, gate = act == ACT_SILU_GATE_HOST;
    const int nout = gate ? N / 2 : N;
    struct bmap m[6];
    int nm = 0, i, n0, ret = 1, nt;
    struct tsave ts;
    float *F = NULL, *T = NULL;
    const float *x, *bi, *res;
    float *y;
    double t0 = 0;
    cl_int e;

    if (enabled < 0) {
        const char *env = getenv("EDCL_BLAS");

        enabled = !(env && strcmp(env, "0") == 0);
        log_msg(c, 2, "cpu profile prefill: %s",
                enabled ? "host BLAS" : "OpenCL kernels ($EDCL_BLAS=0)");
    }
    if (!enabled || c->profile != EDCL_PROFILE_CPU || M < BLAS_MIN_ROWS ||
        X == Y ||
        (W->type != W_F32 && W->type != W_BF16 && W->type != W_Q8 &&
         W->type != W_Q4) ||
        (W->type >= W_Q8 && K % 32) || (gate && N % 8) || (R && act == 1))
        return 0;
    if (c->err.code)
        return c->err.code;
    nt = blas_threads(c);
    threads_enter(&ts, nt);

    {
        static const size_t per[] = {4, 2, 1, 0};
        size_t wb =
            W->type == W_Q4 ? (size_t)N * K / 2 : per[W->type] * (size_t)N * K;

        want(m, &nm, W->w, CL_MAP_READ, wb);
        if (W->type >= W_Q8)
            want(m, &nm, W->s, CL_MAP_READ, (size_t)N * (K / 32) * 2);
    }
    want(m, &nm, X, CL_MAP_READ, ((size_t)(M - 1) * lda + K) * 4);
    want(m, &nm, bias, CL_MAP_READ, (size_t)N * 4);
    want(m, &nm, R, CL_MAP_READ, ((size_t)(M - 1) * ldr + nout) * 4);
    want(m, &nm, Y, CL_MAP_READ | CL_MAP_WRITE,
         ((size_t)(M - 1) * ldc + nout) * 4);
    if (c->prof)
        clFinish(c->queue);
    for (i = 0; i < nm; i++) {
        m[i].p = clEnqueueMapBuffer(c->queue, m[i].b, CL_TRUE, m[i].fl, 0,
                                    m[i].bytes, 0, NULL, NULL, &e);
        if (e != CL_SUCCESS) {
            err_set(&c->err, EDCL_EDEVICE, "blas: mapping %zu bytes: %s (%d)",
                    m[i].bytes, cl_errstr(e), e);
            ret = EDCL_EDEVICE;
            goto out;
        }
    }
    if (c->prof)
        t0 = now_seconds();
    x = ptr(m, nm, X);
    bi = ptr(m, nm, bias);
    res = ptr(m, nm, R);
    y = ptr(m, nm, Y);
    if (W->type != W_F32 &&
        !(F = scratch(c, 0, (size_t)(N < BLAS_SLAB ? N : BLAS_SLAB) * K))) {
        err_set(&c->err, EDCL_ENOMEM, "blas: weight slab");
        ret = EDCL_ENOMEM;
        goto out;
    }
    if (gate &&
        !(T = scratch(c, 1, (size_t)M * (N < BLAS_SLAB ? N : BLAS_SLAB)))) {
        err_set(&c->err, EDCL_ENOMEM, "blas: product slab");
        ret = EDCL_ENOMEM;
        goto out;
    }
    for (n0 = 0; n0 < N; n0 += BLAS_SLAB) {
        const int ns = N - n0 < BLAS_SLAB ? N - n0 : BLAS_SLAB;
        const float *wf;
        int r;

        if (W->type == W_F32)
            wf = (const float *)ptr(m, nm, W->w) + (size_t)n0 * K;
        else {
            dequant(W, ptr(m, nm, W->w), ptr(m, nm, W->s), n0, ns, F, nt);
            wf = F;
        }
        if (gate) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, ns, K, 1.0f,
                        x, lda, wf, K, 0.0f, T, ns);
#pragma omp parallel for schedule(static) num_threads(nt)
            for (r = 0; r < M; r++) {
                const float *t = T + (size_t)r * ns;
                float *yr = y + (size_t)r * ldc;
                const float *rr = res ? res + (size_t)r * ldr : NULL;
                int j, q;

                /* Rows interleaved by fours: 4 gate, then the 4 up. */
                for (j = 0; j < ns; j += 8)
                    for (q = 0; q < 4; q++) {
                        const int n = n0 + j + q, o = n0 / 2 + j / 2 + q;
                        float g = t[j + q], u = t[j + 4 + q];

                        if (bi) {
                            g += bi[n];
                            u += bi[n + 4];
                        }
                        g = silu_h(g) * u;
                        yr[o] = rr ? g + rr[o] : g;
                    }
            }
            continue;
        }
        /* Y = X W^T (+ R through beta = 1), then bias and GELU in place
         * (no call has both a residual and GELU). */
        if (res && res != y)
#pragma omp parallel for schedule(static) num_threads(nt)
            for (r = 0; r < M; r++)
                memcpy(y + (size_t)r * ldc + n0, res + (size_t)r * ldr + n0,
                       sizeof(float) * ns);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, ns, K, 1.0f, x,
                    lda, wf, K, res ? 1.0f : 0.0f, y + n0, ldc);
        if (bi || act == 1)
#pragma omp parallel for schedule(static) num_threads(nt)
            for (r = 0; r < M; r++) {
                float *yr = y + (size_t)r * ldc + n0;
                int j;

                for (j = 0; j < ns; j++) {
                    float v = yr[j];

                    if (bi)
                        v += bi[n0 + j];
                    yr[j] = act == 1 ? gelu_h(v) : v;
                }
            }
    }
    if (c->prof) {
        c->blas.seconds += now_seconds() - t0;
        c->blas.calls++;
        c->blas.flops += 2.0 * M * N * K;
        c->blas.bytes += 4.0 * ((double)N * K + (double)M * (K + nout));
    }
out:
    threads_leave(&ts, nt);
    for (i = 0; i < nm; i++)
        if (m[i].p)
            clEnqueueUnmapMemObject(c->queue, m[i].b, m[i].p, 0, NULL, NULL);
    return ret;
}

#else

int blas_linear(edcl_ctx *c, int M, const struct dmat *W, cl_mem X, int lda,
                cl_mem bias, int act, cl_mem R, int ldr, cl_mem Y, int ldc)
{
    return 0;
}

#endif
