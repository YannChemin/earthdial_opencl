/*
 * MODULE:     libedcl tests
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Unit tests of the OpenCL kernels against naive C references
 *             computed in double precision: GEMM and GEMV for every weight
 *             format and epilogue, LayerNorm, RMSNorm, RoPE, the three
 *             attention kernels, the pixel shuffle (against a literal
 *             transcription of the PyTorch view/permute sequence).
 *             $EDCL_DEVICE and $EDCL_PROFILE choose the device.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"
#include "quant.h"

static int failures;
static uint64_t rng = 88172645463325252ULL;

static float frand(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (float)((rng >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

static float *rnd(size_t n, float scale)
{
    float *p = malloc(n * sizeof(float));
    size_t i;

    for (i = 0; i < n; i++)
        p[i] = frand() * scale;
    return p;
}

static void check(const char *what, const float *got, const double *ref,
                  size_t n, double tol)
{
    double maxe = 0, maxr = 0;
    size_t i, at = 0;

    for (i = 0; i < n; i++) {
        double e = fabs(got[i] - ref[i]);

        if (!(e <= maxe)) {
            maxe = e;
            at = i;
        }
        if (fabs(ref[i]) > maxr)
            maxr = fabs(ref[i]);
    }
    if (!(maxe <= tol * (1.0 + maxr))) {
        printf("FAIL %-36s max err %.3g at %zu (got %g, want %g), tol %.3g\n",
               what, maxe, at, got[at], ref[at], tol * (1.0 + maxr));
        failures++;
    }
    else
        printf("ok   %-36s max err %.3g (|ref| max %.3g)\n", what, maxe, maxr);
}

static cl_mem up(edcl_ctx *c, const void *p, size_t bytes)
{
    cl_mem m = ocl_alloc(c, bytes, "test");

    ocl_upload(c, m, 0, p, bytes);
    return m;
}

static float *down(edcl_ctx *c, cl_mem m, size_t n)
{
    float *p = malloc(n * sizeof(float));

    ocl_finish(c);
    ocl_download(c, m, 0, p, n * sizeof(float));
    return p;
}

/* Build a device weight matrix of type t from float values; returns the
 * dequantised values the device sees, in wq. */
static void make_dmat(edcl_ctx *c, struct dmat *d, enum wtype t, int n, int k,
                      const float *w, float *wq)
{
    int r;

    d->type = t;
    d->n = n;
    d->k = k;
    d->s = NULL;
    if (t == W_F32) {
        d->w = up(c, w, (size_t)n * k * 4);
        memcpy(wq, w, (size_t)n * k * 4);
    }
    else if (t == W_BF16) {
        uint16_t *b = malloc((size_t)n * k * 2);
        size_t i;

        for (i = 0; i < (size_t)n * k; i++) {
            b[i] = f32_to_bf16(w[i]);
            wq[i] = bf16_to_f32(b[i]);
        }
        d->w = up(c, b, (size_t)n * k * 2);
        free(b);
    }
    else {
        const size_t qb = t == W_Q8 ? (size_t)k : (size_t)k / 2;
        uint8_t *q = malloc(qb * n);
        uint16_t *s = malloc((size_t)n * (k / 32) * 2);

        for (r = 0; r < n; r++) {
            if (t == W_Q8) {
                quant_q8_row(w + (size_t)r * k, k, (int8_t *)q + r * qb,
                             s + (size_t)r * (k / 32));
                dequant_q8_row((int8_t *)q + r * qb, s + (size_t)r * (k / 32),
                               k, wq + (size_t)r * k);
            }
            else {
                quant_q4_row(w + (size_t)r * k, k, q + r * qb,
                             s + (size_t)r * (k / 32));
                dequant_q4_row(q + r * qb, s + (size_t)r * (k / 32), k,
                               wq + (size_t)r * k);
            }
        }
        d->w = up(c, q, qb * n);
        d->s = up(c, s, (size_t)n * (k / 32) * 2);
        free(q);
        free(s);
    }
}

static double gelu(double x) { return 0.5 * x * (1.0 + erf(x / sqrt(2.0))); }

static double silu(double x) { return x / (1.0 + exp(-x)); }

static void test_linear(edcl_ctx *c, enum wtype t, int M, int N, int K, int act,
                        int resid)
{
    static const char *tn[] = {"f32", "bf16", "q8", "q4"};
    float *x = rnd((size_t)M * K, 1.0f), *w = rnd((size_t)N * K, 0.1f);
    float *wq = malloc((size_t)N * K * 4), *b = rnd(N, 0.5f);
    const int Nout = act == 2 ? N / 2 : N;
    float *r = rnd((size_t)M * Nout, 1.0f);
    double *ref = malloc((size_t)M * Nout * sizeof(double));
    struct dmat d;
    cl_mem X, B, R, Y, T;
    float *y;
    char name[96];
    int m, n, k;

    make_dmat(c, &d, t, N, K, w, wq);
    X = up(c, x, (size_t)M * K * 4);
    B = up(c, b, (size_t)N * 4);
    R = up(c, r, (size_t)M * Nout * 4);
    Y = ocl_alloc(c, (size_t)M * Nout * 4, "y");
    T = ocl_alloc(c, (size_t)M * N * 4, "tmp");
    for (m = 0; m < M; m++) {
        double raw[N];

        for (n = 0; n < N; n++) {
            double s = 0;

            for (k = 0; k < K; k++)
                s += (double)x[(size_t)m * K + k] * wq[(size_t)n * K + k];
            raw[n] = s + (act == 2 ? 0 : b[n]);
        }
        for (n = 0; n < Nout; n++) {
            double v;

            if (act == 2) {
                const int blk = n / 4, j = n % 4;
                v = silu(raw[blk * 8 + j]) * raw[blk * 8 + 4 + j];
            }
            else
                v = act == 1 ? gelu(raw[n]) : raw[n];
            ref[(size_t)m * Nout + n] =
                v + (resid ? r[(size_t)m * Nout + n] : 0);
        }
    }
    op_linear(c, M, &d, X, K, act == 2 ? NULL : B, act, resid ? R : NULL, Nout,
              Y, Nout, T);
    y = down(c, Y, (size_t)M * Nout);
    snprintf(name, sizeof(name), "linear %s M%d N%d K%d act%d res%d", tn[t], M,
             N, K, act, resid);
    if (c->err.code) {
        printf("FAIL %s: %s\n", name, c->err.msg);
        failures++;
        c->err.code = 0;
    }
    else
        check(name, y, ref, (size_t)M * Nout, 2e-5 * sqrt(K));
    clReleaseMemObject(X);
    clReleaseMemObject(B);
    clReleaseMemObject(R);
    clReleaseMemObject(Y);
    clReleaseMemObject(T);
    clReleaseMemObject(d.w);
    if (d.s)
        clReleaseMemObject(d.s);
    free(x), free(w), free(wq), free(b), free(r), free(ref), free(y);
}

static void test_norms(edcl_ctx *c)
{
    const int rows = 7, n = 1024;
    float *x = rnd((size_t)rows * n, 2.0f), *w = rnd(n, 1.0f),
          *b = rnd(n, 1.0f);
    double *ref = malloc((size_t)rows * n * sizeof(double));
    cl_mem X = up(c, x, (size_t)rows * n * 4), W = up(c, w, n * 4),
           B = up(c, b, n * 4), Y = ocl_alloc(c, (size_t)rows * n * 4, "y");
    float *y;
    int r, i;

    for (r = 0; r < rows; r++) {
        double mean = 0, var = 0;

        for (i = 0; i < n; i++)
            mean += x[r * n + i];
        mean /= n;
        for (i = 0; i < n; i++)
            var += (x[r * n + i] - mean) * (x[r * n + i] - mean);
        var /= n;
        for (i = 0; i < n; i++)
            ref[r * n + i] =
                (x[r * n + i] - mean) / sqrt(var + 1e-6) * w[i] + b[i];
    }
    op_layernorm(c, rows, n, X, n, Y, n, W, B, 1e-6f);
    y = down(c, Y, (size_t)rows * n);
    check("layernorm 7 x 1024", y, ref, (size_t)rows * n, 1e-5);
    free(y);
    for (r = 0; r < rows; r++) {
        double ms = 0;

        for (i = 0; i < n; i++)
            ms += (double)x[r * n + i] * x[r * n + i];
        ms /= n;
        for (i = 0; i < n; i++)
            ref[r * n + i] = w[i] * (x[r * n + i] / sqrt(ms + 1e-5));
    }
    op_rmsnorm(c, rows, n, X, n, Y, n, W, 1e-5f);
    y = down(c, Y, (size_t)rows * n);
    check("rmsnorm 7 x 1024", y, ref, (size_t)rows * n, 1e-5);
    free(y), free(x), free(w), free(b), free(ref);
    clReleaseMemObject(X), clReleaseMemObject(W), clReleaseMemObject(B),
        clReleaseMemObject(Y);
}

static void test_rope(edcl_ctx *c)
{
    const int M = 5, H = 3, hd = 96, E = H * hd, ld = 3 * E;
    float *q = rnd((size_t)M * ld, 1.0f), *cs = rnd((size_t)M * hd, 1.0f);
    double *ref = malloc((size_t)M * ld * sizeof(double));
    cl_mem Q = up(c, q, (size_t)M * ld * 4), CS = up(c, cs, (size_t)M * hd * 4);
    int m, h, i, nh2 = 2 * H;
    size_t gws[3] = {hd / 2, (size_t)nh2, (size_t)M};
    float *y;

    for (m = 0; m < M; m++)
        for (i = 0; i < ld; i++)
            ref[m * ld + i] = q[m * ld + i];
    for (m = 0; m < M; m++)
        for (h = 0; h < nh2; h++)
            for (i = 0; i < hd / 2; i++) {
                const double x1 = q[m * ld + h * hd + i],
                             x2 = q[m * ld + h * hd + i + hd / 2];
                const double co = cs[m * hd + i], si = cs[m * hd + hd / 2 + i];

                ref[m * ld + h * hd + i] = x1 * co - x2 * si;
                ref[m * ld + h * hd + i + hd / 2] = x2 * co + x1 * si;
            }
    ocl_run(c, K_ROPE, 3, gws, NULL, 0, 0, ARG(Q), ARG(ld), ARG(M), ARG(nh2),
            ARG(hd), ARG(CS), 0);
    y = down(c, Q, (size_t)M * ld);
    check("rope su 5 rows, 6 heads of 96", y, ref, (size_t)M * ld, 1e-6);
    free(q), free(cs), free(ref), free(y);
    clReleaseMemObject(Q), clReleaseMemObject(CS);
}

/* Reference attention for one head: queries rows qr (absolute position
 * qpos0 + i), keys rows kr. */
static void ref_attn(const float *q, int ldq, const float *k, const float *v,
                     int ldk, int nq, int nk, int hd, double scale, int causal,
                     int qpos0, double *out, int ldo)
{
    double *s = malloc(nk * sizeof(double));
    int i, j, d;

    for (i = 0; i < nq; i++) {
        double mx = -INFINITY, sum = 0;
        int lim = causal ? qpos0 + i + 1 : nk;

        if (lim > nk)
            lim = nk;
        for (j = 0; j < lim; j++) {
            double a = 0;
            for (d = 0; d < hd; d++)
                a += (double)q[(size_t)i * ldq + d] * k[(size_t)j * ldk + d];
            s[j] = a * scale;
            mx = fmax(mx, s[j]);
        }
        for (j = 0; j < lim; j++)
            sum += (s[j] = exp(s[j] - mx));
        for (d = 0; d < hd; d++) {
            double a = 0;
            for (j = 0; j < lim; j++)
                a += s[j] * v[(size_t)j * ldk + d];
            out[(size_t)i * ldo + d] = a / sum;
        }
    }
    free(s);
}

static void test_attn_vit(edcl_ctx *c)
{
    const int T = 2, N = 70, H = 2, hd = 64, E = H * hd, ld = 3 * E;
    float *qkv = rnd((size_t)T * N * ld, 1.0f);
    double *ref = malloc((size_t)T * N * E * sizeof(double));
    cl_mem Q = up(c, qkv, (size_t)T * N * ld * 4),
           O = ocl_alloc(c, (size_t)T * N * E * 4, "o");
    const float scale = 0.125f;
    const long qbs = N, kbs = N, obs = N;
    const int causal = 0, zero = 0;
    size_t gws[3] = {(size_t)(N + 15) / 16 * 256, H, T}, lws[3] = {256, 1, 1};
    const int kcol = E, vcol = 2 * E;
    float *y;
    int t, h;

    for (t = 0; t < T; t++)
        for (h = 0; h < H; h++) {
            const float *b = qkv + (size_t)t * N * ld;
            ref_attn(b + h * hd, ld, b + E + h * hd, b + 2 * E + h * hd, ld, N,
                     N, hd, scale, 0, 0, ref + (size_t)t * N * E + h * hd, E);
        }
    ocl_run(c, K_ATTN_VIT, 3, gws, lws, 0, 0, ARG(Q), ARG(ld), ARG(qbs), ARG(N),
            ARG(Q), ARG(Q), ARG(ld), ARG(kcol), ARG(vcol), ARG(kbs), ARG(N),
            ARG(O), ARG(E), ARG(obs), ARG(scale), ARG(causal), ARG(zero), 0);
    y = down(c, O, (size_t)T * N * E);
    check("attn_vit 2 tiles x 70, 2 heads", y, ref, (size_t)T * N * E, 1e-5);
    free(qkv), free(ref), free(y);
    clReleaseMemObject(Q), clReleaseMemObject(O);
}

/* Cache contents as the kernels see them (rounded to half with fp16). */
static void kv_round(const edcl_ctx *c, float *p, size_t n)
{
    size_t i;

    if (c->precision == EDCL_PRECISION_FP16)
        for (i = 0; i < n; i++)
            p[i] = half_to_f32(f32_to_half(p[i]));
}

static cl_mem kv_up(edcl_ctx *c, const float *p, size_t n)
{
    if (c->precision == EDCL_PRECISION_FP16) {
        uint16_t *h = malloc(n * 2);
        size_t i;
        cl_mem m;

        for (i = 0; i < n; i++)
            h[i] = f32_to_half(p[i]);
        m = up(c, h, n * 2);
        free(h);
        return m;
    }
    return up(c, p, n * 4);
}

static void test_attn_llm(edcl_ctx *c)
{
    const int H = 2, hd = 96, E = H * hd, ld = 3 * E;
    const int qpos0 = 33, nq = 20, nk = qpos0 + nq;
    float *q = rnd((size_t)nq * ld, 1.0f), *k = rnd((size_t)nk * E, 1.0f),
          *v = rnd((size_t)nk * E, 1.0f);
    double *ref = malloc((size_t)nq * E * sizeof(double));
    const float scale = 1.0f / sqrtf(96.0f);
    const long zl = 0;
    const int causal = 1, zero = 0;
    size_t gws[3] = {(size_t)(nq + 15) / 16 * 256, H, 1}, lws[3] = {256, 1, 1};
    cl_mem Q, K, V, O;
    float *y;
    int h;

    kv_round(c, k, (size_t)nk * E);
    kv_round(c, v, (size_t)nk * E);
    Q = up(c, q, (size_t)nq * ld * 4);
    K = kv_up(c, k, (size_t)nk * E);
    V = kv_up(c, v, (size_t)nk * E);
    O = ocl_alloc(c, (size_t)nq * E * 4, "o");
    for (h = 0; h < H; h++)
        ref_attn(q + h * hd, ld, k + h * hd, v + h * hd, E, nq, nk, hd, scale,
                 1, qpos0, ref + h * hd, E);
    ocl_run(c, K_ATTN_LLM, 3, gws, lws, 0, 0, ARG(Q), ARG(ld), ARG(zl), ARG(nq),
            ARG(K), ARG(V), ARG(E), ARG(zero), ARG(zero), ARG(zl), ARG(nk),
            ARG(O), ARG(E), ARG(zl), ARG(scale), ARG(causal), ARG(qpos0), 0);
    y = down(c, O, (size_t)nq * E);
    check("attn_llm causal 20 q at 33, 2 heads", y, ref, (size_t)nq * E, 1e-5);
    free(q), free(k), free(v), free(ref), free(y);
    clReleaseMemObject(Q), clReleaseMemObject(K), clReleaseMemObject(V),
        clReleaseMemObject(O);
}

static void test_attn_dec(edcl_ctx *c)
{
    const int H = 2, hd = 96, E = H * hd, B = 3, P = 600, S = 5, smax = 8;
    const int nk = P + S, nsplit = (nk + c->dec_chunk - 1) / c->dec_chunk;
    float *q = rnd((size_t)B * E, 1.0f), *kp = rnd((size_t)P * E, 1.0f),
          *vp = rnd((size_t)P * E, 1.0f), *ks = rnd((size_t)B * smax * E, 1.0f),
          *vs = rnd((size_t)B * smax * E, 1.0f);
    double *ref = malloc((size_t)B * E * sizeof(double));
    float *kk = malloc((size_t)nk * E * 4), *vv = malloc((size_t)nk * E * 4);
    const float scale = 1.0f / sqrtf(96.0f);
    cl_mem Q, KP, VP, KS, VS, PART, O;
    float *y;
    int b, h;

    kv_round(c, kp, (size_t)P * E);
    kv_round(c, vp, (size_t)P * E);
    kv_round(c, ks, (size_t)B * smax * E);
    kv_round(c, vs, (size_t)B * smax * E);
    for (b = 0; b < B; b++) {
        memcpy(kk, kp, (size_t)P * E * 4);
        memcpy(vv, vp, (size_t)P * E * 4);
        memcpy(kk + (size_t)P * E, ks + (size_t)b * smax * E,
               (size_t)S * E * 4);
        memcpy(vv + (size_t)P * E, vs + (size_t)b * smax * E,
               (size_t)S * E * 4);
        for (h = 0; h < H; h++)
            ref_attn(q + b * E + h * hd, E, kk + h * hd, vv + h * hd, E, 1, nk,
                     hd, scale, 0, 0, ref + b * E + h * hd, E);
    }
    Q = up(c, q, (size_t)B * E * 4);
    KP = kv_up(c, kp, (size_t)P * E);
    VP = kv_up(c, vp, (size_t)P * E);
    KS = kv_up(c, ks, (size_t)B * smax * E);
    VS = kv_up(c, vs, (size_t)B * smax * E);
    PART = ocl_alloc(c, (size_t)B * H * nsplit * (hd + 2) * 4, "part");
    O = ocl_alloc(c, (size_t)B * E * 4, "o");
    {
        size_t gws[3] = {(size_t)nsplit * 64, H, B}, lws[3] = {64, 1, 1};
        size_t g2[2] = {(size_t)H * 96, B}, l2[2] = {96, 1};

        ocl_run(c, K_ATTN_DEC, 3, gws, lws, 0, 0, ARG(Q), ARG(E), ARG(KP),
                ARG(VP), ARG(P), ARG(KS), ARG(VS), ARG(S), ARG(smax), ARG(E),
                ARG(scale), ARG(PART), ARG(nsplit), 0);
        ocl_run(c, K_ATTN_DEC_REDUCE, 2, g2, l2, 0, 0, ARG(PART), ARG(nsplit),
                ARG(H), ARG(O), ARG(E), 0);
    }
    y = down(c, O, (size_t)B * E);
    check("attn_dec 3 beams, 600 + 5 keys", y, ref, (size_t)B * E, 1e-5);
    free(q), free(kp), free(vp), free(ks), free(vs), free(ref), free(kk),
        free(vv), free(y);
    clReleaseMemObject(Q), clReleaseMemObject(KP), clReleaseMemObject(VP),
        clReleaseMemObject(KS), clReleaseMemObject(VS),
        clReleaseMemObject(PART), clReleaseMemObject(O);
}

/* PyTorch pixel_shuffle (v2, scale 0.5) transcribed literally on a
 * contiguous [w=g][h=g][C] array. */
static void ref_shuffle(const float *x, int g, int C, double *out)
{
    const int g2 = g / 2;
    float *a = malloc((size_t)g * g * C * 4),
          *b2 = malloc((size_t)g * g * C * 4);
    int i, j, k;

    /* view (g, g2, 2C) then permute(1, 0, 2) to (g2, g, 2C). */
    for (i = 0; i < g; i++)
        for (j = 0; j < g2; j++)
            for (k = 0; k < 2 * C; k++)
                a[((size_t)j * g + i) * 2 * C + k] =
                    x[((size_t)i * g2 + j) * 2 * C + k];
    /* view (g2, g2, 4C) then permute(1, 0, 2) (ps v2). */
    for (i = 0; i < g2; i++)
        for (j = 0; j < g2; j++)
            for (k = 0; k < 4 * C; k++)
                b2[((size_t)j * g2 + i) * 4 * C + k] =
                    a[((size_t)i * g2 + j) * 4 * C + k];
    for (i = 0; i < g * g * C; i++)
        out[i] = b2[i];
    free(a), free(b2);
}

static void test_shuffle(edcl_ctx *c)
{
    const int g = 8, C = 6, T = 2, rows = g * g + 1, one = 1;
    float *x = rnd((size_t)T * rows * C, 1.0f);
    double *ref = malloc((size_t)T * g * g * C * sizeof(double));
    cl_mem X = up(c, x, (size_t)T * rows * C * 4),
           Y = ocl_alloc(c, (size_t)T * g * g * C * 4, "y");
    size_t gws[3] = {(size_t)4 * C, (size_t)g * g / 4, T};
    float *y;
    int t;

    for (t = 0; t < T; t++)
        ref_shuffle(x + (size_t)t * rows * C + C, g, C,
                    ref + (size_t)t * g * g * C);
    ocl_run(c, K_PIXEL_SHUFFLE, 3, gws, NULL, 0, 0, ARG(X), ARG(rows), ARG(one),
            ARG(Y), ARG(g), ARG(C), 0);
    y = down(c, Y, (size_t)T * g * g * C);
    check("pixel_shuffle v2 vs torch view/permute", y, ref,
          (size_t)T * g * g * C, 0);
    free(x), free(ref), free(y);
    clReleaseMemObject(X), clReleaseMemObject(Y);
}

static void run_all(edcl_precision prec)
{
    edcl_ctx_options o;
    char err[4096];
    edcl_ctx *c;
    int t;

    edcl_ctx_options_default(&o);
    o.precision = prec;
    o.metamonitor = 0;
    c = edcl_ctx_create(&o, err, sizeof(err));
    if (!c) {
        printf("FAIL context: %s\n", err);
        failures++;
        return;
    }
    printf("device %s [%s], profile %s (%s), KV %s\n", c->device_name,
           c->platform_name, edcl_profile_name(c->profile), c->profile_reason,
           prec == EDCL_PRECISION_FP16 ? "fp16" : "fp32");
    if (prec == EDCL_PRECISION_FP32) {
        for (t = W_F32; t <= W_Q4; t++) {
            test_linear(c, t, 37, 72, 96, 0, 0);
            test_linear(c, t, 300, 520, 1024, 1, 1);
            test_linear(c, t, 130, 144, 256, 2, 0);
            test_linear(c, t, 1, 136, 256, 0, 1);
            test_linear(c, t, 5, 144, 384, 2, 0);
            test_linear(c, t, 3, 37, 256, 0, 0); /* Odd N (lm_head). */
            /* Gate and residual across the cpu profile's BLAS slabs. */
            test_linear(c, t, 40, 1040, 256, 2, 1);
            /* Every decode row count (gemv_q8 has one kernel per M). */
            for (int m = 2; m <= 8; m++)
                test_linear(c, t, m, 75, 384, m % 2, m > 4);
        }
        test_norms(c);
        test_rope(c);
        test_attn_vit(c);
        test_shuffle(c);
    }
    test_attn_llm(c);
    test_attn_dec(c);
    if (c->err.code) {
        printf("FAIL device error: %s\n", c->err.msg);
        failures++;
    }
    edcl_ctx_destroy(c);
}

int main(void)
{
    run_all(EDCL_PRECISION_FP32);
    run_all(EDCL_PRECISION_FP16);
    printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures != 0;
}
