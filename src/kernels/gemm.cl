/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Matrix products Y = X W^T (+ bias) (activation) (+ R) for the
 *             Linear layers, with the weight matrix W [N, K] stored as
 *             float, bfloat16, Q8_0 or Q4_0 (blocks of 32 along K with a
 *             half scale per block):
 *             - gemm_*: 128 x 128 output tile per 16 x 16 work-group, 8 x 8
 *               register block per item, weights dequantised into local
 *               memory per k-tile (the i.sam3.opencl gemm_big layout);
 *             - gemm_cpu_*: one row and four columns per item, no local
 *               memory, for CPU devices;
 *             - gemv_*: few rows (decode), memory-bound, 16 items per
 *               output column.
 *             ACT_SILU_GATE expects the fused gate/up matrix with its rows
 *             interleaved by fours (4 gate rows, then the 4 matching up
 *             rows) and writes N/2 columns silu(gate) * up.
 *
 * SPDX-License-Identifier: Unlicense
 */

/* Four consecutive weights W[n, k..k+3] (k a multiple of 4). */
#define LOADW4_f32(W, S, n, k, K)                                              \
    vload4(0, (__global const float *)(W) + (long)(n) * (K) + (k))
#define LOADW4_bf16(W, S, n, k, K)                                             \
    bf16_to_f4(vload4(0, (__global const ushort *)(W) + (long)(n) * (K) + (k)))
#define LOADW4_q8(W, S, n, k, K)                                               \
    (convert_float4(vload4(0, (__global const char *)(W) + (long)(n) * (K) +   \
                                  (k))) *                                      \
     vload_half((long)(n) * ((K) >> 5) + ((k) >> 5), (S)))
inline float4 loadw4_q4(__global const uchar *W, __global const half *S,
                        long n, int k, int K)
{
    const long blk = n * (K >> 5) + (k >> 5);
    const int p = k & 31;
    const uchar4 b = vload4(0, W + blk * 16 + (p & 15));
    const uchar4 q = p < 16 ? (b & (uchar)15) : (b >> (uchar)4);

    return (convert_float4(q) - 8.0f) * vload_half(blk, S);
}
#define LOADW4_q4(W, S, n, k, K) loadw4_q4((W), (S), (n), (k), (K))

/* Eight consecutive weights (k a multiple of 8). */
#define LOADW8_f32(W, S, n, k, K)                                              \
    vload8(0, (__global const float *)(W) + (long)(n) * (K) + (k))
#define LOADW8_bf16(W, S, n, k, K)                                             \
    as_float8(convert_uint8(vload8(                                            \
                  0, (__global const ushort *)(W) + (long)(n) * (K) + (k)))   \
              << 16)
#define LOADW8_q8(W, S, n, k, K)                                               \
    (convert_float8(vload8(0, (__global const char *)(W) + (long)(n) * (K) +   \
                                  (k))) *                                      \
     vload_half((long)(n) * ((K) >> 5) + ((k) >> 5), (S)))
inline float8 loadw8_q4(__global const uchar *W, __global const half *S,
                        long n, int k, int K)
{
    const long blk = n * (K >> 5) + (k >> 5);
    const int p = k & 31;
    const uchar8 b = vload8(0, W + blk * 16 + (p & 15));
    const uchar8 q = p < 16 ? (b & (uchar)15) : (b >> (uchar)4);

    return (convert_float8(q) - 8.0f) * vload_half(blk, S);
}
#define LOADW8_q4(W, S, n, k, K) loadw8_q4((W), (S), (n), (k), (K))

/* Epilogue of one output element; returns the value to store. */
inline float epi1(float x, __global const float *bias, int n, int act)
{
    if (bias)
        x += bias[n];
    if (act == ACT_GELU)
        x = gelu_erf(x);
    return x;
}

/* Store one row of an 8 x 8 register block (columns n..n+7). */
inline void store_row8(__global float *C, const int ldc,
                       __global const float *R, const int ldr,
                       __global const float *bias, const int m, const int n,
                       const int M, const int N, const int act,
                       const float4 lo, const float4 hi)
{
    float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};

    if (m >= M)
        return;
    if (act == ACT_SILU_GATE) {
        /* n is a multiple of 8 and N of 8: four gate, four up. */
        if (n >= N)
            return;
        for (int j = 0; j < 4; j++) {
            float g = v[j], u = v[j + 4];

            if (bias) {
                g += bias[n + j];
                u += bias[n + j + 4];
            }
            float y = silu(g) * u;
            const long o = (long)m * ldc + (n >> 1) + j;

            if (R)
                y += R[(long)m * ldr + (n >> 1) + j];
            C[o] = y;
        }
        return;
    }
    for (int j = 0; j < 8; j++) {
        float x;

        if (n + j >= N)
            return;
        x = epi1(v[j], bias, n + j, act);
        if (R)
            x += R[(long)m * ldr + n + j];
        C[(long)m * ldc + n + j] = x;
    }
}

#define ROW_FMA(r, s)                                                          \
    c##r##0 = mad((float4)(s), b0, c##r##0);                                   \
    c##r##1 = mad((float4)(s), b1, c##r##1)

#define GEMM_KERNEL(NAME, LOADW4)                                              \
    __kernel __attribute__((reqd_work_group_size(16, 16, 1))) void NAME(       \
        const int M, const int N, const int K, __global const float *A,        \
        const int lda, __global const uchar *W, __global const half *S,        \
        __global const float *bias, __global const float *R, const int ldr,   \
        __global float *C, const int ldc, const int act)                       \
    {                                                                          \
        __local float As[16][132];                                             \
        __local float Bs[16][132];                                             \
        const int tx = get_local_id(0), ty = get_local_id(1);                  \
        const int tid = ty * 16 + tx;                                          \
        const int n0 = get_group_id(0) * 128, m0 = get_group_id(1) * 128;      \
        float4 c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;                 \
        float4 c20 = 0.0f, c21 = 0.0f, c30 = 0.0f, c31 = 0.0f;                 \
        float4 c40 = 0.0f, c41 = 0.0f, c50 = 0.0f, c51 = 0.0f;                 \
        float4 c60 = 0.0f, c61 = 0.0f, c70 = 0.0f, c71 = 0.0f;                 \
                                                                               \
        for (int k0 = 0; k0 < K; k0 += 16) {                                   \
            for (int l = 0; l < 2; l++) {                                      \
                const int idx = tid + l * 256;                                 \
                const int r = idx >> 2, kq = (idx & 3) * 4;                    \
                const int gm = m0 + r, gn = n0 + r, gk = k0 + kq;              \
                float4 v = 0.0f;                                               \
                                                                               \
                if (gm < M && gk < K)                                          \
                    v = vload4(0, A + (long)gm * lda + gk);                    \
                As[kq][r] = v.x;                                               \
                As[kq + 1][r] = v.y;                                           \
                As[kq + 2][r] = v.z;                                           \
                As[kq + 3][r] = v.w;                                           \
                v = 0.0f;                                                      \
                if (gn < N && gk < K)                                          \
                    v = LOADW4(W, S, gn, gk, K);                               \
                Bs[kq][r] = v.x;                                               \
                Bs[kq + 1][r] = v.y;                                           \
                Bs[kq + 2][r] = v.z;                                           \
                Bs[kq + 3][r] = v.w;                                           \
            }                                                                  \
            barrier(CLK_LOCAL_MEM_FENCE);                                      \
            for (int k = 0; k < 16; k++) {                                     \
                const float4 a0 = vload4(0, &As[k][ty * 8]);                   \
                const float4 a1 = vload4(0, &As[k][ty * 8 + 4]);               \
                const float4 b0 = vload4(0, &Bs[k][tx * 8]);                   \
                const float4 b1 = vload4(0, &Bs[k][tx * 8 + 4]);               \
                                                                               \
                ROW_FMA(0, a0.x);                                              \
                ROW_FMA(1, a0.y);                                              \
                ROW_FMA(2, a0.z);                                              \
                ROW_FMA(3, a0.w);                                              \
                ROW_FMA(4, a1.x);                                              \
                ROW_FMA(5, a1.y);                                              \
                ROW_FMA(6, a1.z);                                              \
                ROW_FMA(7, a1.w);                                              \
            }                                                                  \
            barrier(CLK_LOCAL_MEM_FENCE);                                      \
        }                                                                      \
        {                                                                      \
            const int m = m0 + ty * 8, n = n0 + tx * 8;                        \
                                                                               \
            store_row8(C, ldc, R, ldr, bias, m, n, M, N, act, c00, c01);       \
            store_row8(C, ldc, R, ldr, bias, m + 1, n, M, N, act, c10, c11);   \
            store_row8(C, ldc, R, ldr, bias, m + 2, n, M, N, act, c20, c21);   \
            store_row8(C, ldc, R, ldr, bias, m + 3, n, M, N, act, c30, c31);   \
            store_row8(C, ldc, R, ldr, bias, m + 4, n, M, N, act, c40, c41);   \
            store_row8(C, ldc, R, ldr, bias, m + 5, n, M, N, act, c50, c51);   \
            store_row8(C, ldc, R, ldr, bias, m + 6, n, M, N, act, c60, c61);   \
            store_row8(C, ldc, R, ldr, bias, m + 7, n, M, N, act, c70, c71);   \
        }                                                                      \
    }

GEMM_KERNEL(gemm_f32, LOADW4_f32)
GEMM_KERNEL(gemm_bf16, LOADW4_bf16)
GEMM_KERNEL(gemm_q8, LOADW4_q8)
GEMM_KERNEL(gemm_q4, LOADW4_q4)

/* CPU devices: item (n4, m) computes C[m, 4 n4 .. 4 n4 + 3] (8 columns,
 * 4 gate and 4 up, with ACT_SILU_GATE). No local memory; K is walked in
 * fours along the contiguous axis of both operands. */
#define GEMM_CPU_KERNEL(NAME, LOADW4)                                          \
    __kernel void NAME(const int M, const int N, const int K,                  \
                       __global const float *A, const int lda,                 \
                       __global const uchar *W, __global const half *S,        \
                       __global const float *bias, __global const float *R,    \
                       const int ldr, __global float *C, const int ldc,        \
                       const int act)                                          \
    {                                                                          \
        const int m = get_global_id(1);                                        \
        const int w = act == ACT_SILU_GATE ? 8 : 4;                            \
        const int n = get_global_id(0) * w;                                    \
        __global const float *a = A + (long)m * lda;                           \
        float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;             \
        float4 acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;             \
                                                                               \
        if (m >= M || n >= N)                                                  \
            return;                                                            \
        for (int k = 0; k < K; k += 4) {                                       \
            const float4 x = vload4(0, a + k);                                 \
            acc0 = mad(x, LOADW4(W, S, n, k, K), acc0);                        \
            if (n + 1 < N)                                                     \
                acc1 = mad(x, LOADW4(W, S, n + 1, k, K), acc1);                \
            if (n + 2 < N)                                                     \
                acc2 = mad(x, LOADW4(W, S, n + 2, k, K), acc2);                \
            if (n + 3 < N)                                                     \
                acc3 = mad(x, LOADW4(W, S, n + 3, k, K), acc3);                \
            if (w == 8) {                                                      \
                acc4 = mad(x, LOADW4(W, S, n + 4, k, K), acc4);                \
                acc5 = mad(x, LOADW4(W, S, n + 5, k, K), acc5);                \
                acc6 = mad(x, LOADW4(W, S, n + 6, k, K), acc6);                \
                acc7 = mad(x, LOADW4(W, S, n + 7, k, K), acc7);                \
            }                                                                  \
        }                                                                      \
        {                                                                      \
            const float4 lo = (float4)(                                        \
                acc0.x + acc0.y + acc0.z + acc0.w,                             \
                acc1.x + acc1.y + acc1.z + acc1.w,                             \
                acc2.x + acc2.y + acc2.z + acc2.w,                             \
                acc3.x + acc3.y + acc3.z + acc3.w);                            \
            const float4 hi = (float4)(                                        \
                acc4.x + acc4.y + acc4.z + acc4.w,                             \
                acc5.x + acc5.y + acc5.z + acc5.w,                             \
                acc6.x + acc6.y + acc6.z + acc6.w,                             \
                acc7.x + acc7.y + acc7.z + acc7.w);                            \
            if (w == 8)                                                        \
                store_row8(C, ldc, R, ldr, bias, m, n, M, N, act, lo, hi);     \
            else {                                                             \
                const float v[4] = {lo.x, lo.y, lo.z, lo.w};                   \
                for (int j = 0; j < 4 && n + j < N; j++) {                     \
                    float y = epi1(v[j], bias, n + j, act);                    \
                    if (R)                                                     \
                        y += R[(long)m * ldr + n + j];                         \
                    C[(long)m * ldc + n + j] = y;                              \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }

GEMM_CPU_KERNEL(gemm_cpu_f32, LOADW4_f32)
GEMM_CPU_KERNEL(gemm_cpu_bf16, LOADW4_bf16)
GEMM_CPU_KERNEL(gemm_cpu_q8, LOADW4_q8)
GEMM_CPU_KERNEL(gemm_cpu_q4, LOADW4_q4)

/* Decode: M <= GEMV_MMAX rows of X against W. Work-group of 64 items
 * computes 4 output columns, 16 items per column, each item reading 8
 * consecutive weights per step (K a multiple of 128). Plain epilogue
 * (bias, GELU, residual); the SiLU gate runs as silu_gate. */
#define GEMV_MMAX 8
#define GEMV_KERNEL(NAME, LOADW8)                                              \
    __kernel __attribute__((reqd_work_group_size(64, 1, 1))) void NAME(        \
        const int M, const int N, const int K, __global const float *A,        \
        const int lda, __global const uchar *W, __global const half *S,        \
        __global const float *bias, __global const float *R, const int ldr,   \
        __global float *C, const int ldc, const int act)                       \
    {                                                                          \
        __local float red[64][GEMV_MMAX + 1];                                  \
        const int lid = get_local_id(0);                                       \
        const int col = lid >> 4, t = lid & 15;                                \
        const int n = get_group_id(0) * 4 + col;                               \
        float acc[GEMV_MMAX];                                                  \
                                                                               \
        for (int m = 0; m < GEMV_MMAX; m++)                                    \
            acc[m] = 0.0f;                                                     \
        if (n < N) {                                                           \
            for (int k = t * 8; k < K; k += 128) {                             \
                const float8 w = LOADW8(W, S, n, k, K);                        \
                for (int m = 0; m < GEMV_MMAX; m++) {                          \
                    if (m < M) {                                               \
                        const float8 x = vload8(0, A + (long)m * lda + k);     \
                        const float8 p = x * w;                                \
                        acc[m] += (p.s0 + p.s1) + (p.s2 + p.s3) +              \
                                  (p.s4 + p.s5) + (p.s6 + p.s7);               \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
        for (int m = 0; m < GEMV_MMAX; m++)                                    \
            red[lid][m] = acc[m];                                              \
        barrier(CLK_LOCAL_MEM_FENCE);                                          \
        if (t < M && n < N) {                                                  \
            float s = 0.0f;                                                    \
            for (int j = 0; j < 16; j++)                                       \
                s += red[col * 16 + j][t];                                     \
            s = epi1(s, bias, n, act);                                         \
            if (R)                                                             \
                s += R[(long)t * ldr + n];                                     \
            C[(long)t * ldc + n] = s;                                          \
        }                                                                      \
    }

GEMV_KERNEL(gemv_f32, LOADW8_f32)
GEMV_KERNEL(gemv_bf16, LOADW8_bf16)
/* Q8_0 decode: a work-group of 64 lanes computes two columns; each lane
 * reads 4 consecutive weights (one 32-bit word) per step, so a step reads
 * 256 contiguous bytes of each row. Instantiated for each M from 1 to 8:
 * a fixed M keeps the accumulators in few registers, which on GCN and Xe
 * means more resident waves to hide memory latency (2-3x the throughput
 * of a 16-lanes-per-column layout at M = 5). K a multiple of 4. */
#define GEMV_Q8_ROWS 2
#define GEMV_Q8_KERNEL(NAME, MM)                                               \
    __kernel __attribute__((reqd_work_group_size(64, 1, 1))) void NAME(        \
        const int M, const int N, const int K, __global const float *A,        \
        const int lda, __global const uchar *W, __global const half *S,        \
        __global const float *bias, __global const float *R, const int ldr,   \
        __global float *C, const int ldc, const int act)                       \
    {                                                                          \
        __local float red[GEMV_Q8_ROWS * MM][64];                              \
        const int lid = get_local_id(0);                                       \
        const int n0 = get_group_id(0) * GEMV_Q8_ROWS;                         \
        const int nb = K >> 5;                                                 \
        float acc[GEMV_Q8_ROWS][MM];                                           \
                                                                               \
        for (int r = 0; r < GEMV_Q8_ROWS; r++)                                 \
            for (int m = 0; m < MM; m++)                                       \
                acc[r][m] = 0.0f;                                              \
        for (int k = lid * 4; k < K; k += 256) {                               \
            float4 x[MM];                                                      \
                                                                               \
            for (int m = 0; m < MM; m++)                                       \
                x[m] = vload4(0, A + (long)m * lda + k);                       \
            for (int r = 0; r < GEMV_Q8_ROWS; r++) {                           \
                const int n = min(n0 + r, N - 1);                              \
                const float4 w = convert_float4(                               \
                    vload4(0, (__global const char *)W + (long)n * K + k));    \
                const float d = vload_half(k >> 5, S + (long)n * nb);          \
                                                                               \
                for (int m = 0; m < MM; m++)                                   \
                    acc[r][m] = mad(d, dot(w, x[m]), acc[r][m]);               \
            }                                                                  \
        }                                                                      \
        for (int r = 0; r < GEMV_Q8_ROWS; r++)                                 \
            for (int m = 0; m < MM; m++)                                       \
                red[r * MM + m][lid] = acc[r][m];                              \
        barrier(CLK_LOCAL_MEM_FENCE);                                          \
        for (int h = 32; h > 0; h >>= 1) {                                     \
            if (lid < h)                                                       \
                for (int j = 0; j < GEMV_Q8_ROWS * MM; j++)                    \
                    red[j][lid] += red[j][lid + h];                            \
            barrier(CLK_LOCAL_MEM_FENCE);                                      \
        }                                                                      \
        if (lid < GEMV_Q8_ROWS * MM) {                                         \
            const int r = lid / MM, m = lid % MM, n = n0 + r;                  \
                                                                               \
            if (n < N) {                                                       \
                float s = epi1(red[lid][0], bias, n, act);                     \
                                                                               \
                if (R)                                                         \
                    s += R[(long)m * ldr + n];                                 \
                C[(long)m * ldc + n] = s;                                      \
            }                                                                  \
        }                                                                      \
    }

GEMV_Q8_KERNEL(gemv_q8, 1)
GEMV_Q8_KERNEL(gemv_q8_m2, 2)
GEMV_Q8_KERNEL(gemv_q8_m3, 3)
GEMV_Q8_KERNEL(gemv_q8_m4, 4)
GEMV_Q8_KERNEL(gemv_q8_m5, 5)
GEMV_Q8_KERNEL(gemv_q8_m6, 6)
GEMV_Q8_KERNEL(gemv_q8_m7, 7)
GEMV_Q8_KERNEL(gemv_q8_m8, 8)
GEMV_KERNEL(gemv_q4, LOADW8_q4)

/* SiLU gate on the interleaved gate/up output: X [M, N] (N = 2 * Nout)
 * to Y [M, Nout]. */
__kernel void silu_gate(const int M, const int Nout, __global const float *X,
                        const int ldx, __global float *Y, const int ldy)
{
    const int j = get_global_id(0), m = get_global_id(1);

    if (j >= Nout || m >= M)
        return;
    {
        const int b = j >> 2, r = j & 3;
        const float g = X[(long)m * ldx + b * 8 + r];
        const float u = X[(long)m * ldx + b * 8 + 4 + r];

        Y[(long)m * ldy + j] = silu(g) * u;
    }
}
