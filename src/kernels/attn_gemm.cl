/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Attention as batched matrix products for GPU profiles, one
 *             batch per head (group_id(2)), with the 128 x 128 output
 *             tile, 8 x 8 register block layout of gemm_*:
 *             - attn_qk: S = alpha Q K^T, keys from the float qkv buffer
 *               (ViT) or the key cache (LLM, KV_T);
 *             - attn_softmax: row softmax of S in place, causal mask
 *               (key j visible to query i when j <= q_pos0 + i), columns
 *               from n up to lds zeroed;
 *             - attn_pv: O = P V, V rows from the qkv buffer or the value
 *               cache.
 *             Element (b, i, j) of an operand X lives at
 *             X[xoff + b * xbs + i * ldx + j].
 *
 * SPDX-License-Identifier: Unlicense
 */

#define AG_FMA8(i, a)                                                          \
    c##i##0 = mad((float4)(a), b0, c##i##0);                                   \
    c##i##1 = mad((float4)(a), b1, c##i##1)

/* Four keys or values K[row, col..col+3] as float4. */
#define LD4_f32(p, i) vload4(0, (p) + (i))
#if KV_HALF
#define LD4_kv(p, i) vload_half4(0, (p) + (i))
#else
#define LD4_kv(p, i) vload4(0, (p) + (i))
#endif

inline void ag_store(__global float *C, long base, int ldc, int m, int n,
                     int M, int N, float alpha, float4 lo, float4 hi)
{
    if (m >= M)
        return;
    __global float *r = C + base + (long)m * ldc;
    const float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    for (int j = 0; j < 8; j++)
        if (n + j < N)
            r[n + j] = alpha * v[j];
}

#define AG_BODY(LOADB, LD4)                                                    \
    __local float As[16][132];                                                 \
    __local float Bs[16][132];                                                 \
    const int tx = get_local_id(0), ty = get_local_id(1);                      \
    const int tid = ty * 16 + tx;                                              \
    const int n0 = get_group_id(0) * 128, m0 = get_group_id(1) * 128;          \
    const long bt = get_group_id(2);                                           \
    float4 c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;                     \
    float4 c20 = 0.0f, c21 = 0.0f, c30 = 0.0f, c31 = 0.0f;                     \
    float4 c40 = 0.0f, c41 = 0.0f, c50 = 0.0f, c51 = 0.0f;                     \
    float4 c60 = 0.0f, c61 = 0.0f, c70 = 0.0f, c71 = 0.0f;                     \
    __global const float *Ab = A + aoff + bt * abs;                            \
                                                                               \
    for (int k0 = 0; k0 < K; k0 += 16) {                                       \
        for (int l = 0; l < 2; l++) {                                          \
            const int idx = tid + l * 256;                                     \
            const int r = idx >> 2, kq = (idx & 3) * 4;                        \
            const int gm = m0 + r, gk = k0 + kq;                               \
            float4 v = 0.0f;                                                   \
                                                                               \
            if (gm < M && gk < K)                                              \
                v = vload4(0, Ab + (long)gm * lda + gk);                       \
            As[kq][r] = v.x;                                                   \
            As[kq + 1][r] = v.y;                                               \
            As[kq + 2][r] = v.z;                                               \
            As[kq + 3][r] = v.w;                                               \
        }                                                                      \
        LOADB(LD4)                                                             \
        barrier(CLK_LOCAL_MEM_FENCE);                                          \
        for (int k = 0; k < 16; k++) {                                         \
            const float4 a0 = vload4(0, &As[k][ty * 8]);                       \
            const float4 a1 = vload4(0, &As[k][ty * 8 + 4]);                   \
            const float4 b0 = vload4(0, &Bs[k][tx * 8]);                       \
            const float4 b1 = vload4(0, &Bs[k][tx * 8 + 4]);                   \
                                                                               \
            AG_FMA8(0, a0.x);                                                  \
            AG_FMA8(1, a0.y);                                                  \
            AG_FMA8(2, a0.z);                                                  \
            AG_FMA8(3, a0.w);                                                  \
            AG_FMA8(4, a1.x);                                                  \
            AG_FMA8(5, a1.y);                                                  \
            AG_FMA8(6, a1.z);                                                  \
            AG_FMA8(7, a1.w);                                                  \
        }                                                                      \
        barrier(CLK_LOCAL_MEM_FENCE);                                          \
    }                                                                          \
    {                                                                          \
        const int m = m0 + ty * 8, n = n0 + tx * 8;                            \
        const long cb = coff + bt * cbs;                                       \
                                                                               \
        ag_store(C, cb, ldc, m, n, M, N, alpha, c00, c01);                     \
        ag_store(C, cb, ldc, m + 1, n, M, N, alpha, c10, c11);                 \
        ag_store(C, cb, ldc, m + 2, n, M, N, alpha, c20, c21);                 \
        ag_store(C, cb, ldc, m + 3, n, M, N, alpha, c30, c31);                 \
        ag_store(C, cb, ldc, m + 4, n, M, N, alpha, c40, c41);                 \
        ag_store(C, cb, ldc, m + 5, n, M, N, alpha, c50, c51);                 \
        ag_store(C, cb, ldc, m + 6, n, M, N, alpha, c60, c61);                 \
        ag_store(C, cb, ldc, m + 7, n, M, N, alpha, c70, c71);                 \
    }

/* B [N, K] row-major (keys): Bs[k][n] = B[n, k]. K a multiple of 4. */
#define LOAD_B_NT(LD4)                                                         \
    for (int l = 0; l < 2; l++) {                                              \
        const int idx = tid + l * 256;                                         \
        const int r = idx >> 2, kq = (idx & 3) * 4;                            \
        const int gn = n0 + r, gk = k0 + kq;                                   \
        float4 v = 0.0f;                                                       \
                                                                               \
        if (gn < N && gk < K)                                                  \
            v = LD4(Bb, (long)gn * ldb + gk);                                  \
        Bs[kq][r] = v.x;                                                       \
        Bs[kq + 1][r] = v.y;                                                   \
        Bs[kq + 2][r] = v.z;                                                   \
        Bs[kq + 3][r] = v.w;                                                   \
    }

/* B [K, N] row-major (values): Bs[k][n] = B[k, n]. N a multiple of 4. */
#define LOAD_B_NN(LD4)                                                         \
    for (int l = 0; l < 2; l++) {                                              \
        const int idx = tid + l * 256;                                         \
        const int r = idx >> 5, c = (idx & 31) * 4;                            \
        const int gk = k0 + r, gn = n0 + c;                                    \
        float4 v = 0.0f;                                                       \
                                                                               \
        if (gk < K && gn < N)                                                  \
            v = LD4(Bb, (long)gk * ldb + gn);                                  \
        vstore4(v, 0, &Bs[r][c]);                                              \
    }

#define AG_KERNEL(NAME, BT, LOADB, LD4)                                        \
    __kernel __attribute__((reqd_work_group_size(16, 16, 1))) void NAME(       \
        const int M, const int N, const int K, __global const float *A,        \
        const long aoff, const int lda, const long abs,                        \
        __global const BT *B, const long boff, const int ldb, const long bbs,  \
        __global float *C, const long coff, const int ldc, const long cbs,     \
        const float alpha)                                                     \
    {                                                                          \
        __global const BT *Bb = B + boff + get_group_id(2) * bbs;              \
        AG_BODY(LOADB, LD4)                                                    \
    }

AG_KERNEL(attn_qk_f32, float, LOAD_B_NT, LD4_f32)
AG_KERNEL(attn_qk_kv, KV_T, LOAD_B_NT, LD4_kv)
AG_KERNEL(attn_pv_f32, float, LOAD_B_NN, LD4_f32)
AG_KERNEL(attn_pv_kv, KV_T, LOAD_B_NN, LD4_kv)

/* Softmax of rows of S in place: group (row, head), 256 items. Row i of
 * head h at S[h * hbs + i * lds]; n valid columns (keys), causal limit
 * q_pos0 + i. */
__kernel __attribute__((reqd_work_group_size(256, 1, 1))) void
attn_softmax(__global float *S, const int lds, const long hbs, const int n,
             const int causal, const int q_pos0)
{
    __local float red[256];
    const int lid = get_local_id(0), i = get_group_id(1);
    __global float *r = S + get_group_id(2) * hbs + (long)i * lds;
    const int lim = causal ? min(n, q_pos0 + i + 1) : n;
    float mx = -INFINITY, sum = 0.0f;

    for (int j = lid; j < lim; j += 256)
        mx = fmax(mx, r[j]);
    red[lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s)
            red[lid] = fmax(red[lid], red[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    mx = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = lid; j < lim; j += 256) {
        const float e = exp(r[j] - mx);
        r[j] = e;
        sum += e;
    }
    red[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s)
            red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    sum = red[0];
    {
        const float inv = 1.0f / sum;

        for (int j = lid; j < lds; j += 256)
            r[j] = j < lim ? r[j] * inv : 0.0f;
    }
}
