/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Attention kernels. Softmax is fused (online, flash style):
 *             the score matrix never reaches global memory.
 *             - attn_vit: non-causal, head dim 64, keys and values in the
 *               fused float qkv buffer, one tile per group_id(2);
 *             - attn_llm: causal, head dim 96, keys and values in the
 *               cache (KV_T), queries at absolute positions q_pos0 + i;
 *             - attn_dec + attn_dec_reduce: one query per beam against a
 *               shared prefix cache plus the beam's own suffix cache,
 *               split over the keys, then combined.
 *
 * SPDX-License-Identifier: Unlicense
 */

#define ABQ 16 /* Queries per work-group. */
#define ABK 32 /* Keys per tile. */

/* Work-group 256 = 16 query rows x 16 items. Group (qb, head, batch). Q rows
 * q0 + i at Q + (batch * qbs + i) * ldq + head * HD; K and V rows j at
 * K + (batch * kbs + j) * ldk + kcol + head * HD (V: vcol); output likewise in O. Causal:
 * key j is visible to query i when j <= q_pos0 + i. */
#define ATTN_KERNEL(NAME, HD, KT, KLOAD)                                       \
    __kernel __attribute__((reqd_work_group_size(256, 1, 1))) void NAME(       \
        __global const float *Q, const int ldq, const long qbs, const int nq,  \
        __global const KT *K, __global const KT *V, const int ldk,             \
        const int kcol, const int vcol, const long kbs, const int nk, __global float *O, const int ldo,        \
        const long obs, const float scale, const int causal,                   \
        const int q_pos0)                                                      \
    {                                                                          \
        __local float Qs[ABQ][HD];                                             \
        __local float Ks[ABK][HD + 1];                                         \
        __local float Vs[ABK][HD];                                             \
        __local float Ss[ABQ][ABK + 1];                                        \
        const int lid = get_local_id(0);                                       \
        const int qi = lid >> 4, t = lid & 15;                                 \
        const int q0 = get_group_id(0) * ABQ;                                  \
        const int h = get_group_id(1);                                         \
        const long b = get_group_id(2);                                        \
        const int qrow = q0 + qi;                                              \
        float acc[HD / 16];                                                    \
        float m_run = -INFINITY, l_run = 0.0f;                                 \
        int kend = nk;                                                         \
                                                                               \
        for (int i = 0; i < HD / 16; i++)                                      \
            acc[i] = 0.0f;                                                     \
        for (int e = lid; e < ABQ * HD; e += 256) {                            \
            const int r = e / HD, d = e % HD;                                  \
            Qs[r][d] = q0 + r < nq                                             \
                           ? Q[(b * qbs + q0 + r) * ldq + h * HD + d] * scale  \
                           : 0.0f;                                             \
        }                                                                      \
        if (causal)                                                            \
            kend = min(nk, q_pos0 + min(q0 + ABQ, nq));                        \
        for (int k0 = 0; k0 < kend; k0 += ABK) {                               \
            barrier(CLK_LOCAL_MEM_FENCE);                                      \
            for (int e = lid; e < ABK * HD; e += 256) {                        \
                const int r = e / HD, d = e % HD;                              \
                const long row = b * kbs + k0 + r;                             \
                float kv = 0.0f, vv = 0.0f;                                    \
                if (k0 + r < nk) {                                             \
                    kv = KLOAD(K, row * ldk + kcol + h * HD + d);                     \
                    vv = KLOAD(V, row * ldk + vcol + h * HD + d);                     \
                }                                                              \
                Ks[r][d] = kv;                                                 \
                Vs[r][d] = vv;                                                 \
            }                                                                  \
            barrier(CLK_LOCAL_MEM_FENCE);                                      \
            for (int jj = 0; jj < 2; jj++) {                                   \
                const int j = t + jj * 16, kj = k0 + j;                        \
                float s = 0.0f;                                                \
                for (int d = 0; d < HD; d++)                                   \
                    s = mad(Qs[qi][d], Ks[j][d], s);                           \
                if (kj >= nk || (causal && kj > q_pos0 + qrow))                \
                    s = -INFINITY;                                             \
                Ss[qi][j] = s;                                                 \
            }                                                                  \
            barrier(CLK_LOCAL_MEM_FENCE);                                      \
            {                                                                  \
                float mx = m_run, corr, sum = 0.0f;                            \
                for (int j = 0; j < ABK; j++)                                  \
                    mx = fmax(mx, Ss[qi][j]);                                  \
                barrier(CLK_LOCAL_MEM_FENCE);                                  \
                for (int jj = 0; jj < 2; jj++) {                               \
                    const int j = t + jj * 16;                                 \
                    const float s = Ss[qi][j];                                 \
                    Ss[qi][j] = s == -INFINITY ? 0.0f : exp(s - mx);           \
                }                                                              \
                barrier(CLK_LOCAL_MEM_FENCE);                                  \
                corr = m_run == -INFINITY ? 0.0f : exp(m_run - mx);            \
                for (int j = 0; j < ABK; j++)                                  \
                    sum += Ss[qi][j];                                          \
                l_run = l_run * corr + sum;                                    \
                m_run = mx;                                                    \
                for (int i = 0; i < HD / 16; i++) {                            \
                    const int d = t + 16 * i;                                  \
                    float a = acc[i] * corr;                                   \
                    for (int j = 0; j < ABK; j++)                              \
                        a = mad(Ss[qi][j], Vs[j][d], a);                       \
                    acc[i] = a;                                                \
                }                                                              \
            }                                                                  \
        }                                                                      \
        if (qrow < nq) {                                                       \
            const float inv = l_run > 0.0f ? 1.0f / l_run : 0.0f;              \
            for (int i = 0; i < HD / 16; i++)                                  \
                O[(b * obs + qrow) * ldo + h * HD + t + 16 * i] =              \
                    acc[i] * inv;                                              \
        }                                                                      \
    }

ATTN_KERNEL(attn_vit, 64, float, F_LOAD)
ATTN_KERNEL(attn_llm, 96, KV_T, KV_LOAD)

/* Decode. Group (split, head, beam), 64 items. Keys 0..P-1 come from the
 * prefix cache (Kp, Vp rows of E), keys P..P+S-1 from the beam's suffix
 * cache (Ks, Vs at rows beam * smax + j). Each split covers DCH keys and
 * writes its max, sum and unnormalised output to part[beam][head][split]
 * (HD + 2 floats). Loads are coalesced: 8 lanes share a key or value
 * row (12 elements each, 192 contiguous bytes in half), 8 rows per step. */
#ifndef DCH
#define DCH 256 /* Set by the host (edcl_ctx.dec_chunk). */
#endif
#define DHD 96

/* Row j of a split: prefix cache or the beam's suffix cache. */
#define DEC_ROW(Pp, Sp, j)                                                     \
    ((j) < P ? (Pp) + (long)(j) * E + h * DHD                                  \
             : (Sp) + ((long)bm * smax + ((j) - P)) * E + h * DHD)

__kernel __attribute__((reqd_work_group_size(64, 1, 1))) void
attn_dec(__global const float *Q, const int ldq, __global const KV_T *Kp,
         __global const KV_T *Vp, const int P, __global const KV_T *Ksf,
         __global const KV_T *Vsf, const int S, const int smax, const int E,
         const float scale, __global float *part, const int nsplit)
{
    __local float ps[8][DCH];
    __local float sc[DCH];
    __local float red[64];
    const int lid = get_local_id(0);
    const int sp = get_group_id(0), h = get_group_id(1), bm = get_group_id(2);
    const int nk = P + S;
    const int j0 = sp * DCH, j1 = min(nk, j0 + DCH);
    float mx = -INFINITY, sum = 0.0f;

    {
        const int sub = lid & 7, slot = lid >> 3, d0 = sub * 12;
        __global const float *q = Q + (long)bm * ldq + h * DHD + d0;
        const float4 q0 = vload4(0, q) * scale, q1 = vload4(1, q) * scale,
                     q2 = vload4(2, q) * scale;

        for (int j = j0 + slot; j < j1; j += 8) {
            __global const KV_T *k = DEC_ROW(Kp, Ksf, j) + d0;

            ps[sub][j - j0] = dot(q0, KV_LOAD4(k, 0)) +
                              dot(q1, KV_LOAD4(k, 4)) +
                              dot(q2, KV_LOAD4(k, 8));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = lid; j < j1 - j0; j += 64) {
        const float s = ((ps[0][j] + ps[1][j]) + (ps[2][j] + ps[3][j])) +
                        ((ps[4][j] + ps[5][j]) + (ps[6][j] + ps[7][j]));

        sc[j] = s;
        mx = fmax(mx, s);
    }
    red[lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s)
            red[lid] = fmax(red[lid], red[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    mx = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = lid; j < j1 - j0; j += 64) {
        const float p = exp(sc[j] - mx);

        sc[j] = p;
        sum += p;
    }
    red[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s)
            red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    sum = red[0];
    {
        const int sub = lid & 7, slot = lid >> 3, d0 = sub * 12;
        float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

        for (int j = j0 + slot; j < j1; j += 8) {
            __global const KV_T *v = DEC_ROW(Vp, Vsf, j) + d0;
            const float p = sc[j - j0];

            a0 = mad(p, KV_LOAD4(v, 0), a0);
            a1 = mad(p, KV_LOAD4(v, 4), a1);
            a2 = mad(p, KV_LOAD4(v, 8), a2);
        }
        /* ps is free again: reuse it for the 8 partial outputs. */
        barrier(CLK_LOCAL_MEM_FENCE);
        vstore4(a0, 0, &ps[slot][d0]);
        vstore4(a1, 0, &ps[slot][d0 + 4]);
        vstore4(a2, 0, &ps[slot][d0 + 8]);
        barrier(CLK_LOCAL_MEM_FENCE);
        {
            __global float *pp =
                part + (((long)bm * get_num_groups(1) + h) * nsplit + sp) *
                           (DHD + 2);

            for (int d = lid; d < DHD; d += 64)
                pp[d] = ((ps[0][d] + ps[1][d]) + (ps[2][d] + ps[3][d])) +
                        ((ps[4][d] + ps[5][d]) + (ps[6][d] + ps[7][d]));
            if (lid == 0) {
                pp[DHD] = mx;
                pp[DHD + 1] = sum;
            }
        }
    }
}

/* Group (head, beam), 96 items: combine the splits into O. */
__kernel void attn_dec_reduce(__global const float *part, const int nsplit,
                              const int nheads, __global float *O,
                              const int ldo)
{
    const int d = get_local_id(0), h = get_group_id(0), bm = get_group_id(1);
    __global const float *pp =
        part + ((long)bm * nheads + h) * nsplit * (DHD + 2);
    float mx = -INFINITY, l = 0.0f, a = 0.0f;

    if (d >= DHD)
        return;
    for (int s = 0; s < nsplit; s++)
        mx = fmax(mx, pp[s * (DHD + 2) + DHD]);
    for (int s = 0; s < nsplit; s++) {
        const float w = exp(pp[s * (DHD + 2) + DHD] - mx);

        l += w * pp[s * (DHD + 2) + DHD + 1];
        a += w * pp[s * (DHD + 2) + d];
    }
    O[(long)bm * ldo + h * DHD + d] = a / l;
}
