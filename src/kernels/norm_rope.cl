/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Row normalisations (LayerNorm, RMSNorm), RoPE su rotation,
 *             key/value cache stores, ViT embedding assembly and the
 *             pixel-shuffle gather of the projector.
 *
 * SPDX-License-Identifier: Unlicense
 */

/* Sum of v over the work-group (power-of-two local size up to 256). */
inline float wg_sum(__local float *red, float v)
{
    const int lid = get_local_id(0), n = get_local_size(0);

    red[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = n >> 1; s > 0; s >>= 1) {
        if (lid < s)
            red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    v = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return v;
}

/* One work-group per row: Y = (X - mean) / sqrt(var + eps) * w + b. */
__kernel void layernorm(__global const float *X, const int ldx,
                        __global float *Y, const int ldy,
                        __global const float *w, __global const float *b,
                        const int N, const float eps)
{
    __local float red[256];
    const long r = get_group_id(0);
    const int lid = get_local_id(0), ls = get_local_size(0);
    __global const float *x = X + r * ldx;
    __global float *y = Y + r * ldy;
    float s = 0.0f, mean, var;

    for (int i = lid; i < N; i += ls)
        s += x[i];
    mean = wg_sum(red, s) / N;
    s = 0.0f;
    for (int i = lid; i < N; i += ls) {
        const float d = x[i] - mean;
        s += d * d;
    }
    var = wg_sum(red, s) / N;
    {
        const float inv = rsqrt(var + eps);

        for (int i = lid; i < N; i += ls)
            y[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/* One work-group per row: Y = X / sqrt(mean(X^2) + eps) * w (Phi-3). */
__kernel void rmsnorm(__global const float *X, const int ldx,
                      __global float *Y, const int ldy,
                      __global const float *w, const int N, const float eps)
{
    __local float red[256];
    const long r = get_group_id(0);
    const int lid = get_local_id(0), ls = get_local_size(0);
    __global const float *x = X + r * ldx;
    __global float *y = Y + r * ldy;
    float s = 0.0f;

    for (int i = lid; i < N; i += ls)
        s += x[i] * x[i];
    {
        const float inv = rsqrt(wg_sum(red, s) / N + eps);

        for (int i = lid; i < N; i += ls)
            y[i] = w[i] * (x[i] * inv);
    }
}

/* RoPE su on the q and k parts of a fused qkv row block, in place:
 * item (i, head, m) rotates pair (i, i + half) of one of the 2 * nheads
 * heads (q heads, then k heads, contiguous). cs holds cos then sin per
 * row, [M][2][half], scaling factor already applied. */
__kernel void rope_apply(__global float *qkv, const int ld, const int M,
                         const int nheads2, const int hd,
                         __global const float *cs)
{
    const int i = get_global_id(0), h = get_global_id(1),
              m = get_global_id(2);
    const int half_d = hd >> 1;

    if (i >= half_d || h >= nheads2 || m >= M)
        return;
    {
        __global float *v = qkv + (long)m * ld + h * hd;
        const float c = cs[(long)m * hd + i];
        const float s = cs[(long)m * hd + half_d + i];
        const float x1 = v[i], x2 = v[i + half_d];

        v[i] = x1 * c - x2 * s;
        v[i + half_d] = x2 * c + x1 * s;
    }
}

/* Copy the k and v parts of M qkv rows (width E each, k at E, v at 2E)
 * into cache rows dst0 + m * dstep of Kc and Vc. */
__kernel void kv_store(__global const float *qkv, const int ld, const int M,
                       const int E, __global KV_T *Kc, __global KV_T *Vc,
                       const long dst0, const long dstep)
{
    const int e = get_global_id(0), m = get_global_id(1);

    if (e >= E || m >= M)
        return;
    {
        const long d = (dst0 + m * dstep) * E + e;
        __global const float *row = qkv + (long)m * ld;

        KV_STORE(row[E + e], Kc, d);
        KV_STORE(row[2 * E + e], Vc, d);
    }
}

/* Copy rows of a cache (beam reorder and turn commit). */
__kernel void kv_copy(__global const KV_T *src, const long s0,
                      __global KV_T *dst, const long d0, const int rows,
                      const int E)
{
    const int e = get_global_id(0), r = get_global_id(1);

    if (e >= E || r >= rows)
        return;
    KV_STORE(KV_LOAD(src, (s0 + r) * E + e), dst, (d0 + r) * E + e);
}

/* ViT embeddings of T tiles: X[t][0] = cls + pos[0];
 * X[t][1 + p] = patch[t][p] + pos[1 + p] (patch includes the conv bias). */
__kernel void vit_embed(__global const float *patch, __global const float *cls,
                        __global const float *pos, __global float *X,
                        const int np, const int D)
{
    const int d = get_global_id(0), p = get_global_id(1),
              t = get_global_id(2);

    if (d >= D || p > np)
        return;
    {
        const float v = p == 0 ? cls[d] : patch[((long)t * np + p - 1) * D + d];

        X[((long)t * (np + 1) + p) * D + d] = v + pos[(long)p * D + d];
    }
}

/* Pixel shuffle v2 (scale 0.5) of T tiles of g x g tokens of C channels
 * (CLS dropped: token rows start at 1 when skip_cls):
 * out[t][R * g/2 + Cc][dr * 2C + dc * C + ch] = in[t][(2R + dr) * g + 2Cc + dc][ch].
 */
__kernel void pixel_shuffle(__global const float *in, const int in_rows,
                            const int skip_cls, __global float *out,
                            const int g, const int C)
{
    const int ch2 = get_global_id(0), tok = get_global_id(1),
              t = get_global_id(2);
    const int g2 = g >> 1;

    if (ch2 >= 4 * C || tok >= g2 * g2)
        return;
    {
        const int R = tok / g2, Cc = tok % g2;
        const int dr = ch2 / (2 * C), dc = (ch2 / C) & 1, ch = ch2 % C;
        const long src = (long)t * in_rows + skip_cls +
                         (long)(2 * R + dr) * g + 2 * Cc + dc;

        out[((long)t * g2 * g2 + tok) * 4 * C + ch2] = in[src * C + ch];
    }
}
