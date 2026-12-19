/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Shared definitions of the OpenCL kernels. Build options set
 *             KV_HALF (key/value cache stored as half) and CPU_PROFILE.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef KV_HALF
#define KV_HALF 0
#endif

/* Activations applied in GEMM epilogues. */
#define ACT_NONE 0
#define ACT_GELU 1
#define ACT_SILU_GATE 2

/* bfloat16 bits to float. */
inline float bf16_to_f(ushort u)
{
    return as_float(((uint)u) << 16);
}

inline float4 bf16_to_f4(ushort4 u)
{
    return as_float4(convert_uint4(u) << 16);
}

/* Exact (erf) GELU, as torch.nn.GELU(). */
inline float gelu_erf(float x)
{
    return 0.5f * x * (1.0f + erf(x * 0.70710678118654752f));
}

inline float silu(float x)
{
    return x / (1.0f + exp(-x));
}

/* Key/value cache element access. */
#if KV_HALF
#define KV_T half
#define KV_LOAD(p, i) vload_half((i), (p))
#define KV_LOAD4(p, i) vload_half4(0, (p) + (i))
#define KV_STORE(v, p, i) vstore_half_rte((v), (i), (p))
#else
#define KV_T float
#define KV_LOAD(p, i) ((p)[(i)])
#define KV_LOAD4(p, i) vload4(0, (p) + (i))
#define KV_STORE(v, p, i) ((p)[(i)] = (v))
#endif

#define F_LOAD(p, i) ((p)[(i)])
