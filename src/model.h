/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Internal model structures and forward passes (ViT,
 *             projector, Phi-3 prefill and decode).
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef EDCL_MODEL_H
#define EDCL_MODEL_H

#include "internal.h"
#include "tokenizer.h"

struct vit_layer {
    cl_mem n1w, n1b, n2w, n2b, qkv_b, proj_b, fc1_b, fc2_b;
    struct dmat qkv, proj, fc1, fc2;
};

struct llm_layer {
    cl_mem in_norm, post_norm;
    struct dmat qkv, o, gu, down;
    cl_mem kc, vc; /* Prefix cache [cap][E] (KV_T). */
    cl_mem ks, vs; /* Beam suffix cache [beams][smax][E]. */
};

struct dbg_tensor {
    char name[48];
    int ndim, shape[4];
    float *data;
    long n;
};

struct edcl_model {
    edcl_ctx *c;
    struct wfile f;
    char variant[32];
    edcl_weights weights;

    /* ViT. */
    int image_size, patch, vit_dim, vit_heads, vit_layers, vit_inter;
    float vit_eps;
    int grid, npatch;    /* Patches per side, per tile. */
    int tokens_per_tile; /* After the pixel shuffle. */
    struct dmat patch_w;
    cl_mem patch_b, cls, pos;
    struct vit_layer *vl;
    /* Projector. */
    cl_mem p_ln_w, p_ln_b, p_b1, p_b3;
    struct dmat p_l1, p_l3;

    /* Phi-3. */
    int dim, heads, head_dim, layers, inter, vocab;
    float rms_eps, rope_theta;
    float short_factor[64], long_factor[64];
    int orig_max_pos, max_pos;
    struct llm_layer *ll;
    cl_mem final_norm;
    struct dmat lm_head;
    const uint16_t *embed; /* Host bf16 [vocab][dim] (mmap). */

    /* Generation settings. */
    int img_context_id, img_start_id, img_end_id, end_id, bos_id;
    int max_tiles, use_thumbnail, prefill_chunk;
    char *system_message;
    struct tokenizer tok;

    /* KV state: prefix of npos positions; rope factor set used. */
    int cap, npos, rope_long;
    void *kv_owner; /* Session whose tokens the prefix cache holds. */
    int beams_cap, smax;

    /* Scratch (grown on demand). */
    cl_mem bx, bh, bqkv, bo, bg, btmp, blog, bpart, bcs, bs;
    size_t sx, sh, sqkv, so, sg, stmp, slog, spart, scs, ss;

    /* Debug tensors ($EDCL_DEBUG_TENSORS=1). */
    int debug;
    struct dbg_tensor *dbg;
    int ndbg;
    size_t device_bytes;
};

/* Forward passes; errors in m->c->err. */
/* T tiles of 3 x S x S normalised pixels to features [T * tpt, dim] (host),
 * through ViT, pixel shuffle and mlp1. */
int vit_features(edcl_model *m, const float *pix, int T, float *out);
/* Raw ViT: T tiles to the last hidden state without CLS, [T][np][vit_dim]
 * on the host (MS fusion). */
int vit_hidden(edcl_model *m, const float *pix, int T, float *out);
/* Pixel shuffle and mlp1 of host features [T][np][vit_dim]. */
int project_host(edcl_model *m, const float *feat, int T, float *out);
/* Prefill n embeddings [n][dim] at positions npos.., appending to the
 * prefix cache; logits of the last position into logits (vocab floats,
 * may be NULL). total is the largest position + 1 of the whole call (the
 * RoPE factor set). */
int llm_prefill(edcl_model *m, const float *emb, int n, int total,
                float *logits);
/* One decode step for B beams: tokens at position npos + s (suffix slot
 * s), logits [B][vocab]. */
int llm_decode(edcl_model *m, const int *tokens, int B, int s, float *logits);
/* Prepare suffix caches for B beams of up to smax tokens. */
int llm_beams(edcl_model *m, int B, int smax);
/* Reorder suffix rows 0..s-1 of the beams: new beam i takes old src[i]. */
int llm_reorder(edcl_model *m, const int *src, int B, int s);
/* Append suffix rows 0..n-1 of beam b to the prefix cache. */
int llm_commit(edcl_model *m, int b, int n);
/* Drop prefix positions from keep on. */
void llm_truncate(edcl_model *m, int keep);
void embed_row(const edcl_model *m, int id, float *out);
void dbg_record(edcl_model *m, const char *name, cl_mem b, long off, int rows,
                int cols);

#endif
