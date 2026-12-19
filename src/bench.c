/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Synthetic timings: one ViT tile, a prefill of 512 and 2048
 *             tokens, and 32 decode steps for 1 and 5 beams, on random
 *             inputs. Combined with $EDCL_PROFILE_KERNELS=1 the per-kernel
 *             table follows. Take timings on mains power only.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdio.h>
#include <stdlib.h>

#include "internal.h"
#include "model.h"

static void fill(float *x, size_t n, unsigned *s, float amp)
{
    size_t i;

    for (i = 0; i < n; i++) {
        *s = *s * 1664525u + 1013904223u;
        x[i] = amp * ((float)(*s >> 8) / 16777216.0f - 0.5f);
    }
}

int edcl_bench(edcl_model *m, FILE *out, char *err, size_t errlen)
{
    const int S = m->image_size, D = m->dim, V = m->vocab;
    const int np[2] = {512, 2048};
    unsigned seed = 1;
    float *pix = malloc((size_t)3 * S * S * sizeof(float));
    float *feat = malloc((size_t)m->tokens_per_tile * D * sizeof(float));
    float *emb = malloc((size_t)np[1] * D * sizeof(float));
    float *logits = malloc((size_t)5 * V * sizeof(float));
    int toks[5] = {1, 2, 3, 4, 5}, src[5] = {0, 1, 2, 3, 4};
    int i, b, rc = 0;
    double t;

    if (!pix || !feat || !emb || !logits) {
        rc = err_fmt(err, errlen, EDCL_ENOMEM, "out of memory");
        goto out;
    }
    m->kv_owner = NULL;
    fill(pix, (size_t)3 * S * S, &seed, 4.0f);
    fill(emb, (size_t)np[1] * D, &seed, 0.05f);
    fprintf(out, "device: %s (%s)\n", edcl_ctx_device_name(m->c),
            edcl_profile_name(edcl_ctx_profile(m->c)));
    vit_features(m, pix, 1, feat); /* Warm-up: kernels and buffers. */
    t = now_seconds();
    if (vit_features(m, pix, 1, feat))
        goto dev;
    fprintf(out, "vit+projector, 1 tile:   %8.3f s\n", now_seconds() - t);
    for (i = 0; i < 2; i++) {
        llm_truncate(m, 0);
        t = now_seconds();
        if (llm_prefill(m, emb, np[i], np[i], logits))
            goto dev;
        t = now_seconds() - t;
        fprintf(out, "prefill %4d tokens:      %8.3f s  (%.0f tokens/s)\n",
                np[i], t, np[i] / t);
    }
    for (b = 1; b <= 5; b += 4) {
        if (llm_beams(m, b, 32))
            goto dev;
        t = now_seconds();
        for (i = 0; i < 32; i++) {
            if (b > 1 && llm_reorder(m, src, b, i))
                goto dev;
            if (llm_decode(m, toks, b, i, logits))
                goto dev;
        }
        t = now_seconds() - t;
        fprintf(out, "decode, %d beam%s, 32 steps: %6.3f s  (%.1f steps/s)\n",
                b, b > 1 ? "s" : " ", t, 32 / t);
    }
    llm_truncate(m, 0);
    goto out;
dev:
    rc = m->c->err.code ? m->c->err.code : EDCL_EDEVICE;
    err_fmt(err, errlen, rc, "%s", m->c->err.msg);
out:
    free(pix), free(feat), free(emb), free(logits);
    return rc;
}
