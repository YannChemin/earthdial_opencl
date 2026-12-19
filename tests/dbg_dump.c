/*
 * MODULE:     libedcl tests
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Run one chat turn with $EDCL_DEBUG_TENSORS=1 and write what
 *             tests/reference.py compares:
 *               dbg_dump <model> <image|none> <question> <outdir>
 *                        [max_new] [beams] [tiling] [max_tiles] [weights]
 *             outdir gets pixels.f32, prompt_ids.txt, tokens.txt,
 *             answer.json, <tensor>.f32 for each recorded tensor and
 *             meta.json with the shapes.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "edcl.h"

static const char *const names[] = {
    "vit.embed",   "vit.layer.0",  "vit.layer.11", "vit.layer.23",
    "vit.out",     "proj.shuffle", "proj.out",     "llm.embeds",
    "llm.layer.0", "llm.layer.15", "llm.layer.31", "llm.logits"};

static int write_file(const char *dir, const char *name, const void *p,
                      size_t n)
{
    char path[4096];
    FILE *f;

    snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (!(f = fopen(path, "wb")) || fwrite(p, 1, n, f) != n)
        return 1;
    return fclose(f) != 0;
}

int main(int argc, char **argv)
{
    edcl_ctx_options co;
    edcl_model_options mo;
    edcl_read_options ro;
    edcl_gen_options go;
    edcl_ctx *ctx;
    edcl_model *m;
    edcl_session *s;
    edcl_image *img = NULL;
    edcl_answer *a;
    char err[2048], path[4096];
    const int *tok;
    int ntok, i, nimg = 0, tiles = 0;
    FILE *meta, *f;

    if (argc < 5) {
        fprintf(stderr, "usage: dbg_dump <model> <image|none> <question> "
                        "<outdir> [max_new] [beams] [tiling] [max_tiles] "
                        "[weights] [norm] [bands]\n");
        return 2;
    }
    setenv("EDCL_DEBUG_TENSORS", "1", 1);
    mkdir(argv[4], 0755);
    edcl_ctx_options_default(&co);
    co.metamonitor = 0;
    edcl_model_options_default(&mo);
    mo.download = 0;
    if (argc > 9)
        mo.weights = edcl_weights_parse(argv[9]);
    edcl_read_options_default(&ro);
    if (argc > 7)
        ro.tiling = strcmp(argv[7], "single") ? EDCL_TILING_DYNAMIC
                                              : EDCL_TILING_SINGLE;
    if (argc > 8)
        ro.max_tiles = atoi(argv[8]);
    if (argc > 10)
        ro.norm = edcl_norm_parse(argv[10]);
    static int bl[64];
    if (argc > 11) {
        char *q = argv[11], *e;

        while (*q && ro.nbands < 64) {
            bl[ro.nbands++] = (int)strtol(q, &e, 10);
            q = *e ? e + 1 : e;
        }
        ro.bands = bl;
    }
    edcl_gen_options_default(&go);
    if (argc > 5)
        go.max_new_tokens = atoi(argv[5]);
    if (argc > 6)
        go.num_beams = atoi(argv[6]);
    if (!(ctx = edcl_ctx_create(&co, err, sizeof(err))) ||
        !(m = edcl_model_load(ctx, argv[1], &mo, err, sizeof(err)))) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    if (strcmp(argv[2], "none")) {
        const float *p;
        int t, b;

        if (edcl_image_read(argv[2], &ro, &img, err, sizeof(err))) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        p = edcl_image_pixels(img, &t, &b);
        write_file(argv[4], "pixels.f32", p, (size_t)t * b * 448 * 448 * 4);
        tiles = edcl_image_prompt_tiles(img);
        nimg = 1;
    }
    {
        char *prompt = edcl_build_prompt(m, NULL, 0, argv[3], &tiles, nimg);
        int n = edcl_tokenize(m, prompt, 1, NULL, 0);
        int *ids = malloc(n * sizeof(int));

        edcl_tokenize(m, prompt, 1, ids, n);
        snprintf(path, sizeof(path), "%s/prompt_ids.txt", argv[4]);
        f = fopen(path, "w");
        for (i = 0; i < n; i++)
            fprintf(f, "%d\n", ids[i]);
        fclose(f);
        free(ids);
        free(prompt);
    }
    s = edcl_session_create(m, err, sizeof(err));
    if (edcl_chat(s, img ? &img : NULL, nimg, argv[3], &go, &a, err,
                  sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    tok = edcl_answer_tokens(a, &ntok);
    snprintf(path, sizeof(path), "%s/tokens.txt", argv[4]);
    f = fopen(path, "w");
    for (i = 0; i < ntok; i++)
        fprintf(f, "%d\n", tok[i]);
    fclose(f);
    write_file(argv[4], "answer.json", edcl_answer_json(a),
               strlen(edcl_answer_json(a)));
    snprintf(path, sizeof(path), "%s/meta.json", argv[4]);
    meta = fopen(path, "w");
    fprintf(meta, "{\"tiles\": %d, \"groups\": %d",
            img ? edcl_image_tiles(img) : 0,
            img && ro.norm != EDCL_NORM_IMAGENET && ro.norm != EDCL_NORM_S1 &&
                    ro.norm != EDCL_NORM_AUTO
                ? 1
                : 0);
    for (i = 0; i < (int)(sizeof(names) / sizeof(*names)); i++) {
        int shape[4], nd;
        long n = edcl_debug_tensor(m, names[i], NULL, 0, shape, &nd);
        float *buf;
        char fn[128];

        if (n <= 0)
            continue;
        buf = malloc(n * sizeof(float));
        edcl_debug_tensor(m, names[i], buf, n, shape, &nd);
        snprintf(fn, sizeof(fn), "%s.f32", names[i]);
        write_file(argv[4], fn, buf, n * sizeof(float));
        fprintf(meta, ", \"%s\": [%d, %d]", names[i], shape[0], shape[1]);
        free(buf);
    }
    fprintf(meta, "}\n");
    fclose(meta);
    printf("%s\n", edcl_answer_text(a));
    edcl_answer_free(a);
    edcl_session_free(s);
    edcl_image_free(img);
    edcl_model_free(m);
    edcl_ctx_destroy(ctx);
    return 0;
}
