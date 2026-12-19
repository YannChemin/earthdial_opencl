/*
 * MODULE:     libedcl tests
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Preprocessing driver for tests/preprocess_test.py:
 *               prep_dump image <in> <out.f32> norm tiling max_tiles uhi
 * [bands] writes ntiles x 3 x 448 x 448 floats and prints "ntiles grid_w
 * grid_h"; prep_dump pool <in.f32> G np dim pool <out.f32> MS fusion of G
 * [np][dim] matrices.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "edcl.h"
#include "image.h"

static int dump(const char *path, const float *p, size_t n)
{
    FILE *f = fopen(path, "wb");

    if (!f || fwrite(p, sizeof(float), n, f) != n)
        return 1;
    return fclose(f) != 0;
}

int main(int argc, char **argv)
{
    char err[1024];

    if (argc >= 8 && !strcmp(argv[1], "image")) {
        edcl_read_options o;
        edcl_image *img;
        int bands[64], nb = 0, t, b;
        const float *p;

        edcl_read_options_default(&o);
        o.norm = edcl_norm_parse(argv[4]);
        o.tiling = strcmp(argv[5], "single") ? EDCL_TILING_DYNAMIC
                                             : EDCL_TILING_SINGLE;
        o.max_tiles = atoi(argv[6]);
        o.uhi_resize = atoi(argv[7]);
        if (argc > 8) {
            char *s = argv[8], *e;

            while (*s && nb < 64) {
                bands[nb++] = (int)strtol(s, &e, 10);
                s = *e ? e + 1 : e;
            }
            o.bands = bands;
            o.nbands = nb;
        }
        if (edcl_image_read(argv[2], &o, &img, err, sizeof(err))) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        p = edcl_image_pixels(img, &t, &b);
        printf("%d %d %d\n", t, img->grid_w, img->grid_h);
        if (dump(argv[3], p, (size_t)t * b * EDCL_TILE * EDCL_TILE))
            return 1;
        edcl_image_free(img);
        return 0;
    }
    if (argc == 8 && !strcmp(argv[1], "pool")) {
        const int G = atoi(argv[3]), np = atoi(argv[4]), dim = atoi(argv[5]);
        const size_t n = (size_t)np * dim;
        float *in = malloc(G * n * sizeof(float)),
              *out = malloc(n * sizeof(float));
        FILE *f = fopen(argv[2], "rb");

        if (!f || fread(in, sizeof(float), G * n, f) != G * n)
            return 1;
        fclose(f);
        if (ms_pool(in, G, np, dim, edcl_ms_pool_parse(argv[6]), out))
            return 1;
        return dump(argv[7], out, n);
    }
    fprintf(stderr, "usage: see the source\n");
    return 2;
}
