/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Preprocessed image held between edcl_image_read and the chat.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef EDCL_IMAGE_H
#define EDCL_IMAGE_H

#include "edcl.h"

#define EDCL_TILE 448

enum img_kind {
    IMG_TILES = 0, /* RGB / S1: each tile is its own set of 256 tokens. */
    IMG_GROUPS     /* MS: 3-band groups fused after the ViT, 256 tokens. */
};

struct edcl_image {
    int bands, rows, cols; /* Source size (bands used). */
    enum img_kind kind;
    edcl_norm norm;
    edcl_ms_pool pool;
    int ntiles;         /* Tiles (thumbnail included) or band groups. */
    int grid_w, grid_h; /* Dynamic tiling grid (columns, rows). */
    float *pix;         /* ntiles x 3 x 448 x 448. */
    int has_gt;
    double gt[6];
    char *wkt;
};

/* Image tokens the image contributes to the prompt (tiles x 256, or 256). */
int image_token_tiles(const edcl_image *img);

/* MS fusion of G ViT outputs [G][np][dim] into [np][dim] (np = dim = 1024
 * in EarthDial). */
int ms_pool(const float *feat, int G, int np, int dim, edcl_ms_pool pool,
            float *out);

/* Resamplers, exposed for the tests. */
/* Pillow ImagingResample, BICUBIC, 8 bits per channel, one plane. */
void pillow_bicubic_u8(const unsigned char *in, int iw, int ih,
                       unsigned char *out, int ow, int oh);
/* torch F.interpolate bicubic (a = -0.75, align_corners False). */
void torch_bicubic(const float *in, int iw, int ih, float *out, int ow, int oh);
/* torch F.interpolate bilinear (align_corners False). */
void torch_bilinear(const float *in, int iw, int ih, float *out, int ow,
                    int oh);
/* torch bicubic with antialias (torchvision Resize on tensors). */
void torch_bicubic_aa(const float *in, int iw, int ih, float *out, int ow,
                      int oh);

#endif
