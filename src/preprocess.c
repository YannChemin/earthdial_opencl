/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Image input and preprocessing, transcribed from EarthDial
 *             (train/dataset.py and the eval scripts):
 *             - RGB (imagenet): 8-bit RGB, dynamic_preprocess (closest grid,
 *               Pillow bicubic resize, row-major crops, thumbnail) or one
 *               448 resize, then /255 and the ImageNet mean and std;
 *             - MS (s2_l2a, s2_norm, l8_norm, rgbm_norm, tree_norm): per-band
 *               normalisation in float32, PyTorch bicubic (a = -0.75) to 448,
 *               3-band groups with the last padded by its last band; the
 *               UHI variant resizes bilinearly before normalising;
 *             - S1: 8-bit image as RGB, /255, S1 mean and std, antialiased
 *               bicubic (torchvision Resize on a tensor), one tile.
 *             The Pillow resampler is that of Pillow 12 (horizontal pass
 *             first; Pillow 13 may run the vertical pass first), which is
 *             what EarthDial ran with.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gdal.h>

#include "image.h"
#include "internal.h"

#include "grid_order.h"

#define S EDCL_TILE

static const float IMAGENET_MEAN[3] = {0.485f, 0.456f, 0.406f};
static const float IMAGENET_STD[3] = {0.229f, 0.224f, 0.225f};
static const float S2_MEAN[12] = {756.4f,  889.6f,  1151.7f, 1307.6f,
                                  1637.6f, 2212.6f, 2442.0f, 2538.9f,
                                  2602.9f, 2666.8f, 2388.8f, 1821.5f};
static const float S2_STD[12] = {1111.4f, 1159.1f, 1188.1f, 1375.2f,
                                 1376.6f, 1358.6f, 1418.4f, 1476.4f,
                                 1439.9f, 1582.1f, 1460.7f, 1352.2f};
static const float L8_MEAN[8] = {
    (float)1685.9217528110576, (float)2576.6100969824315,
    (float)3412.410682967383,  (float)4061.91785557694,
    (float)4908.372486703946,  (float)4252.256712562256,
    (float)4252.256712562256,  (float)4252.256712562256};
static const float L8_STD[8] = {
    (float)359.7262632109024, (float)418.76947482788194,
    (float)568.2571089787482, (float)626.040956183579,
    (float)978.8922439362542, (float)866.6750990367983,
    (float)866.6750990367983, (float)866.6750990367983};
static const float S1_MEAN = -20.26f, S1_STD = 5.91f;

static const char *const norm_names[] = {"auto",      "imagenet", "s2_l2a",
                                         "s2_norm",   "l8_norm",  "rgbm_norm",
                                         "tree_norm", "s1"};

int edcl_norm_parse(const char *s)
{
    int i;

    for (i = 0; s && i < (int)(sizeof(norm_names) / sizeof(*norm_names)); i++)
        if (!strcmp(s, norm_names[i]))
            return i;
    return -1;
}

const char *edcl_norm_name(edcl_norm n)
{
    return (unsigned)n < sizeof(norm_names) / sizeof(*norm_names)
               ? norm_names[n]
               : "?";
}

int edcl_ms_pool_parse(const char *s)
{
    static const char *const names[] = {"bilinear", "average", "sum", "max"};
    int i;

    for (i = 0; s && i < 4; i++)
        if (!strcmp(s, names[i]))
            return i;
    return -1;
}

void edcl_read_options_default(edcl_read_options *o)
{
    memset(o, 0, sizeof(*o));
    o->norm = EDCL_NORM_AUTO;
    o->stretch = EDCL_STRETCH_AUTO;
    o->stretch_lo = 2;
    o->stretch_hi = 98;
    o->tiling = EDCL_TILING_DYNAMIC;
    o->max_tiles = 6;
    o->pool = EDCL_MS_BILINEAR;
}

/* ------------------------------------------------------------------------
 * Pillow resampling (Resample.c of Pillow 12). */

#define PRECISION_BITS (32 - 8 - 2)

static double bicubic_filter(double x)
{
    const double a = -0.5;

    if (x < 0.0)
        x = -x;
    if (x < 1.0)
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0)
        return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

/* precompute_coeffs with box (0, inSize), then normalize_coeffs_8bpc. */
static int pillow_coeffs(int in_size, int out_size, int **boundsp,
                         int32_t **kkp)
{
    const float in0 = 0.0f, in1 = (float)in_size;
    double scale, filterscale, support, ss;
    int ksize, xx, x;
    double *kk;
    int32_t *ik;
    int *bounds;

    filterscale = scale = (double)(in1 - in0) / out_size;
    if (filterscale < 1.0)
        filterscale = 1.0;
    support = 2.0 * filterscale;
    ksize = (int)ceil(support) * 2 + 1;
    kk = malloc((size_t)out_size * ksize * sizeof(double));
    bounds = malloc((size_t)out_size * 2 * sizeof(int));
    ss = 1.0 / filterscale;
    for (xx = 0; xx < out_size; xx++) {
        const double center = in0 + (xx + 0.5) * scale;
        double ww = 0.0, *k = &kk[(size_t)xx * ksize];
        int xmin = (int)(center - support + 0.5), xmax;

        if (xmin < 0)
            xmin = 0;
        xmax = (int)(center + support + 0.5);
        if (xmax > in_size)
            xmax = in_size;
        xmax -= xmin;
        for (x = 0; x < xmax; x++) {
            const double w = bicubic_filter((x + xmin - center + 0.5) * ss);

            k[x] = w;
            ww += w;
        }
        for (x = 0; x < xmax; x++)
            if (ww != 0.0)
                k[x] /= ww;
        for (; x < ksize; x++)
            k[x] = 0;
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    ik = malloc((size_t)out_size * ksize * sizeof(int32_t));
    for (x = 0; x < out_size * ksize; x++)
        ik[x] = kk[x] < 0 ? (int)(-0.5 + kk[x] * (1 << PRECISION_BITS))
                          : (int)(0.5 + kk[x] * (1 << PRECISION_BITS));
    free(kk);
    *boundsp = bounds;
    *kkp = ik;
    return ksize;
}

static inline unsigned char clip8(int in)
{
    const int v = in >> PRECISION_BITS;

    return v < 0 ? 0 : v > 255 ? 255 : (unsigned char)v;
}

void pillow_bicubic_u8(const unsigned char *in, int iw, int ih,
                       unsigned char *out, int ow, int oh)
{
    const int need_h = ow != iw, need_v = oh != ih;
    int *bh = NULL, *bv = NULL, kh = 0, kv = 0, yfirst = 0, ylast = ih;
    int32_t *kkh = NULL, *kkv = NULL;
    const unsigned char *src = in;
    unsigned char *tmp = NULL;
    int sw = iw;

    if (!need_h && !need_v) {
        memcpy(out, in, (size_t)iw * ih);
        return;
    }
    if (need_v)
        kv = pillow_coeffs(ih, oh, &bv, &kkv);
    if (need_h) {
        int x, y, i;

        if (need_v) {
            yfirst = bv[0];
            ylast = bv[oh * 2 - 2] + bv[oh * 2 - 1];
            for (i = 0; i < oh; i++)
                bv[i * 2] -= yfirst;
        }
        kh = pillow_coeffs(iw, ow, &bh, &kkh);
        tmp = need_v ? malloc((size_t)ow * (ylast - yfirst)) : out;
        for (y = 0; y < ylast - yfirst; y++) {
            const unsigned char *line = in + (size_t)(y + yfirst) * iw;

            for (x = 0; x < ow; x++) {
                const int xmin = bh[x * 2], xmax = bh[x * 2 + 1];
                const int32_t *k = &kkh[(size_t)x * kh];
                int ss0 = 1 << (PRECISION_BITS - 1);

                for (i = 0; i < xmax; i++)
                    ss0 += line[xmin + i] * k[i];
                tmp[(size_t)y * ow + x] = clip8(ss0);
            }
        }
        src = tmp;
        sw = ow;
    }
    if (need_v) {
        int x, y, i;

        for (y = 0; y < oh; y++) {
            const int ymin = bv[y * 2], ymax = bv[y * 2 + 1];
            const int32_t *k = &kkv[(size_t)y * kv];

            for (x = 0; x < sw; x++) {
                int ss0 = 1 << (PRECISION_BITS - 1);

                for (i = 0; i < ymax; i++)
                    ss0 += src[(size_t)(ymin + i) * sw + x] * k[i];
                out[(size_t)y * sw + x] = clip8(ss0);
            }
        }
        if (src != in)
            free(tmp);
    }
    free(bh), free(bv), free(kkh), free(kkv);
}

/* ------------------------------------------------------------------------
 * PyTorch interpolation (aten UpSample.h, float opmath). */

static inline float cubic1(float x, float a)
{
    return ((a + 2) * x - (a + 3)) * x * x + 1;
}

static inline float cubic2(float x, float a)
{
    return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
}

/* Per output index: 4 clamped source indices and weights. */
static void cubic_table(int in, int out, int *idx, float *w)
{
    const float scale = (float)in / (float)out, a = -0.75f;
    int i, k;

    for (i = 0; i < out; i++) {
        const float real = scale * (i + 0.5f) - 0.5f;
        const float fl = floorf(real);
        const float t = real - fl;
        const int i0 = (int)fl;

        w[4 * i + 0] = cubic2(t + 1.0f, a);
        w[4 * i + 1] = cubic1(t, a);
        w[4 * i + 2] = cubic1(1.0f - t, a);
        w[4 * i + 3] = cubic2(1.0f - t + 1.0f, a);
        for (k = 0; k < 4; k++) {
            int s = i0 - 1 + k;

            idx[4 * i + k] = s < 0 ? 0 : s > in - 1 ? in - 1 : s;
        }
    }
}

void torch_bicubic(const float *in, int iw, int ih, float *out, int ow, int oh)
{
    int *ix, *iy;
    float *wx, *wy;
    int x, y;

    if (iw == ow && ih == oh) {
        memcpy(out, in, (size_t)iw * ih * sizeof(float));
        return;
    }
    ix = malloc(4 * ow * sizeof(int));
    iy = malloc(4 * oh * sizeof(int));
    wx = malloc(4 * ow * sizeof(float));
    wy = malloc(4 * oh * sizeof(float));
    cubic_table(iw, ow, ix, wx);
    cubic_table(ih, oh, iy, wy);
#pragma omp parallel for private(x)
    for (y = 0; y < oh; y++)
        for (x = 0; x < ow; x++) {
            float acc = 0.0f;
            int j, k;

            for (j = 0; j < 4; j++) {
                const float *row = in + (size_t)iy[4 * y + j] * iw;
                float r = 0.0f;

                for (k = 0; k < 4; k++)
                    r += row[ix[4 * x + k]] * wx[4 * x + k];
                acc += r * wy[4 * y + j];
            }
            out[(size_t)y * ow + x] = acc;
        }
    free(ix), free(iy), free(wx), free(wy);
}

static void linear_table(int in, int out, int *i0, int *i1, float *l0,
                         float *l1)
{
    const float scale = (float)in / (float)out;
    int i;

    for (i = 0; i < out; i++) {
        float src = scale * (i + 0.5f) - 0.5f;
        int a;

        if (src < 0)
            src = 0;
        a = (int)src;
        i0[i] = a;
        i1[i] = a + (a < in - 1 ? 1 : 0);
        l1[i] = src - a;
        l0[i] = 1.0f - l1[i];
    }
}

void torch_bilinear(const float *in, int iw, int ih, float *out, int ow, int oh)
{
    int *x0 = malloc(ow * sizeof(int)), *x1 = malloc(ow * sizeof(int));
    int *y0 = malloc(oh * sizeof(int)), *y1 = malloc(oh * sizeof(int));
    float *wx0 = malloc(ow * sizeof(float)), *wx1 = malloc(ow * sizeof(float));
    float *wy0 = malloc(oh * sizeof(float)), *wy1 = malloc(oh * sizeof(float));
    int x, y;

    linear_table(iw, ow, x0, x1, wx0, wx1);
    linear_table(ih, oh, y0, y1, wy0, wy1);
#pragma omp parallel for private(x)
    for (y = 0; y < oh; y++) {
        const float *r0 = in + (size_t)y0[y] * iw,
                    *r1 = in + (size_t)y1[y] * iw;

        for (x = 0; x < ow; x++)
            out[(size_t)y * ow + x] =
                wy0[y] * (wx0[x] * r0[x0[x]] + wx1[x] * r0[x1[x]]) +
                wy1[y] * (wx0[x] * r1[x0[x]] + wx1[x] * r1[x1[x]]);
    }
    free(x0), free(x1), free(y0), free(y1);
    free(wx0), free(wx1), free(wy0), free(wy1);
}

/* aten _upsample_bicubic2d_aa weights (Pillow's algorithm in float). */
static int aa_table(int in, int out, int **boundsp, float **wp)
{
    const float scale = (float)in / (float)out;
    const float support = scale >= 1.0f ? 2.0f * scale : 2.0f;
    const float invscale = scale >= 1.0f ? 1.0f / scale : 1.0f;
    const int ksize = (int)ceilf(support) * 2 + 1;
    int *b = malloc(2 * out * sizeof(int));
    float *w = calloc((size_t)out * ksize, sizeof(float));
    int i, j;

    for (i = 0; i < out; i++) {
        const float center = scale * (i + 0.5f);
        long xmin = (long)(center - support + 0.5f), xmax;
        float total = 0.0f;

        if (xmin < 0)
            xmin = 0;
        xmax = (long)(center + support + 0.5f);
        if (xmax > in)
            xmax = in;
        xmax -= xmin;
        for (j = 0; j < xmax; j++) {
            const float v = (float)bicubic_filter(
                (double)((j + xmin - center + 0.5f) * invscale));

            w[(size_t)i * ksize + j] = v;
            total += v;
        }
        for (j = 0; j < xmax && total != 0.0f; j++)
            w[(size_t)i * ksize + j] /= total;
        b[2 * i] = (int)xmin;
        b[2 * i + 1] = (int)xmax;
    }
    *boundsp = b;
    *wp = w;
    return ksize;
}

void torch_bicubic_aa(const float *in, int iw, int ih, float *out, int ow,
                      int oh)
{
    int *bx, *by, kx, ky, x, y;
    float *wx, *wy, *tmp;

    if (iw == ow && ih == oh) {
        memcpy(out, in, (size_t)iw * ih * sizeof(float));
        return;
    }
    kx = aa_table(iw, ow, &bx, &wx);
    ky = aa_table(ih, oh, &by, &wy);
    tmp = malloc((size_t)ow * ih * sizeof(float));
    /* Horizontal (contiguous dimension) first, then vertical. */
    for (y = 0; y < ih; y++)
        for (x = 0; x < ow; x++) {
            const float *row = in + (size_t)y * iw + bx[2 * x];
            float acc = 0.0f;
            int j;

            if (iw == ow) {
                acc = in[(size_t)y * iw + x];
            }
            else
                for (j = 0; j < bx[2 * x + 1]; j++)
                    acc += row[j] * wx[(size_t)x * kx + j];
            tmp[(size_t)y * ow + x] = acc;
        }
    for (y = 0; y < oh; y++)
        for (x = 0; x < ow; x++) {
            float acc = 0.0f;
            int j;

            if (ih == oh)
                acc = tmp[(size_t)y * ow + x];
            else
                for (j = 0; j < by[2 * y + 1]; j++)
                    acc += tmp[(size_t)(by[2 * y] + j) * ow + x] *
                           wy[(size_t)y * ky + j];
            out[(size_t)y * ow + x] = acc;
        }
    free(tmp), free(bx), free(by), free(wx), free(wy);
}

/* ------------------------------------------------------------------------
 * Conversion to 8 bits. */

static int cmp_float(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;

    return (x > y) - (x < y);
}

/* Value at percentile p (0-100) of the valid samples, linear between ranks
 * (numpy's default), over at most about 4 M samples taken with a stride. */
static float percentile(const float *v, size_t n, const unsigned char *valid,
                        double p, float *sorted, size_t *ns)
{
    size_t step = n / 4000000 + 1, i, m = 0;

    if (*ns == 0) {
        for (i = 0; i < n; i += step)
            if (!valid || valid[i])
                sorted[m++] = v[i];
        qsort(sorted, m, sizeof(float), cmp_float);
        *ns = m;
    }
    m = *ns;
    if (!m)
        return 0.0f;
    {
        const double r = p / 100.0 * (m - 1);
        const size_t lo = (size_t)floor(r), hi = lo + 1 < m ? lo + 1 : lo;

        return (float)(sorted[lo] + (r - lo) * (sorted[hi] - sorted[lo]));
    }
}

static int to_u8(float **planes, int nb, size_t n, const unsigned char *valid,
                 int is_byte, const edcl_read_options *o, unsigned char **u8,
                 char *err, size_t errlen)
{
    edcl_stretch st = o->stretch;
    float *tmp = NULL;
    int b;

    if (st == EDCL_STRETCH_AUTO)
        st = is_byte ? EDCL_STRETCH_NONE : EDCL_STRETCH_PERCENT;
    if (st == EDCL_STRETCH_PERCENT &&
        !(o->stretch_lo >= 0 && o->stretch_lo < o->stretch_hi &&
          o->stretch_hi <= 100))
        return err_fmt(err, errlen, EDCL_EINVAL,
                       "stretch percentiles %g,%g out of order or range",
                       o->stretch_lo, o->stretch_hi);
    if (st == EDCL_STRETCH_PERCENT || st == EDCL_STRETCH_MINMAX)
        tmp = malloc((n < 4000000 ? n : 4000001) * sizeof(float) + 16);
    for (b = 0; b < nb; b++) {
        const float *p = planes[b];
        float lo = 0.0f, hi = 255.0f, scale;
        size_t i, ns = 0;

        u8[b] = malloc(n);
        if (st == EDCL_STRETCH_PERCENT) {
            lo = percentile(p, n, valid, o->stretch_lo, tmp, &ns);
            hi = percentile(p, n, valid, o->stretch_hi, tmp, &ns);
        }
        else if (st == EDCL_STRETCH_MINMAX) {
            lo = percentile(p, n, valid, 0, tmp, &ns);
            hi = percentile(p, n, valid, 100, tmp, &ns);
        }
        scale = hi > lo ? 255.0f / (hi - lo) : 0.0f;
        for (i = 0; i < n; i++) {
            float v = st == EDCL_STRETCH_NONE ? p[i] : (p[i] - lo) * scale;

            if (valid && !valid[i])
                v = 0.0f;
            v = floorf(v + 0.5f);
            u8[b][i] = v < 0 ? 0 : v > 255 ? 255 : (unsigned char)v;
        }
    }
    free(tmp);
    return 0;
}

/* ------------------------------------------------------------------------
 * Pipelines. */

static void norm_tile(const unsigned char *const *u8, float *dst,
                      const float *mean, const float *std)
{
    int c;
    size_t i;

    for (c = 0; c < 3; c++)
        for (i = 0; i < (size_t)S * S; i++) {
            const float x = (float)u8[c][i] / 255.0f;

            dst[(size_t)c * S * S + i] = (x - mean[c]) / std[c];
        }
}

/* find_closest_aspect_ratio of dynamic_preprocess. */
static void closest_grid(int w, int h, int max_tiles, int *gi, int *gj)
{
    const double ar = (double)w / h;
    const double area = (double)w * h;
    const int n = grid_count[max_tiles - 1];
    double best = INFINITY;
    int k;

    *gi = *gj = 1;
    for (k = 0; k < n; k++) {
        const int i = grid_order[max_tiles - 1][k][0];
        const int j = grid_order[max_tiles - 1][k][1];
        const double diff = fabs(ar - (double)i / j);

        if (diff < best) {
            best = diff;
            *gi = i;
            *gj = j;
        }
        else if (diff == best && area > 0.5 * S * S * i * j) {
            *gi = i;
            *gj = j;
        }
    }
}

static int rgb_tiles(edcl_image *img, unsigned char **u8, int w, int h,
                     const edcl_read_options *o, char *err, size_t errlen)
{
    unsigned char *res[3] = {NULL, NULL, NULL}, *tile[3];
    int gi = 1, gj = 1, c, t, nt;

    if (o->tiling == EDCL_TILING_DYNAMIC) {
        if (o->max_tiles < 1 || o->max_tiles > 12)
            return err_fmt(err, errlen, EDCL_EINVAL, "max_tiles %d out of 1-12",
                           o->max_tiles);
        closest_grid(w, h, o->max_tiles, &gi, &gj);
    }
    nt = gi * gj + (gi * gj > 1);
    img->grid_w = gi;
    img->grid_h = gj;
    img->ntiles = nt;
    img->pix = malloc((size_t)nt * 3 * S * S * sizeof(float));
    if (!img->pix)
        return err_fmt(err, errlen, EDCL_ENOMEM, "out of memory");
    for (c = 0; c < 3; c++) {
        res[c] = malloc((size_t)gi * S * gj * S);
        pillow_bicubic_u8(u8[c], w, h, res[c], gi * S, gj * S);
        tile[c] = malloc((size_t)S * S);
    }
    for (t = 0; t < gi * gj; t++) {
        const int x0 = (t % gi) * S, y0 = (t / gi) * S;

        for (c = 0; c < 3; c++) {
            int y;

            for (y = 0; y < S; y++)
                memcpy(tile[c] + (size_t)y * S,
                       res[c] + (size_t)(y0 + y) * gi * S + x0, S);
        }
        norm_tile((const unsigned char *const *)tile,
                  img->pix + (size_t)t * 3 * S * S, IMAGENET_MEAN,
                  IMAGENET_STD);
    }
    if (nt > 1) {
        for (c = 0; c < 3; c++)
            pillow_bicubic_u8(u8[c], w, h, tile[c], S, S);
        norm_tile((const unsigned char *const *)tile,
                  img->pix + (size_t)(nt - 1) * 3 * S * S, IMAGENET_MEAN,
                  IMAGENET_STD);
    }
    for (c = 0; c < 3; c++)
        free(res[c]), free(tile[c]);
    return 0;
}

static int s1_tile(edcl_image *img, unsigned char **u8, int w, int h, char *err,
                   size_t errlen)
{
    float *f = malloc((size_t)w * h * sizeof(float));
    int c;
    size_t i;

    img->ntiles = 1;
    img->grid_w = img->grid_h = 1;
    img->pix = malloc((size_t)3 * S * S * sizeof(float));
    if (!f || !img->pix) {
        free(f);
        return err_fmt(err, errlen, EDCL_ENOMEM, "out of memory");
    }
    for (c = 0; c < 3; c++) {
        for (i = 0; i < (size_t)w * h; i++)
            f[i] = ((float)u8[c][i] / 255.0f - S1_MEAN) / S1_STD;
        torch_bicubic_aa(f, w, h, img->pix + (size_t)c * S * S, S, S);
    }
    free(f);
    return 0;
}

static int ms_groups(edcl_image *img, float **planes, int nb, int w, int h,
                     const edcl_read_options *o, char *err, size_t errlen)
{
    const float *mean = NULL, *std = NULL;
    float m0 = 0.0f, s0 = 1.0f;
    float *buf, *rs = NULL;
    int need = 0, b, G;

    switch (img->norm) {
    case EDCL_NORM_S2_L2A:
        mean = S2_MEAN, std = S2_STD, need = 12;
        break;
    case EDCL_NORM_L8_NORM:
        mean = L8_MEAN, std = L8_STD, need = 8;
        break;
    case EDCL_NORM_RGBM_NORM:
    case EDCL_NORM_TREE_NORM:
        s0 = 255.0f, need = 4;
        break;
    default:
        break;
    }
    if (need && nb != need)
        return err_fmt(err, errlen, EDCL_EINVAL,
                       "normalisation %s needs %d bands, the input has %d "
                       "(select them with bands)",
                       edcl_norm_name(img->norm), need, nb);
    G = (nb + 2) / 3;
    img->ntiles = G;
    img->grid_w = img->grid_h = 1;
    img->pix = malloc((size_t)G * 3 * S * S * sizeof(float));
    buf =
        malloc((o->uhi_resize ? (size_t)S * S : (size_t)w * h) * sizeof(float));
    if (o->uhi_resize && (w != S || h != S))
        rs = malloc((size_t)S * S * sizeof(float));
    if (!img->pix || !buf || (o->uhi_resize && w * h != S * S && !rs)) {
        free(buf), free(rs);
        return err_fmt(err, errlen, EDCL_ENOMEM, "out of memory");
    }
    for (b = 0; b < nb; b++) {
        const float m = mean ? mean[b] : m0, sd = std ? std[b] : s0;
        float *dst = img->pix + (size_t)b * S * S;
        const float *src = planes[b];
        int iw = w, ih = h;
        size_t i;

        if (rs) {
            torch_bilinear(planes[b], w, h, rs, S, S);
            src = rs;
            iw = ih = S;
        }
        for (i = 0; i < (size_t)iw * ih; i++)
            buf[i] = (src[i] - m) / sd;
        torch_bicubic(buf, iw, ih, dst, S, S);
    }
    /* Pad the last group with copies of its last band. */
    for (b = nb; b < 3 * G; b++)
        memcpy(img->pix + (size_t)b * S * S,
               img->pix + (size_t)(nb - 1) * S * S,
               (size_t)S * S * sizeof(float));
    free(buf), free(rs);
    return 0;
}

int ms_pool(const float *feat, int G, int np, int dim, edcl_ms_pool pool,
            float *out)
{
    const size_t n = (size_t)np * dim;
    size_t i;
    int g;

    if (pool != EDCL_MS_BILINEAR) {
        for (i = 0; i < n; i++) {
            float a = feat[i];

            for (g = 1; g < G; g++) {
                const float v = feat[(size_t)g * n + i];

                a = pool == EDCL_MS_MAX ? (v > a ? v : a) : a + v;
            }
            out[i] = pool == EDCL_MS_AVERAGE ? a / G : a;
        }
        return 0;
    }
    if (G == 1) {
        memcpy(out, feat, n * sizeof(float));
        return 0;
    }
    {
        /* bilinear_interpolate_and_concat: a rows x cols grid of
         * resized matrices (height = tokens, width = channels). */
        const int rows = (int)ceil(sqrt((double)G));
        const int cols = (G + rows - 1) / rows;
        int hs[64], ws[64], r, c, y;

        if (rows > 64 || cols > 64)
            return -1;
        for (r = 0; r < rows; r++)
            hs[r] = np / rows + (r < np - (np / rows) * rows);
        for (c = 0; c < cols; c++)
            ws[c] = dim / cols + (c < dim - (dim / cols) * cols);
        memset(out, 0, n * sizeof(float));
        for (g = 0; g < G; g++) {
            const int gr = g / cols, gc = g % cols;
            int y0 = 0, x0 = 0, k;
            float *tmp = malloc((size_t)hs[gr] * ws[gc] * sizeof(float));

            for (k = 0; k < gr; k++)
                y0 += hs[k];
            for (k = 0; k < gc; k++)
                x0 += ws[k];
            torch_bilinear(feat + (size_t)g * n, dim, np, tmp, ws[gc], hs[gr]);
            for (y = 0; y < hs[gr]; y++)
                memcpy(out + (size_t)(y0 + y) * dim + x0,
                       tmp + (size_t)y * ws[gc], ws[gc] * sizeof(float));
            free(tmp);
        }
    }
    return 0;
}

int image_token_tiles(const edcl_image *img)
{
    return img->kind == IMG_GROUPS ? 1 : img->ntiles;
}

/* Common path from float planes (and their validity) to the tiles. */
static int build(edcl_image *img, float **planes, int nb, int w, int h,
                 const unsigned char *valid, int is_byte,
                 const edcl_read_options *o, char *err, size_t errlen)
{
    edcl_norm norm = o->norm;
    int rc = 0, b;

    if (norm == EDCL_NORM_AUTO) {
        if (nb == 1 || nb == 3)
            norm = EDCL_NORM_IMAGENET;
        else
            return err_fmt(err, errlen, EDCL_EINVAL,
                           "%d bands: choose a normalisation (s2_l2a, "
                           "s2_norm, l8_norm, rgbm_norm, tree_norm, s1) or "
                           "select 3 bands for the RGB model",
                           nb);
    }
    img->norm = norm;
    img->pool = o->pool;
    img->bands = nb;
    img->rows = h;
    img->cols = w;
    if (norm == EDCL_NORM_IMAGENET || norm == EDCL_NORM_S1) {
        unsigned char *u8[3] = {NULL, NULL, NULL};

        if (nb != 1 && nb != 3)
            return err_fmt(err, errlen, EDCL_EINVAL,
                           "normalisation %s takes 1 or 3 bands, the input "
                           "has %d (select them with bands)",
                           edcl_norm_name(norm), nb);
        rc = to_u8(planes, nb, (size_t)w * h, valid, is_byte, o, u8, err,
                   errlen);
        if (rc)
            return rc;
        if (nb == 1) /* PIL convert('RGB') of an L image. */
            u8[1] = u8[2] = u8[0];
        img->kind = IMG_TILES;
        rc = norm == EDCL_NORM_S1 ? s1_tile(img, u8, w, h, err, errlen)
                                  : rgb_tiles(img, u8, w, h, o, err, errlen);
        for (b = 0; b < nb; b++)
            free(u8[b]);
        return rc;
    }
    img->kind = IMG_GROUPS;
    return ms_groups(img, planes, nb, w, h, o, err, errlen);
}

/* ------------------------------------------------------------------------
 * Entry points. */

int edcl_image_from_array(const void *data, int bands, int rows, int cols,
                          edcl_layout layout, edcl_dtype dtype,
                          const edcl_read_options *o, edcl_image **out,
                          char *err, size_t errlen)
{
    edcl_read_options def;
    const size_t n = (size_t)rows * cols;
    float **planes;
    edcl_image *img;
    int b, nb, rc;

    *out = NULL;
    if (!o) {
        edcl_read_options_default(&def);
        o = &def;
    }
    if (!data || bands < 1 || rows < 1 || cols < 1)
        return err_fmt(err, errlen, EDCL_EINVAL, "empty image");
    nb = o->bands ? o->nbands : bands;
    planes = calloc(nb, sizeof(float *));
    for (b = 0; b < nb; b++) {
        const int sb = o->bands ? o->bands[b] - 1 : b;
        size_t i;

        if (sb < 0 || sb >= bands) {
            while (b--)
                free(planes[b]);
            free(planes);
            return err_fmt(err, errlen, EDCL_EINVAL, "band %d out of 1-%d",
                           sb + 1, bands);
        }
        planes[b] = malloc(n * sizeof(float));
        for (i = 0; i < n; i++) {
            const size_t k =
                layout == EDCL_LAYOUT_BSQ ? (size_t)sb * n + i : i * bands + sb;

            switch (dtype) {
            case EDCL_DTYPE_U8:
                planes[b][i] = ((const uint8_t *)data)[k];
                break;
            case EDCL_DTYPE_U16:
                planes[b][i] = ((const uint16_t *)data)[k];
                break;
            case EDCL_DTYPE_I16:
                planes[b][i] = ((const int16_t *)data)[k];
                break;
            default:
                planes[b][i] = ((const float *)data)[k];
            }
        }
    }
    img = calloc(1, sizeof(*img));
    rc = build(img, planes, nb, cols, rows, NULL, dtype == EDCL_DTYPE_U8, o,
               err, errlen);
    for (b = 0; b < nb; b++)
        free(planes[b]);
    free(planes);
    if (rc) {
        edcl_image_free(img);
        return rc;
    }
    *out = img;
    return 0;
}

int edcl_image_read(const char *path, const edcl_read_options *o,
                    edcl_image **out, char *err, size_t errlen)
{
    edcl_read_options def;
    GDALDatasetH ds;
    int total, nb, w, h, b, rc = 0, is_byte = 1, sel[3], *bl;
    float **planes;
    unsigned char *valid = NULL;
    edcl_image *img;
    size_t n;

    *out = NULL;
    if (!o) {
        edcl_read_options_default(&def);
        o = &def;
    }
    GDALAllRegister();
    CPLPushErrorHandler(CPLQuietErrorHandler);
    ds = GDALOpen(path, GA_ReadOnly);
    CPLPopErrorHandler();
    if (!ds)
        return err_fmt(err, errlen, EDCL_EIO, "%s: cannot open (%s)", path,
                       CPLGetLastErrorMsg());
    total = GDALGetRasterCount(ds);
    w = GDALGetRasterXSize(ds);
    h = GDALGetRasterYSize(ds);
    n = (size_t)w * h;
    nb = o->bands ? o->nbands : total;
    bl = (int *)o->bands;
    /* An RGBA or palette image as PIL convert('RGB') would see it. */
    if (!o->bands && total == 4 &&
        (o->norm == EDCL_NORM_AUTO || o->norm == EDCL_NORM_IMAGENET ||
         o->norm == EDCL_NORM_S1) &&
        GDALGetRasterColorInterpretation(GDALGetRasterBand(ds, 4)) ==
            GCI_AlphaBand) {
        sel[0] = 1, sel[1] = 2, sel[2] = 3;
        bl = sel;
        nb = 3;
    }
    if (nb < 1) {
        GDALClose(ds);
        return err_fmt(err, errlen, EDCL_EINVAL, "%s: no bands", path);
    }
    for (b = 0; b < nb; b++)
        if (bl && (bl[b] < 1 || bl[b] > total)) {
            GDALClose(ds);
            return err_fmt(err, errlen, EDCL_EINVAL, "%s: band %d out of 1-%d",
                           path, bl[b], total);
        }
    {
        GDALRasterBandH b1 = GDALGetRasterBand(ds, bl ? bl[0] : 1);
        GDALColorTableH ct = GDALGetRasterColorTable(b1);

        if (nb == 1 && ct &&
            GDALGetRasterColorInterpretation(b1) == GCI_PaletteIndex) {
            /* Expand a palette to RGB. */
            unsigned char *idx = malloc(n);
            int c;

            planes = calloc(3, sizeof(float *));
            if (GDALRasterIO(b1, GF_Read, 0, 0, w, h, idx, w, h, GDT_Byte, 0,
                             0) != CE_None) {
                free(idx), free(planes);
                GDALClose(ds);
                return err_fmt(err, errlen, EDCL_EIO, "%s: read failed", path);
            }
            for (c = 0; c < 3; c++) {
                size_t i;

                planes[c] = malloc(n * sizeof(float));
                for (i = 0; i < n; i++) {
                    const GDALColorEntry *e = GDALGetColorEntry(ct, idx[i]);
                    const short v = e ? (c == 0   ? e->c1
                                         : c == 1 ? e->c2
                                                  : e->c3)
                                      : 0;

                    planes[c][i] = v;
                }
            }
            free(idx);
            nb = 3;
            goto have_planes;
        }
    }
    planes = calloc(nb, sizeof(float *));
    for (b = 0; b < nb; b++) {
        GDALRasterBandH band = GDALGetRasterBand(ds, bl ? bl[b] : b + 1);
        int has_nd = 0;
        const double nd = GDALGetRasterNoDataValue(band, &has_nd);

        if (GDALGetRasterDataType(band) != GDT_Byte)
            is_byte = 0;
        planes[b] = malloc(n * sizeof(float));
        if (!planes[b] || GDALRasterIO(band, GF_Read, 0, 0, w, h, planes[b], w,
                                       h, GDT_Float32, 0, 0) != CE_None) {
            rc = err_fmt(err, errlen, EDCL_EIO, "%s: read of band %d failed",
                         path, bl ? bl[b] : b + 1);
            nb = b + 1;
            goto done;
        }
        if (has_nd) {
            size_t i;

            if (!valid) {
                valid = malloc(n);
                memset(valid, 1, n);
            }
            for (i = 0; i < n; i++)
                if (planes[b][i] == (float)nd || isnan(planes[b][i]))
                    valid[i] = 0;
        }
    }
have_planes:
    img = calloc(1, sizeof(*img));
    {
        edcl_read_options oo = *o;

        oo.bands = NULL; /* Already selected. */
        rc = build(img, planes, nb, w, h, valid, is_byte, &oo, err, errlen);
    }
    if (!rc) {
        const char *wkt = GDALGetProjectionRef(ds);

        if (GDALGetGeoTransform(ds, img->gt) == CE_None) {
            img->has_gt = 1;
            img->wkt = strdup(wkt ? wkt : "");
        }
        *out = img;
    }
    else
        edcl_image_free(img);
done:
    for (b = 0; b < nb; b++)
        free(planes[b]);
    free(planes);
    free(valid);
    GDALClose(ds);
    return rc;
}

void edcl_image_free(edcl_image *img)
{
    if (!img)
        return;
    free(img->pix);
    free(img->wkt);
    free(img);
}

int edcl_image_size(const edcl_image *img, int *bands, int *rows, int *cols)
{
    if (!img)
        return EDCL_EINVAL;
    if (bands)
        *bands = img->bands;
    if (rows)
        *rows = img->rows;
    if (cols)
        *cols = img->cols;
    return 0;
}

int edcl_image_tiles(const edcl_image *img) { return img ? img->ntiles : 0; }

int edcl_image_prompt_tiles(const edcl_image *img)
{
    return img ? image_token_tiles(img) : 0;
}

int edcl_image_geotransform(const edcl_image *img, double gt[6])
{
    if (!img || !img->has_gt)
        return EDCL_EINVAL;
    memcpy(gt, img->gt, 6 * sizeof(double));
    return 0;
}

const char *edcl_image_wkt(const edcl_image *img)
{
    return img && img->has_gt ? img->wkt : NULL;
}

const float *edcl_image_pixels(const edcl_image *img, int *tiles, int *bands)
{
    if (!img)
        return NULL;
    if (tiles)
        *tiles = img->ntiles;
    if (bands)
        *bands = 3;
    return img->pix;
}
