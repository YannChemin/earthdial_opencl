/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Boxes in EarthDial answers. The answer is decoded with the
 *             special tokens kept, so "<ref>phrase</ref>" labels survive
 *             (the plain answer text drops them). Recognised forms:
 *             - number lists "[x1, y1, x2, y2]" and "[x1, y1, x2, y2,
 *               theta]" (also nested "[[...], [...]]"), as parse_bboxes of
 *               eval/rs_detection/eval.py, decimals and signs allowed;
 *             - 8-number lists as the corners of a quadrilateral;
 *             - the GeoChat form "{<x1><y1><x2><y2>|<theta>}".
 *             Coordinates are in 0..scale over the whole image (scale 100
 *             by default, the GeoChat convention); oriented boxes rotate
 *             the corners about the centre as get_rotated_box_vertices
 *             (rect_centered @ [[cos, -sin], [sin, cos]], degrees), in the
 *             model's coordinates, before mapping to source pixels, then
 *             through the geotransform to map coordinates and WGS84.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ogr_srs_api.h>

#include "image.h"
#include "tasks.h"
#include "tokenizer.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int parse_number(const char **p, double *v)
{
    char *e;

    while (**p == ' ' || **p == '\t' || **p == '\n')
        (*p)++;
    if (!(isdigit((unsigned char)**p) ||
          ((**p == '-' || **p == '+' || **p == '.') &&
           (isdigit((unsigned char)(*p)[1]) || (*p)[1] == '.'))))
        return 0;
    *v = strtod(*p, &e);
    if (e == *p)
        return 0;
    *p = e;
    return 1;
}

static void corners(edcl_box *b)
{
    if (b->oriented) {
        /* rect_centered @ R with R = [[c, -s], [s, c]]. */
        const double cx = (b->x1 + b->x2) / 2, cy = (b->y1 + b->y2) / 2;
        const double th = b->angle * M_PI / 180.0, c = cos(th), s = sin(th);
        const double rx[4] = {b->x1, b->x2, b->x2, b->x1};
        const double ry[4] = {b->y1, b->y1, b->y2, b->y2};
        int k;

        for (k = 0; k < 4; k++) {
            const double dx = rx[k] - cx, dy = ry[k] - cy;

            b->px[k] = dx * c + dy * s + cx;
            b->py[k] = -dx * s + dy * c + cy;
        }
    }
    else if (!b->px[0] && !b->px[1] && !b->px[2] && !b->px[3] && !b->py[0] &&
             !b->py[1] && !b->py[2] && !b->py[3]) {
        b->px[0] = b->px[3] = b->x1;
        b->px[1] = b->px[2] = b->x2;
        b->py[0] = b->py[1] = b->y1;
        b->py[2] = b->py[3] = b->y2;
    }
}

static int push(edcl_box **v, int *n, int *cap, const edcl_box *b)
{
    if (*n == *cap) {
        *cap = *cap ? *cap * 2 : 8;
        *v = realloc(*v, *cap * sizeof(**v));
    }
    (*v)[(*n)++] = *b;
    return 0;
}

int tasks_parse(const char *text, double scale, edcl_box **boxes)
{
    char label[128] = "";
    edcl_box *v = NULL;
    int n = 0, cap = 0;
    const char *p = text;

    (void)scale;
    while (*p) {
        if (!strncmp(p, "<ref>", 5)) {
            const char *e = strstr(p + 5, "</ref>");
            const char *s = p + 5;
            size_t l;

            if (!e)
                break;
            while (s < e && isspace((unsigned char)*s))
                s++;
            l = e - s;
            while (l && isspace((unsigned char)s[l - 1]))
                l--;
            if (l >= sizeof(label))
                l = sizeof(label) - 1;
            memcpy(label, s, l);
            label[l] = '\0';
            p = e + 6;
            continue;
        }
        if (*p == '[' && p[1] != '[') {
            const char *q = p + 1;
            double x[8];
            int k = 0;

            while (k < 8 && parse_number(&q, &x[k])) {
                k++;
                while (*q == ' ')
                    q++;
                if (*q == ',')
                    q++;
                else
                    break;
            }
            while (*q == ' ')
                q++;
            if (*q == ']' && (k == 4 || k == 5 || k == 8)) {
                edcl_box b;

                memset(&b, 0, sizeof(b));
                snprintf(b.label, sizeof(b.label), "%s", label);
                if (k == 8) {
                    int j;

                    for (j = 0; j < 4; j++) {
                        b.px[j] = x[2 * j];
                        b.py[j] = x[2 * j + 1];
                    }
                    b.x1 = fmin(fmin(x[0], x[2]), fmin(x[4], x[6]));
                    b.x2 = fmax(fmax(x[0], x[2]), fmax(x[4], x[6]));
                    b.y1 = fmin(fmin(x[1], x[3]), fmin(x[5], x[7]));
                    b.y2 = fmax(fmax(x[1], x[3]), fmax(x[5], x[7]));
                }
                else {
                    b.x1 = x[0], b.y1 = x[1], b.x2 = x[2], b.y2 = x[3];
                    b.oriented = k == 5;
                    b.angle = k == 5 ? x[4] : 0.0;
                }
                corners(&b);
                push(&v, &n, &cap, &b);
                p = q + 1;
                continue;
            }
        }
        if (*p == '{' && p[1] == '<') {
            const char *q = p + 1;
            double x[5];
            int k = 0;

            while (k < 4 && *q == '<') {
                q++;
                if (!parse_number(&q, &x[k]) || *q != '>')
                    break;
                q++;
                k++;
            }
            if (k == 4) {
                edcl_box b;

                memset(&b, 0, sizeof(b));
                if (*q == '|' && q[1] == '<') {
                    const char *r = q + 2;

                    if (parse_number(&r, &x[4]) && *r == '>') {
                        b.oriented = 1;
                        b.angle = x[4];
                        q = r + 1;
                    }
                }
                if (*q == '}') {
                    snprintf(b.label, sizeof(b.label), "%s", label);
                    b.x1 = x[0], b.y1 = x[1], b.x2 = x[2], b.y2 = x[3];
                    corners(&b);
                    push(&v, &n, &cap, &b);
                    p = q + 1;
                    continue;
                }
            }
        }
        p++;
    }
    *boxes = v;
    return n;
}

static void georef(edcl_box *b, const edcl_image *img)
{
    OGRSpatialReferenceH src, dst;
    OGRCoordinateTransformationH ct;
    int k;

    if (!img->has_gt)
        return;
    for (k = 0; k < 4; k++) {
        b->mx[k] = img->gt[0] + b->px[k] * img->gt[1] + b->py[k] * img->gt[2];
        b->my[k] = img->gt[3] + b->px[k] * img->gt[4] + b->py[k] * img->gt[5];
    }
    b->georef = 1;
    if (!img->wkt || !img->wkt[0])
        return;
    src = OSRNewSpatialReference(img->wkt);
    dst = OSRNewSpatialReference(NULL);
    if (!src || OSRImportFromEPSG(dst, 4326) != OGRERR_NONE) {
        OSRDestroySpatialReference(src), OSRDestroySpatialReference(dst);
        return;
    }
    OSRSetAxisMappingStrategy(src, OAMS_TRADITIONAL_GIS_ORDER);
    OSRSetAxisMappingStrategy(dst, OAMS_TRADITIONAL_GIS_ORDER);
    ct = OCTNewCoordinateTransformation(src, dst);
    if (ct) {
        double x[4], y[4];

        memcpy(x, b->mx, sizeof(x));
        memcpy(y, b->my, sizeof(y));
        if (OCTTransform(ct, 4, x, y, NULL)) {
            memcpy(b->lon, x, sizeof(x));
            memcpy(b->lat, y, sizeof(y));
        }
        OCTDestroyCoordinateTransformation(ct);
    }
    OSRDestroySpatialReference(src);
    OSRDestroySpatialReference(dst);
}

void tasks_boxes(const edcl_model *m, edcl_image *const *images, int nimages,
                 const int *ids, int n, double scale, edcl_box **boxes,
                 int *nboxes)
{
    char *t = tok_decode(&m->tok, ids, n, 0);
    int i, k;

    if (scale <= 0)
        scale = 100.0;
    *nboxes = tasks_parse(t, scale, boxes);
    free(t);
    for (i = 0; i < *nboxes; i++) {
        edcl_box *b = &(*boxes)[i];
        /* The boxes refer to the last image (the "after" image of a
         * change pair, the only one otherwise). */
        const edcl_image *img = nimages > 0 ? images[nimages - 1] : NULL;

        b->image = nimages > 0 ? nimages - 1 : 0;
        if (!img)
            continue;
        for (k = 0; k < 4; k++) {
            b->px[k] = b->px[k] / scale * img->cols;
            b->py[k] = b->py[k] / scale * img->rows;
        }
        georef(b, img);
    }
}

static void ring(struct sbuf *b, const double *x, const double *y)
{
    int k;

    sb_puts(b, "[[");
    for (k = 0; k <= 4; k++)
        sb_printf(b, "%s[%.10g,%.10g]", k ? "," : "", x[k % 4], y[k % 4]);
    sb_puts(b, "]]");
}

void boxes_json(struct sbuf *b, const edcl_box *x, int n)
{
    int i, k;

    sb_puts(b, "[");
    for (i = 0; i < n; i++) {
        sb_puts(b, i ? ",{\"label\":" : "{\"label\":");
        sb_jstr(b, x[i].label, strlen(x[i].label));
        sb_printf(b,
                  ",\"box\":[%.10g,%.10g,%.10g,%.10g],\"oriented\":%s,"
                  "\"angle\":%.10g,\"image\":%d,\"pixels\":[",
                  x[i].x1, x[i].y1, x[i].x2, x[i].y2,
                  x[i].oriented ? "true" : "false", x[i].angle, x[i].image);
        for (k = 0; k < 4; k++)
            sb_printf(b, "%s[%.10g,%.10g]", k ? "," : "", x[i].px[k],
                      x[i].py[k]);
        sb_puts(b, "]");
        if (x[i].georef) {
            sb_puts(b, ",\"map\":[");
            for (k = 0; k < 4; k++)
                sb_printf(b, "%s[%.10g,%.10g]", k ? "," : "", x[i].mx[k],
                          x[i].my[k]);
            sb_puts(b, "],\"lonlat\":[");
            for (k = 0; k < 4; k++)
                sb_printf(b, "%s[%.10g,%.10g]", k ? "," : "", x[i].lon[k],
                          x[i].lat[k]);
            sb_puts(b, "]");
        }
        sb_puts(b, "}");
    }
    sb_puts(b, "]");
}

char *boxes_geojson(const edcl_box *x, int n)
{
    struct sbuf b;
    int i;

    sb_init(&b);
    sb_puts(&b, "{\"type\":\"FeatureCollection\",\"features\":[");
    for (i = 0; i < n; i++) {
        const int geo = x[i].georef && (x[i].lon[0] || x[i].lat[0]);

        sb_puts(&b, i ? ",{" : "{");
        sb_puts(&b, "\"type\":\"Feature\",\"properties\":{\"label\":");
        sb_jstr(&b, x[i].label, strlen(x[i].label));
        sb_printf(&b,
                  ",\"angle\":%.10g,\"box\":[%.10g,%.10g,%.10g,%.10g],"
                  "\"crs\":\"%s\"},\"geometry\":{\"type\":\"Polygon\","
                  "\"coordinates\":",
                  x[i].angle, x[i].x1, x[i].y1, x[i].x2, x[i].y2,
                  geo ? "EPSG:4326" : "pixel");
        if (geo)
            ring(&b, x[i].lon, x[i].lat);
        else
            ring(&b, x[i].px, x[i].py);
        sb_puts(&b, "}}");
    }
    sb_puts(&b, "]}\n");
    return b.p;
}
