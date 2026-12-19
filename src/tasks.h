/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Boxes in answers: parsing, pixel and map coordinates, JSON.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef EDCL_TASKS_H
#define EDCL_TASKS_H

#include "edcl.h"
#include "json.h"
#include "model.h"

/* Boxes of generated ids (decoded with the special tokens kept). */
void tasks_boxes(const edcl_model *m, edcl_image *const *images, int nimages,
                 const int *ids, int n, double scale, edcl_box **boxes,
                 int *nboxes);
/* Parse boxes from text (exposed for the tests). */
int tasks_parse(const char *text, double scale, edcl_box **boxes);
void boxes_json(struct sbuf *b, const edcl_box *x, int n);
char *boxes_geojson(const edcl_box *x, int n);

#endif
