/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Q8_0 and Q4_0 block quantisation of weight rows (blocks of
 *             32 along K, one half scale per block).
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef EDCL_QUANT_H
#define EDCL_QUANT_H

#include <stdint.h>

/* One row of k floats (k a multiple of 32): q gets k bytes (Q8) or k / 2
 * (Q4), s gets k / 32 half scales. */
void quant_q8_row(const float *x, int k, int8_t *q, uint16_t *s);
void quant_q4_row(const float *x, int k, uint8_t *q, uint16_t *s);
void dequant_q8_row(const int8_t *q, const uint16_t *s, int k, float *x);
void dequant_q4_row(const uint8_t *q, const uint16_t *s, int k, float *x);

#endif
