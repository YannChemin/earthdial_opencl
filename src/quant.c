/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Q8_0 and Q4_0 block quantisation. Q8_0: d = max|x| / 127,
 *             q = round(x / d). Q4_0: d = m / -8 with m the element of
 *             largest magnitude, q = clamp(round(x / d) + 8, 0, 15),
 *             byte i of a block holding element i (low nibble) and
 *             element i + 16 (high nibble). The scale is stored as half
 *             and dequantisation uses that rounded value.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>

#include "internal.h"

#include "quant.h"

void quant_q8_row(const float *x, int k, int8_t *q, uint16_t *s)
{
    int b, i;

    for (b = 0; b < k / 32; b++) {
        const float *v = x + 32 * b;
        float amax = 0.0f, d, id;

        for (i = 0; i < 32; i++)
            amax = fmaxf(amax, fabsf(v[i]));
        s[b] = f32_to_half(amax / 127.0f);
        d = half_to_f32(s[b]);
        id = d > 0.0f ? 1.0f / d : 0.0f;
        for (i = 0; i < 32; i++) {
            long r = lroundf(v[i] * id);

            q[32 * b + i] = (int8_t)(r > 127 ? 127 : r < -127 ? -127 : r);
        }
    }
}

void quant_q4_row(const float *x, int k, uint8_t *q, uint16_t *s)
{
    int b, i;

    for (b = 0; b < k / 32; b++) {
        const float *v = x + 32 * b;
        float amax = 0.0f, mx = 0.0f, d, id;

        for (i = 0; i < 32; i++)
            if (fabsf(v[i]) > amax) {
                amax = fabsf(v[i]);
                mx = v[i];
            }
        s[b] = f32_to_half(mx / -8.0f);
        d = half_to_f32(s[b]);
        id = d != 0.0f ? 1.0f / d : 0.0f;
        for (i = 0; i < 16; i++) {
            long a = lroundf(v[i] * id) + 8, c = lroundf(v[i + 16] * id) + 8;

            a = a < 0 ? 0 : a > 15 ? 15 : a;
            c = c < 0 ? 0 : c > 15 ? 15 : c;
            q[16 * b + i] = (uint8_t)(a | (c << 4));
        }
    }
}

void dequant_q8_row(const int8_t *q, const uint16_t *s, int k, float *x)
{
    int i;

    for (i = 0; i < k; i++)
        x[i] = q[i] * half_to_f32(s[i / 32]);
}

void dequant_q4_row(const uint8_t *q, const uint16_t *s, int k, float *x)
{
    int i;

    for (i = 0; i < k; i++) {
        const int b = i / 32, p = i % 32;
        const uint8_t byte = q[16 * b + (p & 15)];
        const int n = p < 16 ? (byte & 15) : (byte >> 4);

        x[i] = (n - 8) * half_to_f32(s[b]);
    }
}
