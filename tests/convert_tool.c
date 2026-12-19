/*
 * MODULE:     libedcl tests
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Run the C converter: convert_tool <hf_dir> <out.edcl> q8|q4|bf16.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdio.h>

#include "edcl.h"

static void prog(void *u, double f, const char *s)
{
    (void)u;
    fprintf(stderr, "\r%s %5.1f %%", s, 100 * f);
}

int main(int argc, char **argv)
{
    char err[1024];
    int w;

    if (argc != 4 || (w = edcl_weights_parse(argv[3])) < 0) {
        fprintf(stderr, "usage: convert_tool <hf_dir> <out.edcl> q8|q4|bf16\n");
        return 2;
    }
    if (edcl_convert(argv[1], argv[2], w, prog, NULL, err, sizeof(err))) {
        fprintf(stderr, "\nconvert: %s\n", err);
        return 1;
    }
    fprintf(stderr, "\n");
    return 0;
}
