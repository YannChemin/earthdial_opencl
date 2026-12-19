/*
 * MODULE:     libedcl tests
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Tokenizer driver for tests/tokenizer_test.py: reads an .edcl
 *             header and, for each line of stdin (a JSON string), prints
 *             the token ids, then the decoded text (skip_special) as a
 *             JSON string.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"
#include "json.h"
#include "tokenizer.h"

int main(int argc, char **argv)
{
    struct edcl_err e = {0, ""};
    struct wfile f;
    struct tokenizer t;
    char err[512], *line = NULL;
    size_t cap = 0;
    ssize_t n;

    if (argc < 2 || wfile_open(&f, argv[1], &e)) {
        fprintf(stderr, "usage: tok_dump file.edcl < lines (%s)\n", e.msg);
        return 2;
    }
    if (tok_load(&t, f.root, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    while ((n = getline(&line, &cap, stdin)) > 0) {
        struct json *j = json_parse(line, n, err, sizeof(err));
        int *ids = NULL, k, cnt;
        char *dec;
        struct sbuf b;

        if (!j || j->type != J_STR) {
            fprintf(stderr, "bad line: %s\n", err);
            return 1;
        }
        cnt = tok_encode(&t, j->str, 1, &ids);
        for (k = 0; k < cnt; k++)
            printf("%s%d", k ? " " : "", ids[k]);
        printf("\n");
        dec = tok_decode(&t, ids, cnt, 1);
        sb_init(&b);
        sb_jstr(&b, dec, strlen(dec));
        printf("%s\n", b.p);
        fflush(stdout);
        sb_free(&b);
        free(dec);
        free(ids);
        json_free(j);
    }
    free(line);
    tok_free(&t);
    wfile_close(&f);
    return 0;
}
