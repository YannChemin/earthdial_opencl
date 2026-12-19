/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    SentencePiece BPE tokenizer with byte fallback, as the
 *             Hugging Face slow LlamaTokenizer (legacy: false) applies it,
 *             with the added tokens split out first.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef EDCL_TOKENIZER_H
#define EDCL_TOKENIZER_H

#include <stddef.h>

struct json;

struct added_token {
    char *str;
    size_t len;
    int id;
    int lstrip, rstrip, special;
};

struct tokenizer {
    int n; /* Pieces of the SentencePiece model. */
    char **piece;
    int *plen;
    float *score;
    int *type; /* 1 normal, 2 unknown, 3 control, 4 user, 6 byte. */
    int *hash; /* Open addressing over piece ids, size hcap. */
    int hcap;
    int byte_id[256];
    int unk_id, bos_id, eos_id;
    int byte_fallback, add_dummy_prefix, remove_extra_ws;
    struct added_token *added;
    int nadded;
    int vocab; /* Pieces plus added tokens. */
};

int tok_load(struct tokenizer *t, const struct json *root, char *err,
             size_t errlen);
void tok_free(struct tokenizer *t);
/* Encode; returns the count (ids grown with realloc in *ids). */
int tok_encode(const struct tokenizer *t, const char *text, int add_bos,
               int **ids);
/* Decode to a malloc'd string. */
char *tok_decode(const struct tokenizer *t, const int *ids, int n,
                 int skip_special);
/* Id of an exact piece or added token, -1 if none. */
int tok_id(const struct tokenizer *t, const char *s);

#endif
