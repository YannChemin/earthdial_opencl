/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Small JSON reader (DOM) and string builder.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef EDCL_JSON_H
#define EDCL_JSON_H

#include <stddef.h>

enum json_type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };

struct json {
    enum json_type type;
    double num;
    int boolean;
    char *str; /* J_STR (NUL-terminated, may hold NULs: len). */
    size_t len;
    struct json **items; /* J_ARR values, J_OBJ values. */
    char **keys;         /* J_OBJ keys. */
    int n;
};

/* Parse text of length len; NULL on error with a message in err. */
struct json *json_parse(const char *text, size_t len, char *err, size_t errlen);
void json_free(struct json *j);
struct json *json_get(const struct json *obj, const char *key);
/* Dotted path lookup ("llm_config.rope_scaling.type"). */
struct json *json_path(const struct json *obj, const char *path);
double json_num(const struct json *j, double def);
const char *json_str(const struct json *j, const char *def);

/* Growing string. */
struct sbuf {
    char *p;
    size_t len, cap;
};

void sb_init(struct sbuf *b);
void sb_free(struct sbuf *b);
void sb_add(struct sbuf *b, const char *s, size_t n);
void sb_puts(struct sbuf *b, const char *s);
void sb_printf(struct sbuf *b, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));
/* JSON string literal with escapes. */
void sb_jstr(struct sbuf *b, const char *s, size_t n);

#endif
