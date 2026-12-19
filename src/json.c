/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Small JSON reader (DOM, UTF-8, \u escapes with surrogate
 *             pairs) and string builder.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

struct parser {
    const char *s, *end;
    char *err;
    size_t errlen;
    int depth;
};

static void perr(struct parser *p, const char *msg)
{
    if (p->err && p->errlen && !p->err[0])
        snprintf(p->err, p->errlen, "JSON: %s at byte %ld", msg,
                 (long)(p->end - p->s));
}

static void ws(struct parser *p)
{
    while (p->s < p->end &&
           (*p->s == ' ' || *p->s == '\t' || *p->s == '\n' || *p->s == '\r'))
        p->s++;
}

static struct json *node(enum json_type t)
{
    struct json *j = calloc(1, sizeof(*j));

    if (j)
        j->type = t;
    return j;
}

static void put_utf8(struct sbuf *b, unsigned cp)
{
    char u[4];
    size_t n;

    if (cp < 0x80) {
        u[0] = (char)cp;
        n = 1;
    }
    else if (cp < 0x800) {
        u[0] = (char)(0xc0 | (cp >> 6));
        u[1] = (char)(0x80 | (cp & 0x3f));
        n = 2;
    }
    else if (cp < 0x10000) {
        u[0] = (char)(0xe0 | (cp >> 12));
        u[1] = (char)(0x80 | ((cp >> 6) & 0x3f));
        u[2] = (char)(0x80 | (cp & 0x3f));
        n = 3;
    }
    else {
        u[0] = (char)(0xf0 | (cp >> 18));
        u[1] = (char)(0x80 | ((cp >> 12) & 0x3f));
        u[2] = (char)(0x80 | ((cp >> 6) & 0x3f));
        u[3] = (char)(0x80 | (cp & 0x3f));
        n = 4;
    }
    sb_add(b, u, n);
}

static int hex4(struct parser *p, unsigned *v)
{
    int i;

    *v = 0;
    if (p->end - p->s < 4)
        return 0;
    for (i = 0; i < 4; i++) {
        char c = *p->s++;

        *v <<= 4;
        if (c >= '0' && c <= '9')
            *v |= c - '0';
        else if (c >= 'a' && c <= 'f')
            *v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F')
            *v |= c - 'A' + 10;
        else
            return 0;
    }
    return 1;
}

static int pstring(struct parser *p, char **out, size_t *len)
{
    struct sbuf b;

    sb_init(&b);
    p->s++; /* Opening quote. */
    while (p->s < p->end && *p->s != '"') {
        char c = *p->s++;

        if (c != '\\') {
            sb_add(&b, &c, 1);
            continue;
        }
        if (p->s >= p->end)
            break;
        c = *p->s++;
        switch (c) {
        case 'n':
            sb_add(&b, "\n", 1);
            break;
        case 't':
            sb_add(&b, "\t", 1);
            break;
        case 'r':
            sb_add(&b, "\r", 1);
            break;
        case 'b':
            sb_add(&b, "\b", 1);
            break;
        case 'f':
            sb_add(&b, "\f", 1);
            break;
        case 'u': {
            unsigned v, lo;

            if (!hex4(p, &v)) {
                sb_free(&b);
                perr(p, "bad \\u escape");
                return 0;
            }
            if (v >= 0xd800 && v < 0xdc00 && p->end - p->s >= 6 &&
                p->s[0] == '\\' && p->s[1] == 'u') {
                p->s += 2;
                if (hex4(p, &lo) && lo >= 0xdc00 && lo < 0xe000)
                    v = 0x10000 + ((v - 0xd800) << 10) + (lo - 0xdc00);
            }
            put_utf8(&b, v);
            break;
        }
        default:
            sb_add(&b, &c, 1);
        }
    }
    if (p->s >= p->end) {
        sb_free(&b);
        perr(p, "unterminated string");
        return 0;
    }
    p->s++;
    if (!b.p)
        sb_add(&b, "", 0);
    *out = b.p;
    *len = b.len;
    return 1;
}

static struct json *pvalue(struct parser *p);

static int push(struct json *j, struct json *v, char *key)
{
    if ((j->n & (j->n - 1)) == 0) {
        int cap = j->n ? j->n * 2 : 4;
        void *a = realloc(j->items, cap * sizeof(*j->items));

        if (!a)
            return 0;
        j->items = a;
        if (j->type == J_OBJ) {
            a = realloc(j->keys, cap * sizeof(*j->keys));
            if (!a)
                return 0;
            j->keys = a;
        }
    }
    j->items[j->n] = v;
    if (j->type == J_OBJ)
        j->keys[j->n] = key;
    j->n++;
    return 1;
}

static struct json *pcontainer(struct parser *p, int obj)
{
    struct json *j = node(obj ? J_OBJ : J_ARR);
    const char close = obj ? '}' : ']';

    if (!j || ++p->depth > 200) {
        free(j);
        perr(p, "nesting too deep");
        return NULL;
    }
    p->s++;
    ws(p);
    if (p->s < p->end && *p->s == close) {
        p->s++;
        p->depth--;
        return j;
    }
    for (;;) {
        char *key = NULL;
        size_t kl;
        struct json *v;

        ws(p);
        if (obj) {
            if (p->s >= p->end || *p->s != '"' || !pstring(p, &key, &kl)) {
                perr(p, "expected a key");
                json_free(j);
                return NULL;
            }
            ws(p);
            if (p->s >= p->end || *p->s != ':') {
                free(key);
                perr(p, "expected ':'");
                json_free(j);
                return NULL;
            }
            p->s++;
        }
        v = pvalue(p);
        if (!v || !push(j, v, key)) {
            free(key);
            json_free(v);
            json_free(j);
            return NULL;
        }
        ws(p);
        if (p->s < p->end && *p->s == ',') {
            p->s++;
            continue;
        }
        if (p->s < p->end && *p->s == close) {
            p->s++;
            break;
        }
        perr(p, "expected ',' or a closing bracket");
        json_free(j);
        return NULL;
    }
    p->depth--;
    return j;
}

static struct json *pvalue(struct parser *p)
{
    struct json *j;

    ws(p);
    if (p->s >= p->end) {
        perr(p, "unexpected end");
        return NULL;
    }
    switch (*p->s) {
    case '{':
        return pcontainer(p, 1);
    case '[':
        return pcontainer(p, 0);
    case '"':
        j = node(J_STR);
        if (j && !pstring(p, &j->str, &j->len)) {
            free(j);
            return NULL;
        }
        return j;
    case 't':
    case 'f':
    case 'n':
        if (p->end - p->s >= 4 && !strncmp(p->s, "true", 4)) {
            p->s += 4;
            j = node(J_BOOL);
            j->boolean = 1;
            j->num = 1;
            return j;
        }
        if (p->end - p->s >= 5 && !strncmp(p->s, "false", 5)) {
            p->s += 5;
            return node(J_BOOL);
        }
        if (p->end - p->s >= 4 && !strncmp(p->s, "null", 4)) {
            p->s += 4;
            return node(J_NULL);
        }
        break;
    default: {
        char buf[64], *e;
        size_t n = 0;

        while (p->s + n < p->end && n < sizeof(buf) - 1 &&
               strchr("+-0123456789.eE", p->s[n]))
            n++;
        if (n == 0)
            break;
        memcpy(buf, p->s, n);
        buf[n] = '\0';
        j = node(J_NUM);
        j->num = strtod(buf, &e);
        if (e == buf) {
            free(j);
            break;
        }
        p->s += e - buf;
        return j;
    }
    }
    perr(p, "unexpected character");
    return NULL;
}

struct json *json_parse(const char *text, size_t len, char *err, size_t errlen)
{
    struct parser p = {text, text + len, err, errlen, 0};
    struct json *j;

    if (err && errlen)
        err[0] = '\0';
    j = pvalue(&p);
    if (j) {
        ws(&p);
        if (p.s != p.end) {
            perr(&p, "trailing characters");
            json_free(j);
            return NULL;
        }
    }
    return j;
}

void json_free(struct json *j)
{
    int i;

    if (!j)
        return;
    for (i = 0; i < j->n; i++) {
        json_free(j->items[i]);
        if (j->keys)
            free(j->keys[i]);
    }
    free(j->items);
    free(j->keys);
    free(j->str);
    free(j);
}

struct json *json_get(const struct json *o, const char *key)
{
    int i;

    if (!o || o->type != J_OBJ)
        return NULL;
    for (i = 0; i < o->n; i++)
        if (strcmp(o->keys[i], key) == 0)
            return o->items[i];
    return NULL;
}

struct json *json_path(const struct json *o, const char *path)
{
    char key[128];
    const char *dot;

    while (o && (dot = strchr(path, '.'))) {
        size_t n = (size_t)(dot - path);

        if (n >= sizeof(key))
            return NULL;
        memcpy(key, path, n);
        key[n] = '\0';
        o = json_get(o, key);
        path = dot + 1;
    }
    return json_get(o, path);
}

double json_num(const struct json *j, double def)
{
    return j && (j->type == J_NUM || j->type == J_BOOL) ? j->num : def;
}

const char *json_str(const struct json *j, const char *def)
{
    return j && j->type == J_STR ? j->str : def;
}

void sb_init(struct sbuf *b)
{
    b->p = NULL;
    b->len = b->cap = 0;
}

void sb_free(struct sbuf *b)
{
    free(b->p);
    sb_init(b);
}

void sb_add(struct sbuf *b, const char *s, size_t n)
{
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 64;
        char *q;

        while (cap < b->len + n + 1)
            cap *= 2;
        q = realloc(b->p, cap);
        if (!q)
            abort();
        b->p = q;
        b->cap = cap;
    }
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
}

void sb_puts(struct sbuf *b, const char *s) { sb_add(b, s, strlen(s)); }

void sb_printf(struct sbuf *b, const char *fmt, ...)
{
    char tmp[512], *big;
    va_list ap;
    int n;

    va_start(ap, fmt);
    n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0)
        return;
    if ((size_t)n < sizeof(tmp)) {
        sb_add(b, tmp, n);
        return;
    }
    big = malloc(n + 1);
    if (!big)
        abort();
    va_start(ap, fmt);
    vsnprintf(big, n + 1, fmt, ap);
    va_end(ap);
    sb_add(b, big, n);
    free(big);
}

void sb_jstr(struct sbuf *b, const char *s, size_t n)
{
    size_t i;

    sb_add(b, "\"", 1);
    for (i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];

        if (c == '"')
            sb_add(b, "\\\"", 2);
        else if (c == '\\')
            sb_add(b, "\\\\", 2);
        else if (c == '\n')
            sb_add(b, "\\n", 2);
        else if (c == '\t')
            sb_add(b, "\\t", 2);
        else if (c == '\r')
            sb_add(b, "\\r", 2);
        else if (c < 0x20) {
            char u[8];

            snprintf(u, sizeof(u), "\\u%04x", c);
            sb_add(b, u, 6);
        }
        else
            sb_add(b, (const char *)&c, 1);
    }
    sb_add(b, "\"", 1);
}
