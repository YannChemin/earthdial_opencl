/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Tokenizer, transcribed from the slow LlamaTokenizer of
 *             transformers 4.37.2 (legacy: false) over SentencePiece BPE:
 *             - tokenize: prepend U+2581 to the text, split out the added
 *               tokens (longest match), apply their lstrip/rstrip to the
 *               neighbouring text, encode each text chunk with SentencePiece
 *               (add_dummy_prefix off; a chunk starting with a space is
 *               encoded as "<unk>" + chunk with the "<unk>" pieces dropped),
 *               drop a leading lone U+2581 before a special token;
 *             - SentencePiece BPE (bpe_model.cc): one symbol per UTF-8
 *               character, merge the adjacent pair whose concatenation is a
 *               normal piece of highest score (leftmost on ties), unknown
 *               symbols to byte pieces (byte fallback);
 *             - decode as _decode: special ids skipped, added tokens
 *               outside all_special_tokens emitted verbatim, text runs
 *               through convert_tokens_to_string.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "tokenizer.h"

#define SPACE "\xe2\x96\x81" /* U+2581 */

static uint32_t fnv(const char *s, size_t n)
{
    uint32_t h = 2166136261u;
    size_t i;

    for (i = 0; i < n; i++)
        h = (h ^ (uint8_t)s[i]) * 16777619u;
    return h;
}

/* Id of a piece of the SentencePiece model, -1 if none. */
static int piece_id(const struct tokenizer *t, const char *s, size_t n)
{
    uint32_t h = fnv(s, n) & (t->hcap - 1);

    while (t->hash[h] >= 0) {
        const int id = t->hash[h];

        if ((size_t)t->plen[id] == n && !memcmp(t->piece[id], s, n))
            return id;
        h = (h + 1) & (t->hcap - 1);
    }
    return -1;
}

int tok_id(const struct tokenizer *t, const char *s)
{
    int i;

    for (i = 0; i < t->nadded; i++)
        if (!strcmp(t->added[i].str, s))
            return t->added[i].id;
    return piece_id(t, s, strlen(s));
}

static const struct added_token *added_by_id(const struct tokenizer *t, int id)
{
    int i;

    for (i = 0; i < t->nadded; i++)
        if (t->added[i].id == id)
            return &t->added[i];
    return NULL;
}

static int add_token(struct tokenizer *t, const char *content, int id,
                     const struct json *flags)
{
    struct added_token *a;
    int i;

    for (i = 0; i < t->nadded; i++)
        if (t->added[i].id == id)
            return 0;
    t->added = realloc(t->added, (t->nadded + 1) * sizeof(*t->added));
    a = &t->added[t->nadded++];
    memset(a, 0, sizeof(*a));
    a->str = strdup(content);
    a->len = strlen(content);
    a->id = id;
    if (flags) {
        a->lstrip = (int)json_num(json_get(flags, "lstrip"), 0);
        a->rstrip = (int)json_num(json_get(flags, "rstrip"), 0);
    }
    return 0;
}

/* Content of a special token entry (string or AddedToken object). */
static const char *tok_content(const struct json *j)
{
    if (!j)
        return NULL;
    if (j->type == J_STR)
        return j->str;
    return json_str(json_get(j, "content"), NULL);
}

static void mark_special(struct tokenizer *t, const char *s)
{
    int i;

    if (!s)
        return;
    for (i = 0; i < t->nadded; i++)
        if (!strcmp(t->added[i].str, s))
            t->added[i].special = 1;
}

int tok_load(struct tokenizer *t, const struct json *root, char *err,
             size_t errlen)
{
    const struct json *tk = json_get(root, "tokenizer"), *pc, *sc, *ty;
    const struct json *tc = json_get(root, "tokenizer_config");
    const struct json *stm = json_get(root, "special_tokens_map");
    const struct json *dec = json_get(tc, "added_tokens_decoder");
    const struct json *at = json_get(root, "added_tokens");
    int i;

    memset(t, 0, sizeof(*t));
    t->unk_id = 0;
    t->bos_id = 1;
    t->eos_id = 2;
    pc = json_get(tk, "pieces");
    sc = json_get(tk, "scores");
    ty = json_get(tk, "types");
    if (!pc || !sc || !ty || pc->n != sc->n || pc->n != ty->n) {
        snprintf(err, errlen, "tokenizer: pieces missing in the .edcl");
        return -1;
    }
    if (json_num(json_get(tk, "precompiled_charsmap"), 0) ||
        (json_str(json_get(tk, "normalizer"), "identity")[0] &&
         strcmp(json_str(json_get(tk, "normalizer"), "identity"),
                "identity"))) {
        snprintf(err, errlen,
                 "tokenizer: normaliser '%s' with a character map is not "
                 "supported (identity only)",
                 json_str(json_get(tk, "normalizer"), "?"));
        return -1;
    }
    if ((int)json_num(json_get(tk, "model_type"), 2) != 2) {
        snprintf(err, errlen, "tokenizer: only SentencePiece BPE is supported");
        return -1;
    }
    t->byte_fallback = (int)json_num(json_get(tk, "byte_fallback"), 1);
    t->add_dummy_prefix = 0; /* legacy: false turns it off. */
    t->remove_extra_ws =
        (int)json_num(json_get(tk, "remove_extra_whitespaces"), 0);
    t->n = pc->n;
    t->piece = calloc(t->n, sizeof(char *));
    t->plen = calloc(t->n, sizeof(int));
    t->score = calloc(t->n, sizeof(float));
    t->type = calloc(t->n, sizeof(int));
    for (i = 0; i < 256; i++)
        t->byte_id[i] = -1;
    for (t->hcap = 1; t->hcap < 2 * t->n; t->hcap <<= 1)
        ;
    t->hash = malloc(t->hcap * sizeof(int));
    memset(t->hash, 0xff, t->hcap * sizeof(int));
    for (i = 0; i < t->n; i++) {
        uint32_t h;

        t->piece[i] = malloc(pc->items[i]->len + 1);
        memcpy(t->piece[i], pc->items[i]->str, pc->items[i]->len + 1);
        t->plen[i] = (int)pc->items[i]->len;
        t->score[i] = (float)sc->items[i]->num;
        t->type[i] = (int)ty->items[i]->num;
        if (t->type[i] == 2)
            t->unk_id = i;
        if (t->type[i] == 6) {
            unsigned b;

            if (sscanf(t->piece[i], "<0x%02X>", &b) == 1 && b < 256)
                t->byte_id[b] = i;
        }
        h = fnv(t->piece[i], t->plen[i]) & (t->hcap - 1);
        while (t->hash[h] >= 0)
            h = (h + 1) & (t->hcap - 1);
        t->hash[h] = i;
    }

    /* Added tokens: the decoder of tokenizer_config.json (with flags),
     * else added_tokens.json. */
    for (i = 0; dec && i < dec->n; i++)
        add_token(t, json_str(json_get(dec->items[i], "content"), ""),
                  atoi(dec->keys[i]), dec->items[i]);
    for (i = 0; at && i < at->n; i++)
        add_token(t, at->keys[i], (int)json_num(at->items[i], 0), NULL);
    /* all_special_tokens: bos, eos, unk, pad and the additional ones. */
    {
        static const char *const keys[] = {"bos_token", "eos_token",
                                           "unk_token", "pad_token"};
        const struct json *add;
        int k;

        for (k = 0; k < 4; k++) {
            const char *s = tok_content(json_get(stm, keys[k]));

            if (!s)
                s = tok_content(json_get(tc, keys[k]));
            mark_special(t, s);
        }
        add = json_get(stm, "additional_special_tokens");
        if (!add)
            add = json_get(tc, "additional_special_tokens");
        for (k = 0; add && k < add->n; k++)
            mark_special(t, tok_content(add->items[k]));
        t->bos_id = tok_id(t, tok_content(json_get(tc, "bos_token"))
                                  ? tok_content(json_get(tc, "bos_token"))
                                  : "<s>");
    }
    t->vocab = t->n;
    for (i = 0; i < t->nadded; i++)
        if (t->added[i].id + 1 > t->vocab)
            t->vocab = t->added[i].id + 1;
    return 0;
}

void tok_free(struct tokenizer *t)
{
    int i;

    for (i = 0; i < t->n; i++)
        free(t->piece[i]);
    for (i = 0; i < t->nadded; i++)
        free(t->added[i].str);
    free(t->piece), free(t->plen), free(t->score), free(t->type), free(t->hash),
        free(t->added);
    memset(t, 0, sizeof(*t));
}

/* ------------------------------------------------------------------------
 * SentencePiece BPE. */

struct ivec {
    int *v;
    int n, cap;
};

static void iv_push(struct ivec *a, int x)
{
    if (a->n == a->cap) {
        a->cap = a->cap ? a->cap * 2 : 64;
        a->v = realloc(a->v, a->cap * sizeof(int));
    }
    a->v[a->n++] = x;
}

static int utf8_len(unsigned char c)
{
    return c < 0x80         ? 1
           : (c >> 5) == 6  ? 2
           : (c >> 4) == 14 ? 3
           : (c >> 3) == 30 ? 4
                            : 1;
}

/* Mergeable: normal, user-defined or unused pieces. */
static int mergeable(const struct tokenizer *t, int id)
{
    return id >= 0 &&
           (t->type[id] == 1 || t->type[id] == 4 || t->type[id] == 5);
}

struct sym {
    int start, len, prev, next;
};

struct pair {
    float score;
    int left, right, size;
};

/* Max-heap on (score, then smaller left). */
static int pair_less(const struct pair *a, const struct pair *b)
{
    if (a->score != b->score)
        return a->score < b->score;
    return a->left > b->left;
}

struct heap {
    struct pair *p;
    int n, cap;
};

static void heap_push(struct heap *h, struct pair x)
{
    int i;

    if (h->n == h->cap) {
        h->cap = h->cap ? h->cap * 2 : 64;
        h->p = realloc(h->p, h->cap * sizeof(*h->p));
    }
    i = h->n++;
    while (i > 0) {
        int par = (i - 1) / 2;

        if (!pair_less(&h->p[par], &x))
            break;
        h->p[i] = h->p[par];
        i = par;
    }
    h->p[i] = x;
}

static struct pair heap_pop(struct heap *h)
{
    struct pair top = h->p[0], x = h->p[--h->n];
    int i = 0;

    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        const struct pair *best = &x;

        if (l < h->n && pair_less(best, &h->p[l])) {
            m = l;
            best = &h->p[l];
        }
        if (r < h->n && pair_less(best, &h->p[r]))
            m = r;
        if (m == i)
            break;
        h->p[i] = h->p[m];
        i = m;
    }
    if (h->n)
        h->p[i] = x;
    return top;
}

static void try_pair(const struct tokenizer *t, const char *s,
                     const struct sym *sy, struct heap *h, int l, int r)
{
    int id;

    if (l < 0 || r < 0)
        return;
    id = piece_id(t, s + sy[l].start, sy[l].len + sy[r].len);
    if (!mergeable(t, id))
        return;
    {
        struct pair p = {t->score[id], l, r, sy[l].len + sy[r].len};
        heap_push(h, p);
    }
}

/* Encode a normalised string; ids appended to out. */
static void bpe(const struct tokenizer *t, const char *s, int n,
                struct ivec *out)
{
    struct sym *sy;
    struct heap h = {NULL, 0, 0};
    int ns = 0, i;

    if (n <= 0)
        return;
    sy = malloc(n * sizeof(*sy));
    for (i = 0; i < n;) {
        int l = utf8_len((unsigned char)s[i]);

        if (i + l > n)
            l = n - i;
        sy[ns].start = i;
        sy[ns].len = l;
        sy[ns].prev = ns - 1;
        sy[ns].next = i + l < n ? ns + 1 : -1;
        ns++;
        i += l;
    }
    for (i = 0; i + 1 < ns; i++)
        try_pair(t, s, sy, &h, i, i + 1);
    while (h.n) {
        struct pair p = heap_pop(&h);

        if (sy[p.left].len == 0 || sy[p.right].len == 0 ||
            sy[p.left].len + sy[p.right].len != p.size)
            continue;
        sy[p.left].len += sy[p.right].len;
        sy[p.left].next = sy[p.right].next;
        if (sy[p.right].next >= 0)
            sy[sy[p.right].next].prev = p.left;
        sy[p.right].len = 0;
        try_pair(t, s, sy, &h, sy[p.left].prev, p.left);
        try_pair(t, s, sy, &h, p.left, sy[p.left].next);
    }
    for (i = 0; i >= 0 && ns; i = sy[i].next) {
        const int id = piece_id(t, s + sy[i].start, sy[i].len);

        if (id >= 0 && t->type[id] != 2 && t->type[id] != 3) {
            iv_push(out, id);
            continue;
        }
        if (t->byte_fallback) {
            int k;

            for (k = 0; k < sy[i].len; k++)
                iv_push(out, t->byte_id[(unsigned char)s[sy[i].start + k]]);
        }
        else if (!out->n || out->v[out->n - 1] != t->unk_id)
            iv_push(out, t->unk_id);
    }
    free(sy);
    free(h.p);
}

/* sp_model.encode with add_dummy_prefix off: spaces escaped to U+2581. */
static void sp_encode(const struct tokenizer *t, const char *s, size_t n,
                      struct ivec *out)
{
    struct sbuf b;
    size_t i;

    sb_init(&b);
    for (i = 0; i < n; i++) {
        if (s[i] == ' ') {
            if (t->remove_extra_ws &&
                (b.len == 0 ||
                 (b.len >= 3 && !memcmp(b.p + b.len - 3, SPACE, 3))))
                continue;
            sb_add(&b, SPACE, 3);
        }
        else
            sb_add(&b, s + i, 1);
    }
    if (t->remove_extra_ws)
        while (b.len >= 3 && !memcmp(b.p + b.len - 3, SPACE, 3))
            b.len -= 3;
    bpe(t, b.p ? b.p : "", (int)b.len, out);
    sb_free(&b);
}

/* LlamaTokenizer._tokenize. */
static void tokenize_chunk(const struct tokenizer *t, const char *s, size_t n,
                           struct ivec *out)
{
    if (n >= 3 && !memcmp(s, SPACE, 3) ? 1 : (n >= 1 && s[0] == ' ')) {
        struct ivec u = {NULL, 0, 0}, w = {NULL, 0, 0};
        struct sbuf b;
        int i;

        sp_encode(t, "<unk>", 5, &u);
        sb_init(&b);
        sb_puts(&b, "<unk>");
        sb_add(&b, s, n);
        sp_encode(t, b.p, b.len, &w);
        for (i = w.n >= u.n ? u.n : 0; i < w.n; i++)
            iv_push(out, w.v[i]);
        free(u.v);
        free(w.v);
        sb_free(&b);
    }
    else
        sp_encode(t, s, n, out);
}

/* Length of a Python str.isspace() character at s, 0 if none. */
static int py_space(const char *s, size_t n)
{
    const unsigned char c = (unsigned char)s[0];

    if (c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f))
        return 1;
    if (n >= 2 && c == 0xc2 &&
        ((unsigned char)s[1] == 0x85 || (unsigned char)s[1] == 0xa0))
        return 2;
    if (n >= 3) {
        const unsigned c1 = (unsigned char)s[1], c2 = (unsigned char)s[2];
        const unsigned cp =
            ((c & 0x0f) << 12) | ((c1 & 0x3f) << 6) | (c2 & 0x3f);

        if ((c >> 4) == 0xe &&
            (cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 ||
             cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000))
            return 3;
    }
    return 0;
}

static int py_lstrip(const char *s, int n)
{
    int i = 0, k;

    while (i < n && (k = py_space(s + i, n - i)))
        i += k;
    return i;
}

/* Bytes kept by a Python rstrip(). */
static int py_rstrip(const char *s, int n)
{
    int end = n;

    for (;;) {
        int k, found = 0;

        for (k = 1; k <= 3 && k <= end; k++)
            if (py_space(s + end - k, k) == k) {
                end -= k;
                found = 1;
                break;
            }
        if (!found)
            return end;
    }
}

struct chunk {
    const char *s;
    int n;
    int added; /* Index into t->added, or -1. */
};

int tok_encode(const struct tokenizer *t, const char *text, int add_bos,
               int **ids)
{
    struct ivec out = {NULL, 0, 0};
    struct sbuf b;
    struct chunk *ch = NULL;
    int nch = 0, i;
    size_t p, start;

    if (add_bos)
        iv_push(&out, t->bos_id);
    if (!text[0]) {
        *ids = out.v;
        return out.n;
    }
    /* "▁" + text with U+2581 replaced by spaces. */
    sb_init(&b);
    sb_add(&b, SPACE, 3);
    for (p = 0; text[p]; p++) {
        if (!strncmp(text + p, SPACE, 3)) {
            sb_add(&b, " ", 1);
            p += 2;
        }
        else
            sb_add(&b, text + p, 1);
    }
    /* Split out added tokens, longest match first. */
    for (p = start = 0; p < b.len;) {
        int best = -1;
        size_t bl = 0;

        for (i = 0; i < t->nadded; i++)
            if (t->added[i].len > bl && t->added[i].len <= b.len - p &&
                !memcmp(b.p + p, t->added[i].str, t->added[i].len)) {
                best = i;
                bl = t->added[i].len;
            }
        if (best < 0) {
            p++;
            continue;
        }
        ch = realloc(ch, (nch + 2) * sizeof(*ch));
        if (p > start)
            ch[nch++] = (struct chunk){b.p + start, (int)(p - start), -1};
        ch[nch++] = (struct chunk){b.p + p, (int)bl, best};
        p += bl;
        start = p;
    }
    ch = realloc(ch, (nch + 1) * sizeof(*ch));
    if (b.len > start)
        ch[nch++] = (struct chunk){b.p + start, (int)(b.len - start), -1};
    /* lstrip / rstrip of the added tokens on their neighbours. */
    for (i = 0; i < nch; i++) {
        const struct added_token *a;

        if (ch[i].added < 0)
            continue;
        a = &t->added[ch[i].added];
        if (a->rstrip && i + 1 < nch && ch[i + 1].n > 0) {
            int k = py_lstrip(ch[i + 1].s, ch[i + 1].n);

            ch[i + 1].s += k;
            ch[i + 1].n -= k;
        }
        if (a->lstrip && i > 0 && ch[i - 1].n > 0)
            ch[i - 1].n = py_rstrip(ch[i - 1].s, ch[i - 1].n);
    }
    {
        const int first = out.n;

        for (i = 0; i < nch; i++) {
            if (ch[i].n == 0)
                continue;
            if (ch[i].added >= 0)
                iv_push(&out, t->added[ch[i].added].id);
            else
                tokenize_chunk(t, ch[i].s, ch[i].n, &out);
        }
        /* A lone "▁" before a special token is dropped. */
        if (out.n - first > 1) {
            const int sp = piece_id(t, SPACE, 3);
            const struct added_token *a = added_by_id(t, out.v[first + 1]);

            if (out.v[first] == sp && a && a->special) {
                memmove(out.v + first, out.v + first + 1,
                        (out.n - first - 1) * sizeof(int));
                out.n--;
            }
        }
    }
    free(ch);
    sb_free(&b);
    *ids = out.v;
    return out.n;
}

/* ------------------------------------------------------------------------
 * Decoding. */

/* Append bytes, replacing invalid UTF-8 with U+FFFD per byte. */
static void put_bytes(struct sbuf *o, const unsigned char *s, size_t n)
{
    size_t i = 0;

    while (i < n) {
        const int l = utf8_len(s[i]);
        int ok = l == 1 ? s[i] < 0x80 : i + l <= n;
        int k;

        for (k = 1; ok && k < l; k++)
            if ((s[i + k] & 0xc0) != 0x80)
                ok = 0;
        if (ok) {
            sb_add(o, (const char *)s + i, l);
            i += l;
        }
        else {
            sb_add(o, "\xef\xbf\xbd", 3);
            i++;
        }
    }
}

/* sp_model.decode of pieces. */
static void sp_decode(const struct tokenizer *t, const int *ids, int n,
                      struct sbuf *o)
{
    struct sbuf raw;
    int i;

    sb_init(&raw);
    for (i = 0; i < n; i++) {
        const int id = ids[i];

        if (t->type[id] == 6) {
            unsigned b;

            sscanf(t->piece[id], "<0x%02X>", &b);
            {
                const char c = (char)b;
                sb_add(&raw, &c, 1);
            }
            continue;
        }
        put_bytes(o, (const unsigned char *)(raw.p ? raw.p : ""), raw.len);
        raw.len = 0;
        if (t->type[id] == 3)
            continue;
        if (t->type[id] == 2) {
            sb_puts(o, " \xe2\x81\x87 ");
            continue;
        }
        {
            const char *s = t->piece[id];
            int k;

            for (k = 0; k < t->plen[id];) {
                if (!strncmp(s + k, SPACE, 3)) {
                    sb_add(o, " ", 1);
                    k += 3;
                }
                else
                    sb_add(o, s + k++, 1);
            }
        }
    }
    put_bytes(o, (const unsigned char *)(raw.p ? raw.p : ""), raw.len);
    sb_free(&raw);
}

/* convert_tokens_to_string of a run of piece ids (none special). */
static void tokens_to_string(const struct tokenizer *t, const int *ids, int n,
                             struct sbuf *o)
{
    struct sbuf s;
    int strip =
        n > 0 && t->plen[ids[0]] >= 3 && !memcmp(t->piece[ids[0]], SPACE, 3);
    int i, run = 0;

    sb_init(&s);
    for (i = 0; i <= n; i++) {
        const struct added_token *a = i < n ? added_by_id(t, ids[i]) : NULL;

        if (i == n || (a && a->special)) {
            sp_decode(t, ids + run, i - run, &s);
            if (a)
                sb_add(&s, a->str, a->len);
            run = i + 1;
        }
    }
    if (strip && s.len && s.p[0] == ' ')
        sb_add(o, s.p + 1, s.len - 1);
    else if (s.p)
        sb_add(o, s.p, s.len);
    sb_free(&s);
}

char *tok_decode(const struct tokenizer *t, const int *ids, int n,
                 int skip_special)
{
    /* _decode joins its sub-texts with spaces: spaces_between_special_tokens
     * defaults to True there whatever tokenizer_config.json says. Runs
     * flushed before an added token are kept only when non-empty; the
     * final run is kept whenever it has tokens. */
    struct sbuf o, part;
    int *run = malloc((n + 1) * sizeof(int)), nr = 0, i, nsub = 0;

    sb_init(&o);
    sb_add(&o, "", 0);
    for (i = 0; i <= n; i++) {
        const int id = i < n ? ids[i] : -1;
        const struct added_token *a = i < n ? added_by_id(t, id) : NULL;
        const int last = i == n;

        if (!last) {
            if (id < 0 || id >= t->vocab)
                continue;
            if (skip_special && a && a->special)
                continue;
            if (!(a && (!a->special || id >= t->n))) {
                if (id < t->n)
                    run[nr++] = id;
                continue;
            }
        }
        if (nr > 0) {
            sb_init(&part);
            sb_add(&part, "", 0);
            tokens_to_string(t, run, nr, &part);
            if (part.len > 0 || last) {
                if (nsub++)
                    sb_add(&o, " ", 1);
                sb_add(&o, part.p, part.len);
            }
            sb_free(&part);
            nr = 0;
        }
        if (!last) {
            if (nsub++)
                sb_add(&o, " ", 1);
            sb_add(&o, a->str, a->len);
        }
    }
    free(run);
    return o.p;
}
