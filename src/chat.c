/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Chat as EarthDial's InternVLChatModel.chat() runs it under
 *             transformers 4.37.2:
 *             - phi3-chat template (MPT style): "<|system|>\n" system
 *               "<|end|>", then "<|user|>\n" q "<|end|>" "<|assistant|>\n"
 *               a "<|end|>" per turn, ending with "<|assistant|>\n";
 *               "<image>\n" prepended on the first turn when the question
 *               has no placeholder; each "<image>" in turn becomes
 *               "<img>" + "<IMG_CONTEXT>" x 256 x tiles + "</img>";
 *             - the prompt tokenized with <s>, <IMG_CONTEXT> embeddings
 *               replaced by the image features in order;
 *             - generation stops on <|end|> only (chat() sets
 *               eos_token_id to the template separator), with
 *               min_new_tokens masking it; greedy (first maximum), beam
 *               search (BeamSearchScorer, early_stopping False) or sampling
 *               (temperature, top-k, top-p);
 *             - the answer is the decoded text (special tokens skipped) up
 *               to the first "<|end|>", stripped.
 *             A follow-up turn reuses the KV cache over the longest prefix
 *             of identical tokens computed with the same RoPE factor set,
 *             so the result equals a full re-run.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "image.h"
#include "internal.h"
#include "json.h"
#include "model.h"
#include "tasks.h"
#include "tokenizer.h"

const char *edcl_version(void) { return EDCL_VERSION; }

int edcl_abi_version(void) { return EDCL_ABI_VERSION; }

void edcl_gen_options_default(edcl_gen_options *o)
{
    memset(o, 0, sizeof(*o));
    o->max_new_tokens = 100;
    o->min_new_tokens = 1;
    o->num_beams = 1;
    o->length_penalty = 1.0f;
    o->temperature = 0.0f;
    o->top_p = 1.0f;
    o->top_k = 50; /* GenerationConfig default. */
    o->seed = 0;
    o->box_scale = 100.0;
}

struct edcl_session {
    edcl_model *m;
    int nimages;
    int *tiles;     /* Token tiles per image (256 tokens each). */
    float *img_emb; /* [sum tiles * 256][dim]. */
    int img_tokens;
    edcl_image **images; /* Borrowed, for box georeferencing. */
    char **q, **a;
    int nturns;
    int *ids;           /* Tokens whose keys and values are cached. */
    unsigned char *lng; /* Their RoPE factor set. */
    int nids, cap;
};

struct edcl_answer {
    char *text;
    int *tokens;
    int ntokens;
    edcl_box *boxes;
    int nboxes;
    char *json;
    char *geojson;
};

/* ------------------------------------------------------------------------
 * Prompt. */

static void add_turn(struct sbuf *b, const char *role, const char *msg)
{
    sb_puts(b, role);
    if (msg) {
        sb_puts(b, msg);
        sb_puts(b, "<|end|>");
    }
}

static int count_images(const char *s)
{
    int n = 0;

    while ((s = strstr(s, "<image>"))) {
        n++;
        s += 7;
    }
    return n;
}

/* phi3-chat prompt with the placeholders expanded. */
static char *make_prompt(const edcl_model *m, const char *const *q,
                         const char *const *a, int nhist, const char *question,
                         const int *tiles, int nimages, int tpt)
{
    struct sbuf b, o;
    const char *p;
    int i, k = 0;

    sb_init(&b);
    sb_puts(&b, "<|system|>\n");
    sb_puts(&b, m->system_message ? m->system_message : "");
    sb_puts(&b, "<|end|>");
    for (i = 0; i < nhist; i++) {
        add_turn(&b, "<|user|>\n", q[i]);
        add_turn(&b, "<|assistant|>\n", a[i]);
    }
    add_turn(&b, "<|user|>\n", question);
    add_turn(&b, "<|assistant|>\n", NULL);
    sb_add(&b, "", 0);
    /* query.replace('<image>', image_tokens, 1) per image, in order. */
    sb_init(&o);
    for (p = b.p; *p;) {
        const char *n = k < nimages ? strstr(p, "<image>") : NULL;
        int j;

        if (!n) {
            sb_puts(&o, p);
            break;
        }
        sb_add(&o, p, n - p);
        sb_puts(&o, "<img>");
        for (j = 0; j < tpt * tiles[k]; j++)
            sb_puts(&o, "<IMG_CONTEXT>");
        sb_puts(&o, "</img>");
        p = n + 7;
        k++;
    }
    sb_add(&o, "", 0);
    sb_free(&b);
    return o.p;
}

char *edcl_build_prompt(const edcl_model *m, const char *const *history,
                        int nhistory, const char *question,
                        const int *tiles_per_image, int nimages)
{
    const char **q = malloc((nhistory + 1) * sizeof(char *));
    const char **a = malloc((nhistory + 1) * sizeof(char *));
    struct sbuf b;
    char *r;
    int i;

    for (i = 0; i < nhistory; i++) {
        q[i] = history[2 * i];
        a[i] = history[2 * i + 1];
    }
    sb_init(&b);
    if (nhistory == 0 && nimages > 0 && !strstr(question, "<image>"))
        sb_puts(&b, "<image>\n");
    sb_puts(&b, question);
    sb_add(&b, "", 0);
    r = make_prompt(m, q, a, nhistory, b.p, tiles_per_image, nimages,
                    m->tokens_per_tile);
    sb_free(&b);
    free(q);
    free(a);
    return r;
}

int edcl_tokenize(const edcl_model *m, const char *text, int add_bos, int *ids,
                  int max)
{
    int *v = NULL, n, i;

    if (!m || !text)
        return EDCL_EINVAL;
    n = tok_encode(&m->tok, text, add_bos, &v);
    for (i = 0; i < n && i < max; i++)
        ids[i] = v[i];
    free(v);
    return n;
}

int edcl_detokenize(const edcl_model *m, const int *ids, int n,
                    int skip_special, char *buf, size_t len)
{
    char *s;
    size_t l;

    if (!m || (n && !ids))
        return EDCL_EINVAL;
    s = tok_decode(&m->tok, ids, n, skip_special);
    l = strlen(s);
    if (buf && len) {
        const size_t k = l < len - 1 ? l : len - 1;

        memcpy(buf, s, k);
        buf[k] = '\0';
    }
    free(s);
    return (int)l;
}

/* ------------------------------------------------------------------------
 * Session. */

edcl_session *edcl_session_create(edcl_model *m, char *err, size_t errlen)
{
    edcl_session *s;

    if (!m) {
        err_fmt(err, errlen, EDCL_EINVAL, "no model");
        return NULL;
    }
    s = calloc(1, sizeof(*s));
    s->m = m;
    return s;
}

void edcl_session_free(edcl_session *s)
{
    int i;

    if (!s)
        return;
    if (s->m->kv_owner == s)
        s->m->kv_owner = NULL;
    for (i = 0; i < s->nturns; i++)
        free(s->q[i]), free(s->a[i]);
    free(s->q), free(s->a), free(s->tiles), free(s->img_emb), free(s->images),
        free(s->ids), free(s->lng);
    free(s);
}

static int model_err(edcl_model *m, char *err, size_t errlen)
{
    const int code = m->c->err.code ? m->c->err.code : EDCL_EDEVICE;

    err_fmt(err, errlen, code, "%s",
            m->c->err.msg[0] ? m->c->err.msg : "device error");
    m->c->err.code = 0;
    m->c->err.msg[0] = '\0';
    return code;
}

/* Image features of every image, in prompt order. */
static int encode_images(edcl_session *s, edcl_image *const *img, int n,
                         char *err, size_t errlen)
{
    edcl_model *m = s->m;
    const int tpt = m->tokens_per_tile, D = m->dim;
    int i, total = 0, done = 0;
    float *out;

    s->tiles = calloc(n, sizeof(int));
    s->images = calloc(n, sizeof(*s->images));
    for (i = 0; i < n; i++) {
        if (!img[i])
            return err_fmt(err, errlen, EDCL_EINVAL, "image %d is NULL", i);
        s->tiles[i] = image_token_tiles(img[i]);
        s->images[i] = img[i];
        total += s->tiles[i];
    }
    s->nimages = n;
    s->img_tokens = total * tpt;
    s->img_emb = out = malloc((size_t)s->img_tokens * D * sizeof(float));
    if (!out)
        return err_fmt(err, errlen, EDCL_ENOMEM, "out of memory");
    for (i = 0; i < n; i++) {
        const edcl_image *im = img[i];
        char stage[64];

        snprintf(stage, sizeof(stage), "vit image %d/%d", i + 1, n);
        prog_report(m->c, 0.05 + 0.25 * i / n, stage);
        if (im->kind == IMG_TILES) {
            if (vit_features(m, im->pix, im->ntiles,
                             out + (size_t)done * tpt * D))
                return model_err(m, err, errlen);
        }
        else {
            const size_t per = (size_t)m->npatch * m->vit_dim;
            float *h = malloc(per * im->ntiles * sizeof(float));
            float *pooled = malloc(per * sizeof(float));
            int rc;

            if (!h || !pooled) {
                free(h), free(pooled);
                return err_fmt(err, errlen, EDCL_ENOMEM, "out of memory");
            }
            rc = vit_hidden(m, im->pix, im->ntiles, h);
            if (!rc &&
                ms_pool(h, im->ntiles, m->npatch, m->vit_dim, im->pool, pooled))
                rc = err_fmt(err, errlen, EDCL_EINVAL, "MS pooling failed");
            else if (!rc)
                rc = project_host(m, pooled, 1, out + (size_t)done * tpt * D);
            free(h), free(pooled);
            if (rc)
                return m->c->err.code ? model_err(m, err, errlen) : rc;
        }
        done += s->tiles[i];
    }
    return 0;
}

/* ------------------------------------------------------------------------
 * Decoding helpers. */

struct gen {
    edcl_session *s;
    const edcl_gen_options *o;
    int eos;
    int *out;
    int nout;
    size_t emitted; /* Bytes of the answer already streamed. */
};

static void stream(struct gen *g, int final)
{
    char *t;
    size_t l;

    if (!g->o->on_token)
        return;
    t = tok_decode(&g->s->m->tok, g->out, g->nout, 1);
    l = strlen(t);
    /* Hold back an incomplete UTF-8 sequence (decoded as U+FFFD). */
    if (!final && l >= 3 && !memcmp(t + l - 3, "\xef\xbf\xbd", 3))
        l -= 3;
    if (l > g->emitted) {
        g->o->on_token(g->o->user, t + g->emitted);
        g->emitted = l;
    }
    free(t);
}

/* Index of the first maximum. */
static int argmax(const float *x, int n)
{
    int i, b = 0;

    for (i = 1; i < n; i++)
        if (x[i] > x[b])
            b = i;
    return b;
}

static void log_softmax(float *x, int n)
{
    float mx = -INFINITY;
    double sum = 0.0;
    float lse;
    int i;

    for (i = 0; i < n; i++)
        if (x[i] > mx)
            mx = x[i];
    for (i = 0; i < n; i++)
        sum += expf(x[i] - mx);
    lse = mx + logf((float)sum);
    for (i = 0; i < n; i++)
        x[i] -= lse;
}

static uint64_t rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);

    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct cand {
    float v;
    int i;
};

static int cand_desc(const void *a, const void *b)
{
    const struct cand *x = a, *y = b;

    if (x->v != y->v)
        return x->v < y->v ? 1 : -1;
    return x->i - y->i;
}

/* Temperature, top-k and top-p (HF warpers), then a multinomial draw. */
static int sample(float *logits, int V, const edcl_gen_options *o,
                  uint64_t *rng)
{
    struct cand *c = malloc(V * sizeof(*c));
    int n = V, i, keep;
    double sum = 0.0, acc = 0.0, r;
    float mx;

    for (i = 0; i < V; i++) {
        c[i].v = logits[i] / o->temperature;
        c[i].i = i;
    }
    qsort(c, V, sizeof(*c), cand_desc);
    if (o->top_k > 0 && o->top_k < n) {
        /* Ties with the k-th value are kept, as torch's threshold test. */
        const float kth = c[o->top_k - 1].v;

        for (n = o->top_k; n < V && c[n].v >= kth; n++)
            ;
    }
    while (n > 0 && c[n - 1].v == -INFINITY)
        n--;
    if (n == 0) {
        free(c);
        return 0;
    }
    mx = c[0].v;
    for (i = 0; i < n; i++)
        sum += exp((double)(c[i].v - mx));
    keep = n;
    if (o->top_p > 0.0f && o->top_p < 1.0f) {
        /* Smallest set whose probability reaches top_p (at least one). */
        for (i = 0; i < n; i++) {
            acc += exp((double)(c[i].v - mx)) / sum;
            if (acc >= o->top_p) {
                keep = i + 1;
                break;
            }
        }
        sum = 0.0;
        for (i = 0; i < keep; i++)
            sum += exp((double)(c[i].v - mx));
    }
    r = (rng_next(rng) >> 11) * (1.0 / 9007199254740992.0) * sum;
    acc = 0.0;
    for (i = 0; i < keep; i++) {
        acc += exp((double)(c[i].v - mx));
        if (r < acc)
            break;
    }
    i = c[i < keep ? i : keep - 1].i;
    free(c);
    return i;
}

/* Greedy decoding or sampling with one sequence. */
static int decode_single(struct gen *g, float *logits, char *err, size_t errlen)
{
    edcl_model *m = g->s->m;
    const edcl_gen_options *o = g->o;
    const int V = m->vocab;
    uint64_t rng = o->seed ? o->seed : 0x5eed5eedULL;
    int t;

    if (llm_beams(m, 1, o->max_new_tokens))
        return model_err(m, err, errlen);
    for (t = 0; t < o->max_new_tokens; t++) {
        int tok;

        if (t < o->min_new_tokens)
            logits[g->eos] = -INFINITY;
        tok = o->temperature > 0.0f ? sample(logits, V, o, &rng)
                                    : argmax(logits, V);
        g->out[g->nout++] = tok;
        stream(g, 0);
        prog_report(m->c, 0.4 + 0.6 * (t + 1) / o->max_new_tokens, "decode");
        if (tok == g->eos || t + 1 >= o->max_new_tokens)
            break;
        if (llm_decode(m, &tok, 1, t, logits))
            return model_err(m, err, errlen);
    }
    return 0;
}

struct hyp {
    double score;
    int *ids, n;
};

struct hyps {
    struct hyp *h;
    int n, B;
    double worst;
    float lp;
};

static void hyps_add(struct hyps *H, const int *ids, int n, float sum_logprobs,
                     int generated_len)
{
    const double score =
        (double)sum_logprobs / pow((double)generated_len, (double)H->lp);

    if (H->n < H->B || score > H->worst) {
        struct hyp *x = &H->h[H->n++];

        x->score = score;
        x->ids = malloc((n + 1) * sizeof(int));
        memcpy(x->ids, ids, n * sizeof(int));
        x->n = n;
        if (H->n > H->B) {
            /* sorted([(s, idx)]): drop the lowest (first index on ties);
             * the worst becomes the second lowest. */
            int lo = 0, lo2 = -1, i;

            for (i = 1; i < H->n; i++)
                if (H->h[i].score < H->h[lo].score)
                    lo = i;
            for (i = 0; i < H->n; i++)
                if (i != lo && (lo2 < 0 || H->h[i].score < H->h[lo2].score))
                    lo2 = i;
            H->worst = H->h[lo2].score;
            free(H->h[lo].ids);
            memmove(H->h + lo, H->h + lo + 1, (H->n - lo - 1) * sizeof(*H->h));
            H->n--;
        }
        else if (score < H->worst)
            H->worst = score;
    }
}

static int hyps_done(const struct hyps *H, float best, int cur_len)
{
    if (H->n < H->B)
        return 0;
    return H->worst >= (double)best / pow((double)cur_len, (double)H->lp);
}

/* Beam search as GenerationMixin.beam_search with BeamSearchScorer. */
static int decode_beams(struct gen *g, const float *logits0, char *err,
                        size_t errlen)
{
    edcl_model *m = g->s->m;
    const edcl_gen_options *o = g->o;
    const int V = m->vocab, B = o->num_beams, K = 2 * B;
    const int maxn = o->max_new_tokens;
    float *logits = malloc((size_t)B * V * sizeof(float));
    float *bscore = malloc(B * sizeof(float));
    int *seq = calloc((size_t)B * (maxn + 1), sizeof(int));
    int *nseq = calloc((size_t)B * (maxn + 1), sizeof(int));
    int *src = malloc(B * sizeof(int)), *tok = malloc(B * sizeof(int));
    float *nsc = malloc(B * sizeof(float));
    struct cand *top = malloc((K + 1) * sizeof(*top));
    struct hyps H = {calloc(B + 1, sizeof(struct hyp)), 0, B, 1e9,
                     o->length_penalty};
    int t, b, i, rc = 0, done = 0, cur = 0;

    if (llm_beams(m, B, maxn)) {
        rc = model_err(m, err, errlen);
        goto out;
    }
    for (b = 0; b < B; b++) {
        memcpy(logits + (size_t)b * V, logits0, V * sizeof(float));
        bscore[b] = b ? -1e9f : 0.0f;
    }
    for (t = 0; t < maxn && !done; t++) {
        int nk = 0, filled = 0;

        /* Scores, then the 2B best over all beams (sorted, ties to the
         * lower flat index). */
        for (b = 0; b < B; b++) {
            float *x = logits + (size_t)b * V;

            log_softmax(x, V);
            if (t < o->min_new_tokens)
                x[g->eos] = -INFINITY;
            for (i = 0; i < V; i++) {
                const float v = x[i] + bscore[b];
                const int fi = b * V + i;
                int p;

                if (nk == K && (v < top[K - 1].v ||
                                (v == top[K - 1].v && fi > top[K - 1].i)))
                    continue;
                p = nk < K ? nk++ : K - 1;
                while (p > 0 && (top[p - 1].v < v ||
                                 (top[p - 1].v == v && top[p - 1].i > fi))) {
                    top[p] = top[p - 1];
                    p--;
                }
                top[p].v = v;
                top[p].i = fi;
            }
        }
        cur = t + 1; /* input_ids length after this step. */
        for (i = 0; i < nk && filled < B; i++) {
            const int sb = top[i].i / V, tk = top[i].i % V;

            if (tk == g->eos) {
                if (i >= B)
                    continue;
                hyps_add(&H, seq + (size_t)sb * (maxn + 1), t, top[i].v, cur);
            }
            else {
                nsc[filled] = top[i].v;
                tok[filled] = tk;
                src[filled] = sb;
                filled++;
            }
        }
        if (filled < B) {
            rc = err_fmt(err, errlen, EDCL_EINVAL,
                         "beam search: fewer than %d non-final candidates", B);
            goto out;
        }
        done = hyps_done(&H, top[0].v, cur);
        /* input_ids = cat(input_ids[beam_idx], tokens). */
        for (b = 0; b < B; b++) {
            memcpy(nseq + (size_t)b * (maxn + 1),
                   seq + (size_t)src[b] * (maxn + 1), t * sizeof(int));
            nseq[(size_t)b * (maxn + 1) + t] = tok[b];
            bscore[b] = nsc[b];
        }
        {
            int *sw = seq;

            seq = nseq;
            nseq = sw;
        }
        prog_report(m->c, 0.4 + 0.6 * cur / maxn, "beam search");
        if (done || cur >= maxn)
            break;
        if (llm_reorder(m, src, B, t) || llm_decode(m, tok, B, t, logits)) {
            rc = model_err(m, err, errlen);
            goto out;
        }
    }
    /* finalize: open beams join unless done, then the best (the last of
     * equal scores after a stable sort). */
    if (!done)
        for (b = 0; b < B; b++)
            hyps_add(&H, seq + (size_t)b * (maxn + 1), cur, bscore[b], cur);
    {
        int best = 0;

        for (i = 1; i < H.n; i++)
            if (H.h[i].score >= H.h[best].score)
                best = i;
        memcpy(g->out, H.h[best].ids, H.h[best].n * sizeof(int));
        g->nout = H.h[best].n;
        /* finalize pads with the EOS when the hypothesis is shorter than
         * max_length (sent_max_len = min(len + 1, max_length)). */
        if (g->nout < maxn)
            g->out[g->nout++] = g->eos;
        stream(g, 1);
    }
out:
    for (i = 0; i < H.n; i++)
        free(H.h[i].ids);
    free(H.h), free(logits), free(bscore), free(seq), free(nseq), free(src),
        free(tok), free(nsc), free(top);
    return rc;
}

/* ------------------------------------------------------------------------
 * Turn. */

static void keep_ids(edcl_session *s, const int *ids, int n, int lng)
{
    if (s->nids + n > s->cap) {
        s->cap = (s->nids + n) * 2;
        s->ids = realloc(s->ids, s->cap * sizeof(int));
        s->lng = realloc(s->lng, s->cap);
    }
    memcpy(s->ids + s->nids, ids, n * sizeof(int));
    memset(s->lng + s->nids, lng, n);
    s->nids += n;
}

static char *strip_answer(const char *t)
{
    const char *end = strstr(t, "<|end|>");
    size_t n = end ? (size_t)(end - t) : strlen(t);
    char *r;

    /* Python str.strip(): ASCII whitespace and the Unicode spaces. */
    while (n && strchr(" \t\n\r\v\f\x1c\x1d\x1e\x1f", *t))
        t++, n--;
    while (n && strchr(" \t\n\r\v\f\x1c\x1d\x1e\x1f", t[n - 1]))
        n--;
    r = malloc(n + 1);
    memcpy(r, t, n);
    r[n] = '\0';
    return r;
}

static void answer_json(edcl_answer *a, const edcl_session *s, double t_vit,
                        double t_prefill, double t_decode, int nprompt,
                        int reused)
{
    struct sbuf b;
    int i;

    sb_init(&b);
    sb_puts(&b, "{\"answer\":");
    sb_jstr(&b, a->text, strlen(a->text));
    sb_puts(&b, ",\"tokens\":[");
    for (i = 0; i < a->ntokens; i++)
        sb_printf(&b, "%s%d", i ? "," : "", a->tokens[i]);
    sb_printf(&b,
              "],\"prompt_tokens\":%d,\"reused_tokens\":%d,"
              "\"timings\":{\"vit\":%.3f,\"prefill\":%.3f,\"decode\":%.3f,"
              "\"tokens_per_s\":%.2f},",
              nprompt, reused, t_vit, t_prefill, t_decode,
              t_decode > 0 ? a->ntokens / t_decode : 0.0);
    sb_puts(&b, "\"device\":");
    sb_jstr(&b, edcl_ctx_device_name(s->m->c),
            strlen(edcl_ctx_device_name(s->m->c)));
    sb_printf(&b, ",\"profile\":\"%s\",\"tiles\":[",
              edcl_profile_name(edcl_ctx_profile(s->m->c)));
    for (i = 0; i < s->nimages; i++)
        sb_printf(&b, "%s%d", i ? "," : "", s->images[i]->ntiles);
    sb_puts(&b, "],\"boxes\":");
    boxes_json(&b, a->boxes, a->nboxes);
    sb_puts(&b, "}");
    a->json = b.p;
}

int edcl_chat(edcl_session *s, edcl_image *const *images, int n,
              const char *question, const edcl_gen_options *go,
              edcl_answer **answer, char *err, size_t errlen)
{
    edcl_gen_options def;
    edcl_model *m;
    struct sbuf qb;
    char *prompt = NULL, *full = NULL;
    int *ids = NULL, nids, L = 0, lng, rc = 0, i, k, nctx = 0;
    float *emb = NULL, *logits = NULL;
    double t0, t1, t2, t3;
    struct gen g;
    edcl_answer *a;

    *answer = NULL;
    if (!s || !question)
        return err_fmt(err, errlen, EDCL_EINVAL, "no session or question");
    m = s->m;
    if (!go) {
        edcl_gen_options_default(&def);
        go = &def;
    }
    if (go->max_new_tokens < 1 || go->num_beams < 1 || go->num_beams > 64 ||
        go->min_new_tokens < 0)
        return err_fmt(err, errlen, EDCL_EINVAL,
                       "bad generation options (max_new_tokens %d, "
                       "num_beams %d)",
                       go->max_new_tokens, go->num_beams);
    if (go->num_beams > 1 && go->temperature > 0.0f)
        return err_fmt(err, errlen, EDCL_EINVAL,
                       "beam sampling is not supported: use num_beams 1 "
                       "with a temperature, or temperature 0");
    if (n > 0 && s->nturns > 0)
        return err_fmt(err, errlen, EDCL_EINVAL,
                       "images are given on the first turn only");
    t0 = now_seconds();
    m->c->err.code = 0;
    if (n > 0 && (rc = encode_images(s, images, n, err, errlen)))
        return rc;
    t1 = now_seconds();

    /* The question as chat() stores it in the history. */
    sb_init(&qb);
    if (s->nturns == 0 && s->nimages > 0 && !strstr(question, "<image>"))
        sb_puts(&qb, "<image>\n");
    sb_puts(&qb, question);
    sb_add(&qb, "", 0);
    {
        int nph = count_images(qb.p);

        for (i = 0; i < s->nturns; i++)
            nph += count_images(s->q[i]);
        if (nph != s->nimages) {
            sb_free(&qb);
            return err_fmt(err, errlen, EDCL_EINVAL,
                           "%d <image> placeholders for %d images", nph,
                           s->nimages);
        }
    }
    prompt =
        make_prompt(m, (const char *const *)s->q, (const char *const *)s->a,
                    s->nturns, qb.p, s->tiles, s->nimages, m->tokens_per_tile);
    nids = tok_encode(&m->tok, prompt, 1, &ids);
    for (i = 0; i < nids; i++)
        nctx += ids[i] == m->img_context_id;
    if (nctx != s->img_tokens) {
        rc = err_fmt(err, errlen, EDCL_EINVAL,
                     "%d image tokens in the prompt for %d features", nctx,
                     s->img_tokens);
        goto fail;
    }
    if (nids + go->max_new_tokens > m->max_pos) {
        rc = err_fmt(err, errlen, EDCL_EINVAL,
                     "prompt of %d tokens + %d new exceeds the context of %d",
                     nids, go->max_new_tokens, m->max_pos);
        goto fail;
    }

    /* Reuse the cached prefix computed with the same factor set. */
    lng = nids > m->orig_max_pos;
    if (m->kv_owner != s)
        s->nids = 0;
    while (L < s->nids && L < nids && s->ids[L] == ids[L] && s->lng[L] == lng)
        L++;
    if (L == nids)
        L--; /* The last prompt position must run to give logits. */
    llm_truncate(m, L);
    s->nids = L;
    m->kv_owner = s;

    /* Embeddings of the new positions. */
    emb = malloc((size_t)(nids - L) * m->dim * sizeof(float));
    logits = malloc((size_t)m->vocab * sizeof(float));
    if (!emb || !logits) {
        rc = err_fmt(err, errlen, EDCL_ENOMEM, "out of memory");
        goto fail;
    }
    for (i = 0, k = 0; i < nids; i++) {
        const int ctx = ids[i] == m->img_context_id;

        if (i >= L) {
            float *e = emb + (size_t)(i - L) * m->dim;

            if (ctx)
                memcpy(e, s->img_emb + (size_t)k * m->dim,
                       m->dim * sizeof(float));
            else
                embed_row(m, ids[i], e);
        }
        k += ctx;
    }
    prog_report(m->c, 0.3, "prefill");
    if (llm_prefill(m, emb, nids - L, nids, logits)) {
        rc = model_err(m, err, errlen);
        s->nids = 0;
        goto fail;
    }
    keep_ids(s, ids + L, nids - L, lng);
    t2 = now_seconds();

    memset(&g, 0, sizeof(g));
    g.s = s;
    g.o = go;
    g.eos = m->end_id;
    g.out = malloc((go->max_new_tokens + 1) * sizeof(int));
    rc = go->num_beams > 1 ? decode_beams(&g, logits, err, errlen)
                           : decode_single(&g, logits, err, errlen);
    t3 = now_seconds();
    if (rc) {
        free(g.out);
        s->nids = 0;
        llm_truncate(m, 0);
        goto fail;
    }
    /* Keep the greedy answer's keys (the next prompt may share them). */
    if (go->num_beams == 1 && g.nout > 1) {
        /* Every token but the last went through the model. */
        const int ncommit = g.nout - 1;
        int ok = 1;

        for (i = 0; i < ncommit; i++)
            if ((nids + i + 1 > m->orig_max_pos) != lng)
                ok = 0;
        if (ok && ncommit > 0 && !llm_commit(m, 0, ncommit))
            keep_ids(s, g.out, ncommit, lng);
        else
            m->c->err.code = 0;
    }

    full = tok_decode(&m->tok, g.out, g.nout, 1);
    a = calloc(1, sizeof(*a));
    a->text = strip_answer(full);
    a->tokens = g.out;
    a->ntokens = g.nout;
    tasks_boxes(m, s->images, s->nimages, g.out, g.nout, go->box_scale,
                &a->boxes, &a->nboxes);
    answer_json(a, s, t1 - t0, t2 - t1, t3 - t2, nids, L);
    a->geojson = boxes_geojson(a->boxes, a->nboxes);
    free(full);

    /* History. */
    s->q = realloc(s->q, (s->nturns + 1) * sizeof(char *));
    s->a = realloc(s->a, (s->nturns + 1) * sizeof(char *));
    s->q[s->nturns] = strdup(qb.p);
    s->a[s->nturns] = strdup(a->text);
    s->nturns++;
    *answer = a;
    log_msg(m->c, 2,
            "chat: %d prompt tokens (%d reused), %d new; vit %.2f s, "
            "prefill %.2f s, decode %.2f s",
            nids, L, g.nout, t1 - t0, t2 - t1, t3 - t2);
    prog_done(m->c, 1, "answer ready");
fail:
    if (rc)
        prog_done(m->c, 0, err);
    sb_free(&qb);
    free(prompt), free(ids), free(emb), free(logits);
    return rc;
}

const char *edcl_answer_text(const edcl_answer *a)
{
    return a ? a->text : NULL;
}

const char *edcl_answer_json(const edcl_answer *a)
{
    return a ? a->json : NULL;
}

const edcl_box *edcl_answer_boxes(const edcl_answer *a, int *n)
{
    if (n)
        *n = a ? a->nboxes : 0;
    return a ? a->boxes : NULL;
}

const char *edcl_answer_geojson(const edcl_answer *a)
{
    return a ? a->geojson : NULL;
}

const int *edcl_answer_tokens(const edcl_answer *a, int *n)
{
    if (n)
        *n = a ? a->ntokens : 0;
    return a ? a->tokens : NULL;
}

void edcl_answer_free(edcl_answer *a)
{
    if (!a)
        return;
    free(a->text), free(a->tokens), free(a->boxes), free(a->json),
        free(a->geojson);
    free(a);
}
