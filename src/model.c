/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Model loading (weights resident on the device) and the
 *             forward passes: InternViT (tiles batched along the GEMM M
 *             dimension, attention per tile), pixel shuffle and mlp1,
 *             Phi-3 chunked prefill into the prefix KV cache, and decode
 *             steps for several beams against the shared prefix plus a
 *             per-beam suffix cache.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "model.h"

#define ERR(m) ((m)->c->err.code)

/* ------------------------------------------------------------------------
 * Loading. */

static cl_mem up_tensor(edcl_model *m, const struct tensor *t, const void *p,
                        size_t bytes)
{
    cl_mem b = ocl_alloc(m->c, bytes, t->name);

    if (b && ocl_upload(m->c, b, 0, p, bytes) == 0)
        m->device_bytes += bytes;
    return b;
}

/* Float vector of n elements. */
static cl_mem load_vec(edcl_model *m, const char *name, long n)
{
    const struct tensor *t = wfile_find(&m->f, name);
    long cnt = 1;
    int d;

    if (ERR(m))
        return NULL;
    if (!t) {
        err_set(&m->c->err, EDCL_EFORMAT, "tensor %s missing", name);
        return NULL;
    }
    for (d = 0; d < t->ndim; d++)
        cnt *= t->shape[d];
    if (t->type != W_F32 || (n > 0 && cnt != n)) {
        err_set(&m->c->err, EDCL_EFORMAT,
                "tensor %s: expected %ld f32 values, found %ld (%d)", name, n,
                cnt, t->type);
        return NULL;
    }
    return up_tensor(m, t, m->f.map + t->offset, t->nbytes);
}

static int load_mat(edcl_model *m, const char *name, int n, int k,
                    struct dmat *d)
{
    const struct tensor *t = wfile_find(&m->f, name);

    memset(d, 0, sizeof(*d));
    if (ERR(m))
        return ERR(m);
    if (!t || t->ndim != 2 || t->shape[0] != n || t->shape[1] != k) {
        err_set(&m->c->err, EDCL_EFORMAT, "tensor %s: expected [%d, %d]%s",
                name, n, k, t ? "" : " (missing)");
        return ERR(m);
    }
    if (k % 4) {
        err_set(&m->c->err, EDCL_EFORMAT, "tensor %s: K %d not a multiple of 4",
                name, k);
        return ERR(m);
    }
    d->type = t->type;
    d->n = n;
    d->k = k;
    d->w = up_tensor(m, t, m->f.map + t->offset, t->nbytes);
    if (t->type == W_Q8 || t->type == W_Q4)
        d->s = up_tensor(m, t, m->f.map + t->soffset, t->sbytes);
    return ERR(m);
}

static int cfg_int(const struct json *cfg, const char *path, int def)
{
    return (int)json_num(json_path(cfg, path), def);
}

static int parse_config(edcl_model *m, struct edcl_err *e)
{
    const struct json *cfg = json_get(m->f.root, "config"), *sf, *lf, *rs;
    int i;

    if (!cfg) {
        err_set(e, EDCL_EFORMAT, "no config in the .edcl header");
        return e->code;
    }
    m->image_size = cfg_int(cfg, "force_image_size", 0);
    if (!m->image_size)
        m->image_size = cfg_int(cfg, "vision_config.image_size", 448);
    m->patch = cfg_int(cfg, "vision_config.patch_size", 14);
    m->vit_dim = cfg_int(cfg, "vision_config.hidden_size", 1024);
    m->vit_heads = cfg_int(cfg, "vision_config.num_attention_heads", 16);
    m->vit_layers = cfg_int(cfg, "vision_config.num_hidden_layers", 24);
    m->vit_inter = cfg_int(cfg, "vision_config.intermediate_size", 4096);
    m->vit_eps =
        (float)json_num(json_path(cfg, "vision_config.layer_norm_eps"), 1e-6);
    m->grid = m->image_size / m->patch;
    m->npatch = m->grid * m->grid;
    m->tokens_per_tile = m->npatch / 4;
    m->max_tiles = cfg_int(cfg, "max_dynamic_patch", 6);
    m->use_thumbnail = (int)json_num(json_get(cfg, "use_thumbnail"), 1);
    m->dim = cfg_int(cfg, "llm_config.hidden_size", 3072);
    m->heads = cfg_int(cfg, "llm_config.num_attention_heads", 32);
    m->layers = cfg_int(cfg, "llm_config.num_hidden_layers", 32);
    m->inter = cfg_int(cfg, "llm_config.intermediate_size", 8192);
    m->vocab = cfg_int(cfg, "llm_config.vocab_size", 32035);
    m->rms_eps =
        (float)json_num(json_path(cfg, "llm_config.rms_norm_eps"), 1e-5);
    m->rope_theta =
        (float)json_num(json_path(cfg, "llm_config.rope_theta"), 10000.0);
    m->max_pos = cfg_int(cfg, "llm_config.max_position_embeddings", 131072);
    m->orig_max_pos =
        cfg_int(cfg, "llm_config.original_max_position_embeddings", 4096);
    m->head_dim = m->dim / m->heads;

    if (strcmp(json_str(json_path(cfg, "ps_version"), "v2"), "v2") ||
        fabs(json_num(json_get(cfg, "downsample_ratio"), 0.5) - 0.5) > 1e-9 ||
        cfg_int(cfg, "select_layer", -1) != -1) {
        err_set(e, EDCL_EFORMAT,
                "unsupported config: ps_version v2, downsample_ratio 0.5 and "
                "select_layer -1 are required");
        return e->code;
    }
    if (m->vit_dim / m->vit_heads != 64 || m->head_dim != 96) {
        err_set(e, EDCL_EFORMAT,
                "unsupported head sizes (ViT %d, LLM %d): the kernels are "
                "built for 64 and 96",
                m->vit_dim / m->vit_heads, m->head_dim);
        return e->code;
    }
    if (cfg_int(cfg, "llm_config.num_key_value_heads", m->heads) != m->heads) {
        err_set(e, EDCL_EFORMAT, "grouped-query attention is not supported");
        return e->code;
    }
    if (m->grid % 2) {
        err_set(e, EDCL_EFORMAT, "patch grid %d is odd", m->grid);
        return e->code;
    }
    rs = json_path(cfg, "llm_config.rope_scaling");
    if (rs && rs->type == J_OBJ) {
        const char *ty = json_str(json_get(rs, "type"), "");

        if (strcmp(ty, "su") && strcmp(ty, "longrope")) {
            err_set(e, EDCL_EFORMAT, "rope_scaling type '%s' not supported",
                    ty);
            return e->code;
        }
        sf = json_get(rs, "short_factor");
        lf = json_get(rs, "long_factor");
        if (!sf || !lf || sf->n != m->head_dim / 2 ||
            lf->n != m->head_dim / 2) {
            err_set(e, EDCL_EFORMAT, "rope_scaling factors: expected %d each",
                    m->head_dim / 2);
            return e->code;
        }
        for (i = 0; i < sf->n; i++) {
            m->short_factor[i] = (float)sf->items[i]->num;
            m->long_factor[i] = (float)lf->items[i]->num;
        }
    }
    else
        for (i = 0; i < m->head_dim / 2; i++)
            m->short_factor[i] = m->long_factor[i] = 1.0f;
    return 0;
}

static int load_weights(edcl_model *m)
{
    char n[160];
    const struct tensor *t;
    int i, D = m->vit_dim, H = m->dim;

    load_mat(m, "vision_model.embeddings.patch_embedding.weight", D,
             3 * m->patch * m->patch, &m->patch_w);
    m->patch_b = load_vec(m, "vision_model.embeddings.patch_embedding.bias", D);
    m->cls = load_vec(m, "vision_model.embeddings.class_embedding", D);
    m->pos = load_vec(m, "vision_model.embeddings.position_embedding",
                      (long)(m->npatch + 1) * D);
    m->vl = calloc(m->vit_layers, sizeof(*m->vl));
    for (i = 0; i < m->vit_layers && !ERR(m); i++) {
        struct vit_layer *L = &m->vl[i];
#define VN(s)                                                                  \
    (snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.%s", i, s), n)
        L->n1w = load_vec(m, VN("norm1.weight"), D);
        L->n1b = load_vec(m, VN("norm1.bias"), D);
        L->n2w = load_vec(m, VN("norm2.weight"), D);
        L->n2b = load_vec(m, VN("norm2.bias"), D);
        load_mat(m, VN("attn.qkv.weight"), 3 * D, D, &L->qkv);
        L->qkv_b = load_vec(m, VN("attn.qkv.bias"), 3 * D);
        load_mat(m, VN("attn.proj.weight"), D, D, &L->proj);
        L->proj_b = load_vec(m, VN("attn.proj.bias"), D);
        load_mat(m, VN("mlp.fc1.weight"), m->vit_inter, D, &L->fc1);
        L->fc1_b = load_vec(m, VN("mlp.fc1.bias"), m->vit_inter);
        load_mat(m, VN("mlp.fc2.weight"), D, m->vit_inter, &L->fc2);
        L->fc2_b = load_vec(m, VN("mlp.fc2.bias"), D);
#undef VN
    }
    m->p_ln_w = load_vec(m, "mlp1.0.weight", 4 * D);
    m->p_ln_b = load_vec(m, "mlp1.0.bias", 4 * D);
    load_mat(m, "mlp1.1.weight", H, 4 * D, &m->p_l1);
    m->p_b1 = load_vec(m, "mlp1.1.bias", H);
    load_mat(m, "mlp1.3.weight", H, H, &m->p_l3);
    m->p_b3 = load_vec(m, "mlp1.3.bias", H);

    m->ll = calloc(m->layers, sizeof(*m->ll));
    for (i = 0; i < m->layers && !ERR(m); i++) {
        struct llm_layer *L = &m->ll[i];
#define LN(s)                                                                  \
    (snprintf(n, sizeof(n), "language_model.model.layers.%d.%s", i, s), n)
        L->in_norm = load_vec(m, LN("input_layernorm.weight"), H);
        L->post_norm = load_vec(m, LN("post_attention_layernorm.weight"), H);
        load_mat(m, LN("self_attn.qkv_proj.weight"), 3 * H, H, &L->qkv);
        load_mat(m, LN("self_attn.o_proj.weight"), H, H, &L->o);
        load_mat(m, LN("mlp.gate_up_proj.weight"), 2 * m->inter, H, &L->gu);
        load_mat(m, LN("mlp.down_proj.weight"), H, m->inter, &L->down);
#undef LN
        if (!ERR(m))
            prog_report(m->c, 0.1 + 0.85 * (i + 1) / m->layers, "loading");
    }
    m->final_norm = load_vec(m, "language_model.model.norm.weight", H);
    load_mat(m, "language_model.lm_head.weight", m->vocab, H, &m->lm_head);
    t = wfile_find(&m->f, "language_model.model.embed_tokens.weight");
    if (!ERR(m) && (!t || t->type != W_BF16 || t->ndim != 2 ||
                    t->shape[0] != m->vocab || t->shape[1] != H))
        err_set(&m->c->err, EDCL_EFORMAT,
                "embed_tokens: expected bf16 [%d, %d]", m->vocab, H);
    else if (t)
        m->embed = (const uint16_t *)(m->f.map + t->offset);
    return ERR(m);
}

void edcl_model_options_default(edcl_model_options *o)
{
    memset(o, 0, sizeof(*o));
    o->weights = EDCL_WEIGHTS_Q8;
    o->prefill_chunk = 512;
    o->download = 1;
}

/* Resolve, fetch and convert as needed (download.c). */
int ensure_model(edcl_ctx *c, const char *variant, edcl_weights w, int download,
                 char *path, size_t len, struct edcl_err *e);

edcl_model *edcl_model_load(edcl_ctx *c, const char *vp,
                            const edcl_model_options *o, char *err,
                            size_t errlen)
{
    edcl_model_options def;
    edcl_model *m;
    char path[4096];
    const char *env;
    struct edcl_err e = {0, ""};
    int is_path = strchr(vp, '/') || strstr(vp, ".edcl");

    if (!o) {
        edcl_model_options_default(&def);
        o = &def;
    }
    memset(&c->err, 0, sizeof(c->err));
    if (is_path)
        snprintf(path, sizeof(path), "%s", vp);
    else if (ensure_model(c, vp, o->weights, o->download, path, sizeof(path),
                          &e)) {
        err_out(&e, err, errlen);
        return NULL;
    }
    m = calloc(1, sizeof(*m));
    m->c = c;
    m->weights = o->weights;
    m->prefill_chunk = o->prefill_chunk > 0 ? o->prefill_chunk : 512;
    snprintf(m->variant, sizeof(m->variant), "%s", is_path ? "custom" : vp);
    env = getenv("EDCL_DEBUG_TENSORS");
    m->debug = env && *env && strcmp(env, "0");
    prog_report(c, 0.0, "loading");
    if (wfile_open(&m->f, path, &e) || parse_config(m, &e)) {
        err_out(&e, err, errlen);
        wfile_close(&m->f);
        free(m);
        return NULL;
    }
    {
        const char *wn = json_str(json_get(m->f.root, "weights"), "q8");

        m->weights = edcl_weights_parse(wn) < 0 ? EDCL_WEIGHTS_Q8
                                                : edcl_weights_parse(wn);
    }
    /* The whole model in bf16 needs a large device. */
    if (m->weights == EDCL_WEIGHTS_BF16 &&
        c->global_mem < 12ULL * 1024 * 1024 * 1024 && m->dim >= 3072) {
        err_fmt(err, errlen, EDCL_ENOMEM,
                "bf16 weights need a device with at least 12 GiB; <%s> has "
                "%lu MiB (use --weights q8 or q4)",
                c->device_name, (unsigned long)(c->global_mem >> 20));
        wfile_close(&m->f);
        free(m);
        return NULL;
    }
    if (tok_load(&m->tok, m->f.root, e.msg, sizeof(e.msg))) {
        err_fmt(err, errlen, EDCL_EFORMAT, "%s", e.msg);
        wfile_close(&m->f);
        free(m);
        return NULL;
    }
    m->img_context_id = tok_id(&m->tok, "<IMG_CONTEXT>");
    m->img_start_id = tok_id(&m->tok, "<img>");
    m->img_end_id = tok_id(&m->tok, "</img>");
    m->end_id = tok_id(&m->tok, "<|end|>");
    m->bos_id = m->tok.bos_id;
    {
        const char *sm = json_str(
            json_path(json_get(m->f.root, "config"), "system_message"), NULL);
        /* phi3-chat default (conversation.py), kept byte for byte. */
        m->system_message = strdup(
            sm ? sm
               : "\xe4\xbd\xa0\xe6\x98\xaf\xe7\x94\xb1\xe4\xb8\x8a\xe6\xb5\xb7"
                 "\xe4\xba\xba\xe5\xb7\xa5\xe6\x99\xba\xe8\x83\xbd\xe5\xae\x9e"
                 "\xe9\xaa\x8c\xe5\xae\xa4\xe8\x81\x94\xe5\x90\x88\xe5\x95\x86"
                 "\xe6\xb1\xa4\xe7\xa7\x91\xe6\x8a\x80\xe5\xbc\x80\xe5\x8f\x91"
                 "\xe7\x9a\x84\xe4\xb9\xa6\xe7\x94\x9f\xe5\xa4\x9a\xe6\xa8\xa1"
                 "\xe6\x80\x81\xe5\xa4\xa7\xe6\xa8\xa1\xe5\x9e\x8b\xef\xbc\x8c"
                 "\xe8\x8b\xb1\xe6\x96\x87\xe5\x90\x8d\xe5\x8f\xab"
                 "InternVL, "
                 "\xe6\x98\xaf\xe4\xb8\x80\xe4\xb8\xaa\xe6\x9c\x89\xe7\x94\xa8"
                 "\xe6\x97\xa0\xe5\xae\xb3\xe7\x9a\x84\xe4\xba\xba\xe5\xb7\xa5"
                 "\xe6\x99\xba\xe8\x83\xbd\xe5\x8a\xa9\xe6\x89\x8b\xe3\x80"
                 "\x82");
    }
    if (m->img_context_id < 0 || m->end_id < 0) {
        err_fmt(err, errlen, EDCL_EFORMAT,
                "tokenizer lacks <IMG_CONTEXT> or <|end|>");
        edcl_model_free(m);
        return NULL;
    }
    if (load_weights(m)) {
        err_out(&c->err, err, errlen);
        edcl_model_free(m);
        return NULL;
    }
    if (o->max_context > 0 && m->cap < o->max_context) {
        /* Preallocate: llm_prefill grows the cache on demand otherwise. */
        m->cap = 0;
    }
    ocl_finish(c);
    log_msg(c, 1, "model %s (%s): %zu MiB on the device", m->variant,
            edcl_weights_name(m->weights), m->device_bytes >> 20);
    prog_report(c, 1.0, "loaded");
    return m;
}

static void rel(cl_mem *b)
{
    if (*b)
        clReleaseMemObject(*b);
    *b = NULL;
}

static void rel_mat(struct dmat *d)
{
    rel(&d->w);
    rel(&d->s);
}

void edcl_model_free(edcl_model *m)
{
    int i;

    if (!m)
        return;
    if (m->vl)
        for (i = 0; i < m->vit_layers; i++) {
            struct vit_layer *L = &m->vl[i];

            rel(&L->n1w), rel(&L->n1b), rel(&L->n2w), rel(&L->n2b);
            rel(&L->qkv_b), rel(&L->proj_b), rel(&L->fc1_b), rel(&L->fc2_b);
            rel_mat(&L->qkv), rel_mat(&L->proj), rel_mat(&L->fc1),
                rel_mat(&L->fc2);
        }
    if (m->ll)
        for (i = 0; i < m->layers; i++) {
            struct llm_layer *L = &m->ll[i];

            rel(&L->in_norm), rel(&L->post_norm);
            rel_mat(&L->qkv), rel_mat(&L->o), rel_mat(&L->gu),
                rel_mat(&L->down);
            rel(&L->kc), rel(&L->vc), rel(&L->ks), rel(&L->vs);
        }
    free(m->vl);
    free(m->ll);
    rel_mat(&m->patch_w);
    rel(&m->patch_b), rel(&m->cls), rel(&m->pos);
    rel(&m->p_ln_w), rel(&m->p_ln_b), rel(&m->p_b1), rel(&m->p_b3);
    rel_mat(&m->p_l1), rel_mat(&m->p_l3);
    rel(&m->final_norm);
    rel_mat(&m->lm_head);
    rel(&m->bx), rel(&m->bh), rel(&m->bqkv), rel(&m->bo), rel(&m->bg),
        rel(&m->btmp), rel(&m->blog), rel(&m->bpart), rel(&m->bcs), rel(&m->bs);
    for (i = 0; i < m->ndbg; i++)
        free(m->dbg[i].data);
    free(m->dbg);
    tok_free(&m->tok);
    free(m->system_message);
    wfile_close(&m->f);
    free(m);
}

int edcl_model_info(const edcl_model *m, edcl_model_info_t *info)
{
    memset(info, 0, sizeof(*info));
    snprintf(info->variant, sizeof(info->variant), "%s", m->variant);
    snprintf(info->weights, sizeof(info->weights), "%s",
             edcl_weights_name(m->weights));
    info->vocab_size = m->vocab;
    info->image_size = m->image_size;
    info->tokens_per_tile = m->tokens_per_tile;
    info->max_tiles = m->max_tiles;
    info->device_bytes = m->device_bytes;
    return EDCL_OK;
}

/* ------------------------------------------------------------------------
 * Scratch and debugging. */

static int grow(edcl_model *m, cl_mem *b, size_t *cur, size_t bytes,
                const char *what)
{
    if (*cur >= bytes && *b)
        return 0;
    rel(b);
    *cur = 0;
    *b = ocl_alloc(m->c, bytes, what);
    if (!*b)
        return ERR(m);
    *cur = bytes;
    return 0;
}

void dbg_record(edcl_model *m, const char *name, cl_mem b, long off, int rows,
                int cols)
{
    struct dbg_tensor *d = NULL;
    int i;

    if (!m->debug || ERR(m))
        return;
    for (i = 0; i < m->ndbg; i++)
        if (!strcmp(m->dbg[i].name, name))
            d = &m->dbg[i];
    if (!d) {
        m->dbg = realloc(m->dbg, (m->ndbg + 1) * sizeof(*m->dbg));
        d = &m->dbg[m->ndbg++];
        memset(d, 0, sizeof(*d));
        snprintf(d->name, sizeof(d->name), "%s", name);
    }
    free(d->data);
    d->n = (long)rows * cols;
    d->data = malloc(d->n * sizeof(float));
    d->ndim = 2;
    d->shape[0] = rows;
    d->shape[1] = cols;
    ocl_finish(m->c);
    ocl_download(m->c, b, off * sizeof(float), d->data, d->n * sizeof(float));
}

static void dbg_host(edcl_model *m, const char *name, const float *p, int rows,
                     int cols)
{
    struct dbg_tensor *d = NULL;
    int i;

    if (!m->debug)
        return;
    for (i = 0; i < m->ndbg; i++)
        if (!strcmp(m->dbg[i].name, name))
            d = &m->dbg[i];
    if (!d) {
        m->dbg = realloc(m->dbg, (m->ndbg + 1) * sizeof(*m->dbg));
        d = &m->dbg[m->ndbg++];
        memset(d, 0, sizeof(*d));
        snprintf(d->name, sizeof(d->name), "%s", name);
    }
    free(d->data);
    d->n = (long)rows * cols;
    d->data = malloc(d->n * sizeof(float));
    memcpy(d->data, p, d->n * sizeof(float));
    d->ndim = 2;
    d->shape[0] = rows;
    d->shape[1] = cols;
}

long edcl_debug_tensor(const edcl_model *m, const char *name, float *out,
                       long max, int shape[4], int *ndim)
{
    int i;

    for (i = 0; i < m->ndbg; i++)
        if (!strcmp(m->dbg[i].name, name)) {
            const struct dbg_tensor *d = &m->dbg[i];

            if (out)
                memcpy(out, d->data, (d->n < max ? d->n : max) * sizeof(float));
            if (shape)
                memcpy(shape, d->shape, sizeof(d->shape));
            if (ndim)
                *ndim = d->ndim;
            return d->n;
        }
    return EDCL_EMISSING;
}

/* ------------------------------------------------------------------------
 * Vision. */

/* Attention of nh heads through matrix products (GPU profiles): per head
 * S = scale Q K^T, a row softmax (causal from q_pos0), O = P V. Q rows at
 * Qb[qoff + i * ldq + h * HD], keys and values at K/V[off + j * ldk + h *
 * HD] (float when kv is 0, KV_T otherwise), output at O[ooff + i * ldo + h
 * * HD]. Heads go in passes so that S stays under about 256 MiB. */
static int attn_mm(edcl_model *m, int kv, cl_mem Qb, long qoff, int ldq,
                   cl_mem Kb, long koff, cl_mem Vb, long voff, int ldk, int nq,
                   int nk, int HD, int nheads, cl_mem O, long ooff, int ldo,
                   float scale, int causal, int q_pos0)
{
    edcl_ctx *c = m->c;
    const int lds = (nk + 3) & ~3;
    const long hbs = (long)nq * lds;
    const float one = 1.0f;
    const long zl = 0, hdl = HD;
    int per = (int)((256L << 20) / ((size_t)hbs * 4));
    int h0;

    if (per < 1)
        per = 1;
    if (per > nheads)
        per = nheads;
    if (grow(m, &m->bs, &m->ss, (size_t)per * hbs * 4, "attention scores"))
        return ERR(m);
    for (h0 = 0; h0 < nheads && !ERR(m); h0 += per) {
        const int nh = nheads - h0 < per ? nheads - h0 : per;
        const long qo = qoff + (long)h0 * HD, ko = koff + (long)h0 * HD,
                   vo = voff + (long)h0 * HD, oo = ooff + (long)h0 * HD;
        size_t g1[3] = {(size_t)(nk + 127) / 128 * 16,
                        (size_t)(nq + 127) / 128 * 16, (size_t)nh},
               l1[3] = {16, 16, 1};
        size_t g2[3] = {256, (size_t)nq, (size_t)nh}, l2[3] = {256, 1, 1};
        size_t g3[3] = {(size_t)(HD + 127) / 128 * 16,
                        (size_t)(nq + 127) / 128 * 16, (size_t)nh};
        const double fl = 2.0 * nq * nk * HD * nh;

        ocl_run(c, kv ? K_ATTN_QK_KV : K_ATTN_QK_F32, 3, g1, l1, fl,
                4.0 * hbs * nh, ARG(nq), ARG(nk), ARG(HD), ARG(Qb), ARG(qo),
                ARG(ldq), ARG(hdl), ARG(Kb), ARG(ko), ARG(ldk), ARG(hdl),
                ARG(m->bs), ARG(zl), ARG(lds), ARG(hbs), ARG(scale), 0);
        ocl_run(c, K_ATTN_SOFTMAX, 3, g2, l2, 0, 8.0 * hbs * nh, ARG(m->bs),
                ARG(lds), ARG(hbs), ARG(nk), ARG(causal), ARG(q_pos0), 0);
        ocl_run(c, kv ? K_ATTN_PV_KV : K_ATTN_PV_F32, 3, g3, l1, fl,
                4.0 * hbs * nh, ARG(nq), ARG(HD), ARG(nk), ARG(m->bs), ARG(zl),
                ARG(lds), ARG(hbs), ARG(Vb), ARG(vo), ARG(ldk), ARG(hdl),
                ARG(O), ARG(oo), ARG(ldo), ARG(hdl), ARG(one), 0);
    }
    return ERR(m);
}

/* Run the ViT over T tiles; the hidden state [T * (np + 1), D] stays in
 * m->bx. */
static int vit_run(edcl_model *m, const float *pix, int T)
{
    edcl_ctx *c = m->c;
    const int D = m->vit_dim, P = m->patch, S = m->image_size, g = m->grid,
              np = m->npatch, Kp = 3 * P * P;
    const long R = (long)T * (np + 1);
    const float scale = 0.125f, eps = m->vit_eps;
    const int causal = 0, zero = 0, nq = np + 1, ld3 = 3 * D, kcol = D,
              vcol = 2 * D;
    const long bs = np + 1;
    float *col;
    int t, l;

    if (grow(m, &m->bx, &m->sx, R * D * 4, "vit x") ||
        grow(m, &m->bh, &m->sh, R * D * 4, "vit h") ||
        grow(m, &m->bqkv, &m->sqkv, R * 3 * D * 4, "vit qkv") ||
        grow(m, &m->bo, &m->so, R * D * 4, "vit o") ||
        grow(m, &m->bg, &m->sg, R * m->vit_inter * 4, "vit mlp"))
        return ERR(m);
    /* im2col on the host: patch (py, px) of tile t, columns (ch, ky, kx). */
    col = malloc((size_t)T * np * Kp * sizeof(float));
    if (!col) {
        err_set(&c->err, EDCL_ENOMEM, "im2col: out of memory");
        return ERR(m);
    }
    for (t = 0; t < T; t++)
        for (int py = 0; py < g; py++)
            for (int px = 0; px < g; px++) {
                float *o = col + ((size_t)t * np + py * g + px) * Kp;

                for (int ch = 0; ch < 3; ch++)
                    for (int ky = 0; ky < P; ky++)
                        memcpy(
                            o + (ch * P + ky) * P,
                            pix + (((size_t)t * 3 + ch) * S + py * P + ky) * S +
                                px * P,
                            P * sizeof(float));
            }
    /* Patches go through bo (as [T * np, Kp]) then bh. */
    if (grow(m, &m->bo, &m->so, (size_t)T * np * Kp * 4, "im2col")) {
        free(col);
        return ERR(m);
    }
    ocl_upload(c, m->bo, 0, col, (size_t)T * np * Kp * 4);
    free(col);
    op_linear(c, T * np, &m->patch_w, m->bo, Kp, m->patch_b, 0, NULL, 0, m->bh,
              D, NULL);
    {
        size_t gws[3] = {(size_t)D, (size_t)np + 1, (size_t)T};

        ocl_run(c, K_VIT_EMBED, 3, gws, NULL, 0, 0, ARG(m->bh), ARG(m->cls),
                ARG(m->pos), ARG(m->bx), ARG(np), ARG(D), 0);
    }
    dbg_record(m, "vit.embed", m->bx, 0, (int)R, D);
    for (l = 0; l < m->vit_layers && !ERR(m); l++) {
        struct vit_layer *L = &m->vl[l];
        size_t gws[3] = {(size_t)(nq + 15) / 16 * 256, (size_t)m->vit_heads,
                         (size_t)T},
               lws[3] = {256, 1, 1};
        char name[32];

        op_layernorm(c, (int)R, D, m->bx, D, m->bh, D, L->n1w, L->n1b, eps);
        op_linear(c, (int)R, &L->qkv, m->bh, D, L->qkv_b, 0, NULL, 0, m->bqkv,
                  3 * D, NULL);
        if (c->profile == EDCL_PROFILE_CPU)
            ocl_run(c, K_ATTN_VIT, 3, gws, lws, 4.0 * T * nq * nq * D,
                    4.0 * R * 4 * D, ARG(m->bqkv), ARG(ld3), ARG(bs), ARG(nq),
                    ARG(m->bqkv), ARG(m->bqkv), ARG(ld3), ARG(kcol), ARG(vcol),
                    ARG(bs), ARG(nq), ARG(m->bo), ARG(D), ARG(bs), ARG(scale),
                    ARG(causal), ARG(zero), 0);
        else
            for (int t = 0; t < T && !ERR(m); t++) {
                const long r0 = (long)t * bs;

                attn_mm(m, 0, m->bqkv, r0 * ld3, ld3, m->bqkv, r0 * ld3 + kcol,
                        m->bqkv, r0 * ld3 + vcol, ld3, nq, nq,
                        m->vit_dim / m->vit_heads, m->vit_heads, m->bo, r0 * D,
                        D, scale, 0, 0);
            }
        op_linear(c, (int)R, &L->proj, m->bo, D, L->proj_b, 0, m->bx, D, m->bx,
                  D, NULL);
        op_layernorm(c, (int)R, D, m->bx, D, m->bh, D, L->n2w, L->n2b, eps);
        op_linear(c, (int)R, &L->fc1, m->bh, D, L->fc1_b, 1, NULL, 0, m->bg,
                  m->vit_inter, NULL);
        op_linear(c, (int)R, &L->fc2, m->bg, m->vit_inter, L->fc2_b, 0, m->bx,
                  D, m->bx, D, NULL);
        snprintf(name, sizeof(name), "vit.layer.%d", l);
        if (m->debug &&
            (l == 0 || l == m->vit_layers / 2 - 1 || l == m->vit_layers - 1))
            dbg_record(m, name, m->bx, 0, (int)R, D);
    }
    return ERR(m);
}

/* Pixel shuffle and mlp1 of device rows: src holds T tiles of in_rows
 * rows (skip_cls 1 drops the first). Output host [T * tpt][dim]. */
static int project_dev(edcl_model *m, cl_mem src, int in_rows, int skip_cls,
                       int T, float *out)
{
    edcl_ctx *c = m->c;
    const int D = m->vit_dim, H = m->dim, tpt = m->tokens_per_tile, g = m->grid;
    const int rows = T * tpt;

    if (grow(m, &m->bh, &m->sh, (size_t)rows * 4 * D * 4, "shuffle") ||
        grow(m, &m->bg, &m->sg, (size_t)rows * 4 * D * 4, "shuffle ln") ||
        grow(m, &m->bo, &m->so, (size_t)rows * H * 4, "mlp1") ||
        grow(m, &m->btmp, &m->stmp, (size_t)rows * H * 4, "mlp1 out"))
        return ERR(m);
    {
        size_t gws[3] = {(size_t)4 * D, (size_t)tpt, (size_t)T};

        ocl_run(c, K_PIXEL_SHUFFLE, 3, gws, NULL, 0, 0, ARG(src), ARG(in_rows),
                ARG(skip_cls), ARG(m->bh), ARG(g), ARG(D), 0);
    }
    dbg_record(m, "proj.shuffle", m->bh, 0, rows, 4 * D);
    op_layernorm(c, rows, 4 * D, m->bh, 4 * D, m->bg, 4 * D, m->p_ln_w,
                 m->p_ln_b, 1e-5f);
    op_linear(c, rows, &m->p_l1, m->bg, 4 * D, m->p_b1, 1, NULL, 0, m->bo, H,
              NULL);
    op_linear(c, rows, &m->p_l3, m->bo, H, m->p_b3, 0, NULL, 0, m->btmp, H,
              NULL);
    ocl_finish(c);
    ocl_download(c, m->btmp, 0, out, (size_t)rows * H * 4);
    dbg_host(m, "proj.out", out, rows, H);
    return ERR(m);
}

int vit_features(edcl_model *m, const float *pix, int T, float *out)
{
    if (vit_run(m, pix, T))
        return ERR(m);
    dbg_record(m, "vit.out", m->bx, 0, T * (m->npatch + 1), m->vit_dim);
    return project_dev(m, m->bx, m->npatch + 1, 1, T, out);
}

int vit_hidden(edcl_model *m, const float *pix, int T, float *out)
{
    const int D = m->vit_dim, np = m->npatch;
    int t;

    if (vit_run(m, pix, T))
        return ERR(m);
    ocl_finish(m->c);
    for (t = 0; t < T; t++)
        ocl_download(m->c, m->bx, ((size_t)t * (np + 1) + 1) * D * 4,
                     out + (size_t)t * np * D, (size_t)np * D * 4);
    return ERR(m);
}

int project_host(edcl_model *m, const float *feat, int T, float *out)
{
    const size_t bytes = (size_t)T * m->npatch * m->vit_dim * 4;

    if (grow(m, &m->bx, &m->sx, bytes, "ms features"))
        return ERR(m);
    ocl_upload(m->c, m->bx, 0, feat, bytes);
    dbg_host(m, "vit.out", feat, T * m->npatch, m->vit_dim);
    return project_dev(m, m->bx, m->npatch, 0, T, out);
}

/* ------------------------------------------------------------------------
 * Phi-3. */

void embed_row(const edcl_model *m, int id, float *out)
{
    const uint16_t *r = m->embed + (size_t)id * m->dim;
    int i;

    for (i = 0; i < m->dim; i++)
        out[i] = bf16_to_f32(r[i]);
}

/* cos and sin [n][head_dim] for positions p0.., scaled as
 * Phi3SuScaledRotaryEmbedding (float32 arithmetic as in PyTorch). */
static void rope_table(const edcl_model *m, int p0, int n, int lng, float *cs)
{
    const int hd = m->head_dim, half = hd / 2;
    const float *ext = lng ? m->long_factor : m->short_factor;
    const double scale = (double)m->max_pos / m->orig_max_pos;
    const float sf =
        scale <= 1.0
            ? 1.0f
            : (float)sqrt(1.0 + log(scale) / log((double)m->orig_max_pos));
    float inv[64];
    int i, k;

    for (i = 0; i < half; i++) {
        const float e = (float)(2 * i) / (float)hd;

        inv[i] = 1.0f / (ext[i] * powf(m->rope_theta, e));
    }
    for (k = 0; k < n; k++)
        for (i = 0; i < half; i++) {
            const float f = inv[i] * (float)(p0 + k);

            cs[(size_t)k * hd + i] = cosf(f) * sf;
            cs[(size_t)k * hd + half + i] = sinf(f) * sf;
        }
}

static int ensure_cache(edcl_model *m, int need)
{
    edcl_ctx *c = m->c;
    const int E = m->dim;
    const size_t el = c->precision == EDCL_PRECISION_FP16 ? 2 : 4;
    int cap, l;

    if (need <= m->cap)
        return 0;
    cap = (int)round_up(need + (m->cap ? m->cap / 2 : 0), 256);
    for (l = 0; l < m->layers && !ERR(m); l++) {
        struct llm_layer *L = &m->ll[l];
        cl_mem k = ocl_alloc(c, (size_t)cap * E * el, "kv cache"),
               v = ocl_alloc(c, (size_t)cap * E * el, "kv cache");

        if (!k || !v) {
            rel(&k), rel(&v);
            return ERR(m);
        }
        if (m->npos && L->kc) {
            const long z = 0;
            size_t gws[2] = {(size_t)E, (size_t)m->npos};

            ocl_run(c, K_KV_COPY, 2, gws, NULL, 0, 0, ARG(L->kc), ARG(z),
                    ARG(k), ARG(z), ARG(m->npos), ARG(E), 0);
            ocl_run(c, K_KV_COPY, 2, gws, NULL, 0, 0, ARG(L->vc), ARG(z),
                    ARG(v), ARG(z), ARG(m->npos), ARG(E), 0);
            ocl_finish(c);
        }
        rel(&L->kc), rel(&L->vc);
        L->kc = k;
        L->vc = v;
    }
    m->cap = cap;
    return ERR(m);
}

void llm_truncate(edcl_model *m, int keep)
{
    if (keep < m->npos)
        m->npos = keep < 0 ? 0 : keep;
}

/* Last-position head: final norm and lm_head of row r of bx. */
static int head(edcl_model *m, int rows, long row0, float *logits)
{
    edcl_ctx *c = m->c;
    const int H = m->dim;

    if (grow(m, &m->blog, &m->slog, (size_t)rows * m->vocab * 4, "logits"))
        return ERR(m);
    op_rmsnorm(c, rows, H, m->bx, H, m->bh, H, m->final_norm, m->rms_eps);
    (void)row0;
    op_linear(c, rows, &m->lm_head, m->bh, H, NULL, 0, NULL, 0, m->blog,
              m->vocab, NULL);
    ocl_finish(c);
    ocl_download(c, m->blog, 0, logits, (size_t)rows * m->vocab * 4);
    return ERR(m);
}

int llm_prefill(edcl_model *m, const float *emb, int n, int total,
                float *logits)
{
    edcl_ctx *c = m->c;
    const int H = m->dim, I = m->inter, hd = m->head_dim;
    const int ch = m->prefill_chunk, nh2 = 2 * m->heads, ld3 = 3 * H;
    const int lng = total > m->orig_max_pos;
    const float scale = 1.0f / sqrtf((float)hd);
    const int causal = 1, zero = 0;
    const long zl = 0, one = 1;
    float *cs;
    int s0, l, nchunks = (n + ch - 1) / ch, k = 0;

    if (n <= 0)
        return 0;
    /* Phi3SuScaledRotaryEmbedding picks the factor set per forward call
     * from its largest position: cached keys keep theirs, as in Hugging
     * Face. */
    if (ensure_cache(m, m->npos + n) ||
        grow(m, &m->bx, &m->sx, (size_t)ch * H * 4, "x") ||
        grow(m, &m->bh, &m->sh, (size_t)ch * H * 4, "h") ||
        grow(m, &m->bqkv, &m->sqkv, (size_t)ch * 3 * H * 4, "qkv") ||
        grow(m, &m->bo, &m->so, (size_t)ch * H * 4, "attn") ||
        grow(m, &m->bg, &m->sg, (size_t)ch * I * 4, "mlp") ||
        grow(m, &m->bcs, &m->scs, (size_t)ch * hd * 4, "rope"))
        return ERR(m);
    cs = malloc((size_t)ch * hd * sizeof(float));
    for (s0 = 0; s0 < n && !ERR(m); s0 += ch, k++) {
        const int M = n - s0 < ch ? n - s0 : ch;
        const int p0 = m->npos;
        const int nk = p0 + M;
        size_t ag[3] = {(size_t)(M + 15) / 16 * 256, (size_t)m->heads, 1},
               al[3] = {256, 1, 1};
        size_t rg[3] = {(size_t)hd / 2, (size_t)nh2, (size_t)M};
        size_t kg[2] = {(size_t)H, (size_t)M};
        char stage[48];
        const long dst0 = p0;

        snprintf(stage, sizeof(stage), "prefill %d/%d", k + 1, nchunks);
        prog_report(c, (double)s0 / n, stage);
        ocl_upload(c, m->bx, 0, emb + (size_t)s0 * H, (size_t)M * H * 4);
        rope_table(m, p0, M, lng, cs);
        ocl_upload(c, m->bcs, 0, cs, (size_t)M * hd * 4);
        if (s0 == 0)
            dbg_record(m, "llm.embeds", m->bx, 0, M, H);
        for (l = 0; l < m->layers && !ERR(m); l++) {
            struct llm_layer *L = &m->ll[l];

            op_rmsnorm(c, M, H, m->bx, H, m->bh, H, L->in_norm, m->rms_eps);
            op_linear(c, M, &L->qkv, m->bh, H, NULL, 0, NULL, 0, m->bqkv, 3 * H,
                      NULL);
            ocl_run(c, K_ROPE, 3, rg, NULL, 0, 0, ARG(m->bqkv), ARG(ld3),
                    ARG(M), ARG(nh2), ARG(hd), ARG(m->bcs), 0);
            ocl_run(c, K_KV_STORE, 2, kg, NULL, 0, 0, ARG(m->bqkv), ARG(ld3),
                    ARG(M), ARG(H), ARG(L->kc), ARG(L->vc), ARG(dst0), ARG(one),
                    0);
            if (c->profile == EDCL_PROFILE_CPU)
                ocl_run(c, K_ATTN_LLM, 3, ag, al, 4.0 * M * nk * H,
                        8.0 * nk * H, ARG(m->bqkv), ARG(ld3), ARG(zl), ARG(M),
                        ARG(L->kc), ARG(L->vc), ARG(H), ARG(zero), ARG(zero),
                        ARG(zl), ARG(nk), ARG(m->bo), ARG(H), ARG(zl),
                        ARG(scale), ARG(causal), ARG(p0), 0);
            else
                attn_mm(m, 1, m->bqkv, 0, ld3, L->kc, 0, L->vc, 0, H, M, nk, hd,
                        m->heads, m->bo, 0, H, scale, 1, p0);
            op_linear(c, M, &L->o, m->bo, H, NULL, 0, m->bx, H, m->bx, H, NULL);
            op_rmsnorm(c, M, H, m->bx, H, m->bh, H, L->post_norm, m->rms_eps);
            op_linear(c, M, &L->gu, m->bh, H, NULL, ACT_SILU_GATE_HOST, NULL, 0,
                      m->bg, I, m->btmp);
            op_linear(c, M, &L->down, m->bg, I, NULL, 0, m->bx, H, m->bx, H,
                      NULL);
            if (m->debug && s0 + M == n &&
                (l == 0 || l == m->layers / 2 - 1 || l == m->layers - 1)) {
                char name[32];

                snprintf(name, sizeof(name), "llm.layer.%d", l);
                dbg_record(m, name, m->bx, (long)(M - 1) * H, 1, H);
            }
        }
        m->npos += M;
        m->rope_long = lng;
        if (s0 + M == n && logits && !ERR(m)) {
            /* Move the last row to the front for the head. */
            if (M > 1) {
                float *row = malloc((size_t)H * 4);

                ocl_finish(c);
                ocl_download(c, m->bx, (size_t)(M - 1) * H * 4, row,
                             (size_t)H * 4);
                ocl_upload(c, m->bx, 0, row, (size_t)H * 4);
                free(row);
            }
            head(m, 1, 0, logits);
            dbg_host(m, "llm.logits", logits, 1, m->vocab);
        }
    }
    free(cs);
    return ERR(m);
}

int llm_beams(edcl_model *m, int B, int smax)
{
    edcl_ctx *c = m->c;
    const size_t el = c->precision == EDCL_PRECISION_FP16 ? 2 : 4;
    const size_t bytes = (size_t)B * smax * m->dim * el;
    int l;

    if (B <= m->beams_cap && smax <= m->smax && m->ll[0].ks)
        return 0;
    for (l = 0; l < m->layers && !ERR(m); l++) {
        rel(&m->ll[l].ks), rel(&m->ll[l].vs);
        m->ll[l].ks = ocl_alloc(c, bytes, "beam cache");
        m->ll[l].vs = ocl_alloc(c, bytes, "beam cache");
    }
    m->beams_cap = B;
    m->smax = smax;
    return ERR(m);
}

int llm_decode(edcl_model *m, const int *tokens, int B, int s, float *logits)
{
    edcl_ctx *c = m->c;
    const int H = m->dim, I = m->inter, hd = m->head_dim, nh2 = 2 * m->heads;
    const int P = m->npos, S = s + 1, nk = P + S, smax = m->smax, ld3 = 3 * H,
              nsplit = (nk + c->dec_chunk - 1) / c->dec_chunk;
    const int pos = P + s, lng = pos + 1 > m->orig_max_pos;
    const float scale = 1.0f / sqrtf((float)hd);
    const long dst0 = s, dstep = smax;
    float *x, *cs;
    int b, l;

    if (B > m->beams_cap || s >= smax) {
        err_set(&c->err, EDCL_EINVAL, "decode: beam cache too small");
        return ERR(m);
    }
    if (grow(m, &m->bx, &m->sx, (size_t)B * H * 4, "x") ||
        grow(m, &m->bh, &m->sh, (size_t)B * H * 4, "h") ||
        grow(m, &m->bqkv, &m->sqkv, (size_t)B * 3 * H * 4, "qkv") ||
        grow(m, &m->bo, &m->so, (size_t)B * H * 4, "attn") ||
        grow(m, &m->bg, &m->sg, (size_t)B * I * 4, "mlp") ||
        grow(m, &m->btmp, &m->stmp, (size_t)B * 2 * I * 4, "gate") ||
        grow(m, &m->bcs, &m->scs, (size_t)B * hd * 4, "rope") ||
        grow(m, &m->bpart, &m->spart,
             (size_t)B * m->heads * nsplit * (hd + 2) * 4, "attn parts"))
        return ERR(m);
    x = malloc((size_t)B * H * 4);
    cs = malloc((size_t)B * hd * 4);
    for (b = 0; b < B; b++) {
        embed_row(m, tokens[b], x + (size_t)b * H);
        rope_table(m, pos, 1, lng, cs + (size_t)b * hd);
    }
    ocl_upload(c, m->bx, 0, x, (size_t)B * H * 4);
    ocl_upload(c, m->bcs, 0, cs, (size_t)B * hd * 4);
    free(x);
    free(cs);
    for (l = 0; l < m->layers && !ERR(m); l++) {
        struct llm_layer *L = &m->ll[l];
        size_t rg[3] = {(size_t)hd / 2, (size_t)nh2, (size_t)B};
        size_t kg[2] = {(size_t)H, (size_t)B};
        size_t dg[3] = {(size_t)nsplit * 64, (size_t)m->heads, (size_t)B},
               dl[3] = {64, 1, 1};
        size_t eg[2] = {(size_t)m->heads * 96, (size_t)B}, el[2] = {96, 1};

        op_rmsnorm(c, B, H, m->bx, H, m->bh, H, L->in_norm, m->rms_eps);
        op_linear(c, B, &L->qkv, m->bh, H, NULL, 0, NULL, 0, m->bqkv, 3 * H,
                  NULL);
        ocl_run(c, K_ROPE, 3, rg, NULL, 0, 0, ARG(m->bqkv), ARG(ld3), ARG(B),
                ARG(nh2), ARG(hd), ARG(m->bcs), 0);
        ocl_run(c, K_KV_STORE, 2, kg, NULL, 0, 0, ARG(m->bqkv), ARG(ld3),
                ARG(B), ARG(H), ARG(L->ks), ARG(L->vs), ARG(dst0), ARG(dstep),
                0);
        ocl_run(c, K_ATTN_DEC, 3, dg, dl, 4.0 * B * nk * H, 4.0 * B * nk * H,
                ARG(m->bqkv), ARG(ld3), ARG(L->kc), ARG(L->vc), ARG(P),
                ARG(L->ks), ARG(L->vs), ARG(S), ARG(smax), ARG(H), ARG(scale),
                ARG(m->bpart), ARG(nsplit), 0);
        ocl_run(c, K_ATTN_DEC_REDUCE, 2, eg, el, 0, 0, ARG(m->bpart),
                ARG(nsplit), ARG(m->heads), ARG(m->bo), ARG(H), 0);
        op_linear(c, B, &L->o, m->bo, H, NULL, 0, m->bx, H, m->bx, H, NULL);
        op_rmsnorm(c, B, H, m->bx, H, m->bh, H, L->post_norm, m->rms_eps);
        op_linear(c, B, &L->gu, m->bh, H, NULL, ACT_SILU_GATE_HOST, NULL, 0,
                  m->bg, I, m->btmp);
        op_linear(c, B, &L->down, m->bg, I, NULL, 0, m->bx, H, m->bx, H, NULL);
    }
    return head(m, B, 0, logits);
}

int llm_reorder(edcl_model *m, const int *src, int B, int s)
{
    edcl_ctx *c = m->c;
    const int E = m->dim;
    const size_t el = c->precision == EDCL_PRECISION_FP16 ? 2 : 4;
    int identity = 1, b, l;

    for (b = 0; b < B; b++)
        if (src[b] != b)
            identity = 0;
    if (identity || s == 0)
        return 0;
    for (l = 0; l < m->layers && !ERR(m); l++) {
        struct llm_layer *L = &m->ll[l];
        cl_mem nk = ocl_alloc(c, (size_t)B * m->smax * E * el, "reorder"),
               nv = ocl_alloc(c, (size_t)B * m->smax * E * el, "reorder");

        for (b = 0; b < B && nk && nv; b++) {
            const long s0 = (long)src[b] * m->smax, d0 = (long)b * m->smax;
            size_t gws[2] = {(size_t)E, (size_t)s};

            ocl_run(c, K_KV_COPY, 2, gws, NULL, 0, 0, ARG(L->ks), ARG(s0),
                    ARG(nk), ARG(d0), ARG(s), ARG(E), 0);
            ocl_run(c, K_KV_COPY, 2, gws, NULL, 0, 0, ARG(L->vs), ARG(s0),
                    ARG(nv), ARG(d0), ARG(s), ARG(E), 0);
        }
        rel(&L->ks), rel(&L->vs);
        L->ks = nk;
        L->vs = nv;
    }
    return ERR(m);
}

int llm_commit(edcl_model *m, int b, int n)
{
    edcl_ctx *c = m->c;
    const int E = m->dim;
    int l;

    if (n <= 0)
        return 0;
    if (ensure_cache(m, m->npos + n))
        return ERR(m);
    for (l = 0; l < m->layers && !ERR(m); l++) {
        struct llm_layer *L = &m->ll[l];
        const long s0 = (long)b * m->smax, d0 = m->npos;
        size_t gws[2] = {(size_t)E, (size_t)n};

        ocl_run(c, K_KV_COPY, 2, gws, NULL, 0, 0, ARG(L->ks), ARG(s0),
                ARG(L->kc), ARG(d0), ARG(n), ARG(E), 0);
        ocl_run(c, K_KV_COPY, 2, gws, NULL, 0, 0, ARG(L->vs), ARG(s0),
                ARG(L->vc), ARG(d0), ARG(n), ARG(E), 0);
    }
    m->npos += n;
    return ERR(m);
}
