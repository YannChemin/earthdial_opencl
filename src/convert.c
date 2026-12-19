/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Convert an EarthDial Hugging Face directory (safetensors
 *             shards, config, tokenizer.model) into one .edcl file:
 *             "EDCL0001", a little-endian uint64 header length, a JSON
 *             header (configs, tokenizer, tensor table), then 256-byte
 *             aligned tensor blobs at absolute file offsets.
 *
 *             Transformations, all recorded in the header:
 *             - ViT LayerScale folded: attn.proj and mlp.fc2 weight rows
 *               and biases multiplied by ls1 / ls2, which are dropped;
 *             - patch_embedding.weight [D, 3, 14, 14] stored as [D, 588];
 *             - mlp.gate_up_proj rows interleaved by fours (4 gate rows,
 *               then the 4 matching up rows) for the fused SiLU gate;
 *             - LLM linear layers and lm_head in Q8_0, Q4_0 or bf16;
 *               embed_tokens in bf16 (kept on the host); ViT and mlp1
 *               matrices in bf16 (f32 in the bf16 file, which is then the
 *               exact reference); vectors in f32.
 *             tools/edcl-convert.py is the reference implementation.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "internal.h"
#include "json.h"
#include "quant.h"

#define EDCL_MAGIC "EDCL0001"
#define ALIGN 256

struct src_tensor {
    char *name;
    int dtype; /* 0 bf16, 1 f16, 2 f32. */
    int ndim;
    long shape[4];
    const uint8_t *data;
    size_t nbytes;
};

struct shard {
    int fd;
    uint8_t *map;
    size_t size;
};

struct conv {
    struct src_tensor *t;
    int nt;
    struct shard sh[16];
    int nsh;
    struct edcl_err e;
};

static char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    char *buf;
    long n;

    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = malloc(n + 1);
    if (buf && fread(buf, 1, n, f) != (size_t)n) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    if (buf) {
        buf[n] = '\0';
        if (len)
            *len = n;
    }
    return buf;
}

static int add_shard(struct conv *cv, const char *path)
{
    struct shard *s = &cv->sh[cv->nsh];
    struct json *h;
    struct stat st;
    uint64_t hl;
    char jerr[256];
    int i;

    if (cv->nsh >= 16) {
        err_set(&cv->e, EDCL_EFORMAT, "too many shards");
        return -1;
    }
    s->fd = open(path, O_RDONLY);
    if (s->fd < 0 || fstat(s->fd, &st) < 0) {
        err_set(&cv->e, EDCL_EIO, "%s: %s", path, strerror(errno));
        return -1;
    }
    s->size = st.st_size;
    s->map = mmap(NULL, s->size, PROT_READ, MAP_SHARED, s->fd, 0);
    if (s->map == MAP_FAILED) {
        err_set(&cv->e, EDCL_EIO, "%s: mmap: %s", path, strerror(errno));
        close(s->fd);
        return -1;
    }
    cv->nsh++;
    memcpy(&hl, s->map, 8);
    if (hl + 8 > s->size) {
        err_set(&cv->e, EDCL_EFORMAT, "%s: truncated safetensors header", path);
        return -1;
    }
    h = json_parse((const char *)s->map + 8, hl, jerr, sizeof(jerr));
    if (!h) {
        err_set(&cv->e, EDCL_EFORMAT, "%s: %s", path, jerr);
        return -1;
    }
    for (i = 0; i < h->n; i++) {
        struct json *v = h->items[i], *sh, *off;
        const char *dt;
        struct src_tensor *t;
        int d;

        if (strcmp(h->keys[i], "__metadata__") == 0)
            continue;
        cv->t = realloc(cv->t, (cv->nt + 1) * sizeof(*cv->t));
        t = &cv->t[cv->nt++];
        memset(t, 0, sizeof(*t));
        t->name = strdup(h->keys[i]);
        dt = json_str(json_get(v, "dtype"), "");
        t->dtype = !strcmp(dt, "BF16")  ? 0
                   : !strcmp(dt, "F16") ? 1
                   : !strcmp(dt, "F32") ? 2
                                        : -1;
        sh = json_get(v, "shape");
        off = json_get(v, "data_offsets");
        if (t->dtype < 0 || !sh || !off || off->n != 2 || sh->n > 4) {
            err_set(&cv->e, EDCL_EFORMAT, "%s: tensor %s: unsupported entry",
                    path, t->name);
            json_free(h);
            return -1;
        }
        t->ndim = sh->n;
        for (d = 0; d < sh->n; d++)
            t->shape[d] = (long)sh->items[d]->num;
        t->data = s->map + 8 + hl + (size_t)off->items[0]->num;
        t->nbytes = (size_t)(off->items[1]->num - off->items[0]->num);
        if (8 + hl + (size_t)off->items[1]->num > s->size) {
            err_set(&cv->e, EDCL_EFORMAT,
                    "%s: tensor %s lies past the end of the file (incomplete "
                    "download?)",
                    path, t->name);
            json_free(h);
            return -1;
        }
    }
    json_free(h);
    return 0;
}

static const struct src_tensor *find(const struct conv *cv, const char *name)
{
    int i;

    for (i = 0; i < cv->nt; i++)
        if (strcmp(cv->t[i].name, name) == 0)
            return &cv->t[i];
    return NULL;
}

static long numel(const struct src_tensor *t)
{
    long n = 1;
    int d;

    for (d = 0; d < t->ndim; d++)
        n *= t->shape[d];
    return n;
}

static void to_f32(const struct src_tensor *t, float *out)
{
    const long n = numel(t);
    long i;

    if (t->dtype == 2)
        memcpy(out, t->data, n * 4);
    else if (t->dtype == 0) {
        const uint16_t *p = (const uint16_t *)t->data;
        for (i = 0; i < n; i++)
            out[i] = bf16_to_f32(p[i]);
    }
    else {
        const uint16_t *p = (const uint16_t *)t->data;
        for (i = 0; i < n; i++)
            out[i] = half_to_f32(p[i]);
    }
}

static int ends_with(const char *s, const char *suf)
{
    size_t a = strlen(s), b = strlen(suf);

    return a >= b && strcmp(s + a - b, suf) == 0;
}

static int starts_with(const char *s, const char *pre)
{
    return strncmp(s, pre, strlen(pre)) == 0;
}

/* Output type of a source tensor. */
static enum wtype out_type(const struct src_tensor *t, edcl_weights w)
{
    const int is_matrix = t->ndim >= 2 && ends_with(t->name, ".weight");

    if (!is_matrix || strstr(t->name, "norm") ||
        strstr(t->name, "position_embedding") ||
        strstr(t->name, "class_embedding"))
        return W_F32;
    if (starts_with(t->name, "language_model.")) {
        if (strstr(t->name, "embed_tokens"))
            return W_BF16;
        return w == EDCL_WEIGHTS_Q8   ? W_Q8
               : w == EDCL_WEIGHTS_Q4 ? W_Q4
                                      : W_BF16;
    }
    return w == EDCL_WEIGHTS_BF16 ? W_F32 : W_BF16;
}

static const char *const wtype_name[] = {"f32", "bf16", "q8_0", "q4_0", "f16"};

/* Minimal protobuf reader for sentencepiece_model.proto. */
struct pb {
    const uint8_t *p, *end;
};

static int pb_varint(struct pb *b, uint64_t *v)
{
    int shift = 0;

    *v = 0;
    while (b->p < b->end && shift < 64) {
        uint8_t c = *b->p++;

        *v |= (uint64_t)(c & 0x7f) << shift;
        if (!(c & 0x80))
            return 1;
        shift += 7;
    }
    return 0;
}

/* Next field: number, wire type, and for length-delimited the bytes. */
static int pb_next(struct pb *b, int *field, int *wt, uint64_t *v,
                   struct pb *sub)
{
    uint64_t key;

    if (b->p >= b->end || !pb_varint(b, &key))
        return 0;
    *field = (int)(key >> 3);
    *wt = (int)(key & 7);
    switch (*wt) {
    case 0:
        return pb_varint(b, v);
    case 1:
        if (b->end - b->p < 8)
            return 0;
        memcpy(v, b->p, 8);
        b->p += 8;
        return 1;
    case 5: {
        uint32_t x;

        if (b->end - b->p < 4)
            return 0;
        memcpy(&x, b->p, 4);
        *v = x;
        b->p += 4;
        return 1;
    }
    case 2:
        if (!pb_varint(b, v) || (uint64_t)(b->end - b->p) < *v)
            return 0;
        sub->p = b->p;
        sub->end = b->p + *v;
        b->p += *v;
        return 1;
    default:
        return 0;
    }
}

/* Tokenizer JSON object from tokenizer.model. */
static int tokenizer_json(const char *path, struct sbuf *out,
                          struct edcl_err *e)
{
    size_t len;
    char *buf = slurp(path, &len);
    struct pb b, sub;
    struct sbuf pieces, scores, types;
    int field, wt, n = 0, byte_fallback = 0, add_dummy = 1, remove_ws = 1,
                   escape_ws = 1, model_type = 1, charsmap = 0;
    char norm_name[64] = "";
    uint64_t v;

    if (!buf) {
        err_set(e, EDCL_EMISSING, "%s: %s", path, strerror(errno));
        return -1;
    }
    sb_init(&pieces);
    sb_init(&scores);
    sb_init(&types);
    b.p = (const uint8_t *)buf;
    b.end = b.p + len;
    while (pb_next(&b, &field, &wt, &v, &sub)) {
        if (field == 1 && wt == 2) {
            struct pb s = sub, x;
            const char *piece = "";
            size_t plen = 0;
            float score = 0;
            int type = 1;

            while (pb_next(&s, &field, &wt, &v, &x)) {
                if (field == 1 && wt == 2) {
                    piece = (const char *)x.p;
                    plen = x.end - x.p;
                }
                else if (field == 2 && wt == 5) {
                    uint32_t u = (uint32_t)v;
                    memcpy(&score, &u, 4);
                }
                else if (field == 3 && wt == 0)
                    type = (int)v;
            }
            sb_puts(&pieces, n ? "," : "");
            sb_jstr(&pieces, piece, plen);
            sb_printf(&scores, "%s%.9g", n ? "," : "", score);
            sb_printf(&types, "%s%d", n ? "," : "", type);
            n++;
        }
        else if (field == 2 && wt == 2) { /* TrainerSpec. */
            struct pb s = sub, x;

            while (pb_next(&s, &field, &wt, &v, &x)) {
                if (field == 3 && wt == 0)
                    model_type = (int)v;
                else if (field == 35 && wt == 0)
                    byte_fallback = (int)v;
            }
        }
        else if (field == 3 && wt == 2) { /* NormalizerSpec. */
            struct pb s = sub, x;

            while (pb_next(&s, &field, &wt, &v, &x)) {
                if (field == 1 && wt == 2)
                    snprintf(norm_name, sizeof(norm_name), "%.*s",
                             (int)(x.end - x.p), (const char *)x.p);
                else if (field == 2 && wt == 2)
                    charsmap = x.end > x.p;
                else if (field == 3 && wt == 0)
                    add_dummy = (int)v;
                else if (field == 4 && wt == 0)
                    remove_ws = (int)v;
                else if (field == 5 && wt == 0)
                    escape_ws = (int)v;
            }
        }
    }
    free(buf);
    if (n == 0) {
        err_set(e, EDCL_EFORMAT, "%s: no sentencepiece pieces", path);
        sb_free(&pieces), sb_free(&scores), sb_free(&types);
        return -1;
    }
    sb_printf(out,
              "{\"model_type\":%d,\"byte_fallback\":%d,\"add_dummy_prefix\":%"
              "d,\"remove_extra_whitespaces\":%d,\"escape_whitespaces\":%d,"
              "\"precompiled_charsmap\":%d,\"normalizer\":\"%s\",\"pieces\":[",
              model_type, byte_fallback, add_dummy, remove_ws, escape_ws,
              charsmap, norm_name);
    sb_add(out, pieces.p, pieces.len);
    sb_puts(out, "],\"scores\":[");
    sb_add(out, scores.p, scores.len);
    sb_puts(out, "],\"types\":[");
    sb_add(out, types.p, types.len);
    sb_puts(out, "]}");
    sb_free(&pieces), sb_free(&scores), sb_free(&types);
    return 0;
}

/* Append the raw text of a JSON file (validated), or null. */
static int add_json_file(struct sbuf *h, const char *key, const char *dir,
                         const char *file, int required, struct edcl_err *e)
{
    char path[4096], jerr[256];
    size_t len;
    char *txt;
    struct json *j;

    snprintf(path, sizeof(path), "%s/%s", dir, file);
    txt = slurp(path, &len);
    sb_printf(h, ",\"%s\":", key);
    if (!txt) {
        if (required) {
            err_set(e, EDCL_EMISSING, "%s: %s", path, strerror(errno));
            return -1;
        }
        sb_puts(h, "null");
        return 0;
    }
    j = json_parse(txt, len, jerr, sizeof(jerr));
    if (!j) {
        err_set(e, EDCL_EFORMAT, "%s: %s", path, jerr);
        free(txt);
        return -1;
    }
    json_free(j);
    sb_add(h, txt, len);
    free(txt);
    return 0;
}

struct otensor {
    const struct src_tensor *src;
    enum wtype type;
    long rows, cols; /* 2D view; vectors: rows 1. */
    int ndim;
    long shape[4];
    uint64_t off, nbytes, soff, sbytes;
};

static int write_all(int fd, const void *p, size_t n, struct edcl_err *e)
{
    const uint8_t *b = p;

    while (n) {
        ssize_t w = write(fd, b, n > (1 << 30) ? (1 << 30) : n);

        if (w <= 0) {
            err_set(e, EDCL_EIO, "write: %s", strerror(errno));
            return -1;
        }
        b += w;
        n -= w;
    }
    return 0;
}

static int pad_to(int fd, uint64_t *pos, uint64_t target, struct edcl_err *e)
{
    static const uint8_t z[ALIGN];

    while (*pos < target) {
        size_t n = target - *pos > ALIGN ? ALIGN : target - *pos;

        if (write_all(fd, z, n, e))
            return -1;
        *pos += n;
    }
    return 0;
}

/* LayerScale vector of a folded tensor, or NULL. */
static const struct src_tensor *ls_of(const struct conv *cv, const char *name)
{
    char buf[256];
    const char *p;

    if ((p = strstr(name, ".attn.proj."))) {
        snprintf(buf, sizeof(buf), "%.*s.ls1", (int)(p - name), name);
        return find(cv, buf);
    }
    if ((p = strstr(name, ".mlp.fc2."))) {
        snprintf(buf, sizeof(buf), "%.*s.ls2", (int)(p - name), name);
        return find(cv, buf);
    }
    return NULL;
}

static int cmp_name(const void *a, const void *b)
{
    return strcmp(((const struct src_tensor *)a)->name,
                  ((const struct src_tensor *)b)->name);
}

int edcl_convert(const char *dir, const char *out_path, edcl_weights w,
                 edcl_progress_fn progress, void *user, char *err,
                 size_t errlen)
{
    struct conv cv;
    struct sbuf h;
    struct otensor *ot = NULL;
    char path[4096], tmp[4200];
    uint64_t pos, hlen, total = 0, done = 0;
    int i, no = 0, fd = -1, rc = 0;
    float *buf = NULL;

    memset(&cv, 0, sizeof(cv));
    sb_init(&h);

    /* Shards: from the index, else model.safetensors. */
    snprintf(path, sizeof(path), "%s/model.safetensors.index.json", dir);
    {
        size_t len;
        char *txt = slurp(path, &len), jerr[256];

        if (txt) {
            struct json *j = json_parse(txt, len, jerr, sizeof(jerr)), *wm;
            char *files[16];
            int nf = 0, k;

            free(txt);
            wm = json_get(j, "weight_map");
            for (i = 0; wm && i < wm->n; i++) {
                const char *f = json_str(wm->items[i], "");

                for (k = 0; k < nf && strcmp(files[k], f); k++)
                    ;
                if (k == nf && nf < 16)
                    files[nf++] = strdup(f);
            }
            for (k = 0; k < nf; k++) {
                if (!cv.e.code) {
                    snprintf(path, sizeof(path), "%s/%s", dir, files[k]);
                    add_shard(&cv, path);
                }
                free(files[k]);
            }
            json_free(j);
            if (!nf)
                err_set(&cv.e, EDCL_EFORMAT,
                        "%s/model.safetensors.index.json: "
                        "no weight_map",
                        dir);
        }
        else {
            snprintf(path, sizeof(path), "%s/model.safetensors", dir);
            add_shard(&cv, path);
        }
    }
    if (cv.e.code)
        goto done;
    qsort(cv.t, cv.nt, sizeof(*cv.t), cmp_name);

    /* Output table. */
    ot = calloc(cv.nt, sizeof(*ot));
    for (i = 0; i < cv.nt; i++) {
        const struct src_tensor *t = &cv.t[i];
        struct otensor *o = &ot[no];
        int d;

        if (ends_with(t->name, ".ls1") || ends_with(t->name, ".ls2"))
            continue;
        o->src = t;
        o->type = out_type(t, w);
        o->ndim = t->ndim;
        memcpy(o->shape, t->shape, sizeof(o->shape));
        if (strstr(t->name, "patch_embedding.weight") && t->ndim == 4) {
            o->ndim = 2;
            o->shape[1] = t->shape[1] * t->shape[2] * t->shape[3];
        }
        o->rows = o->ndim >= 2 ? o->shape[0] : 1;
        o->cols = 1;
        for (d = o->ndim >= 2 ? 1 : 0; d < o->ndim; d++)
            o->cols *= o->shape[d];
        if ((o->type == W_Q8 || o->type == W_Q4) && o->cols % 32) {
            o->type = W_BF16;
        }
        if (strstr(t->name, "gate_up_proj") && o->rows % 8) {
            err_set(&cv.e, EDCL_EFORMAT, "%s: rows not a multiple of 8",
                    t->name);
            goto done;
        }
        if (o->type == W_F32)
            o->nbytes = o->rows * o->cols * 4;
        else if (o->type == W_BF16)
            o->nbytes = o->rows * o->cols * 2;
        else {
            o->nbytes = o->rows * o->cols / (o->type == W_Q8 ? 1 : 2);
            o->sbytes = o->rows * (o->cols / 32) * 2;
        }
        no++;
    }

    /* Header. */
    sb_printf(&h, "{\"format\":1,\"weights\":\"%s\",\"source\":",
              edcl_weights_name(w));
    sb_jstr(&h, dir, strlen(dir));
    sb_puts(&h, ",\"transforms\":[\"ls_folded\",\"patch_embed_2d\","
                "\"gate_up_interleave4\"]");
    if (add_json_file(&h, "config", dir, "config.json", 1, &cv.e) ||
        add_json_file(&h, "generation_config", dir, "generation_config.json", 0,
                      &cv.e) ||
        add_json_file(&h, "tokenizer_config", dir, "tokenizer_config.json", 0,
                      &cv.e) ||
        add_json_file(&h, "added_tokens", dir, "added_tokens.json", 1, &cv.e) ||
        add_json_file(&h, "special_tokens_map", dir, "special_tokens_map.json",
                      0, &cv.e))
        goto done;
    sb_puts(&h, ",\"tokenizer\":");
    snprintf(path, sizeof(path), "%s/tokenizer.model", dir);
    if (tokenizer_json(path, &h, &cv.e))
        goto done;
    /* Offsets need the header size: lay out the data after a generous
     * estimate of the tensor table, then pad the header to it. */
    {
        uint64_t table = (uint64_t)no * 256 + 64, data0;

        data0 = round_up(8 + 8 + h.len + table + 32, ALIGN);
        pos = data0;
        for (i = 0; i < no; i++) {
            ot[i].off = pos;
            pos = round_up(pos + ot[i].nbytes, ALIGN);
            if (ot[i].sbytes) {
                ot[i].soff = pos;
                pos = round_up(pos + ot[i].sbytes, ALIGN);
            }
            total += ot[i].nbytes + ot[i].sbytes;
        }
        sb_puts(&h, ",\"tensors\":[");
        for (i = 0; i < no; i++) {
            int d;

            sb_printf(&h, "%s{\"name\":\"%s\",\"dtype\":\"%s\",\"shape\":[",
                      i ? "," : "", ot[i].src->name, wtype_name[ot[i].type]);
            for (d = 0; d < ot[i].ndim; d++)
                sb_printf(&h, "%s%ld", d ? "," : "", ot[i].shape[d]);
            sb_printf(&h, "],\"offset\":%llu,\"nbytes\":%llu",
                      (unsigned long long)ot[i].off,
                      (unsigned long long)ot[i].nbytes);
            if (ot[i].sbytes)
                sb_printf(&h, ",\"soffset\":%llu,\"sbytes\":%llu",
                          (unsigned long long)ot[i].soff,
                          (unsigned long long)ot[i].sbytes);
            sb_puts(&h, "}");
        }
        sb_puts(&h, "]}");
        if (16 + h.len > data0) {
            err_set(&cv.e, EDCL_EFORMAT, "header larger than planned");
            goto done;
        }
        while (16 + h.len < data0)
            sb_add(&h, " ", 1);
    }

    /* Data, written to <out>.part then renamed. */
    snprintf(tmp, sizeof(tmp), "%s.part", out_path);
    fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        err_set(&cv.e, EDCL_EIO, "%s: %s", tmp, strerror(errno));
        goto done;
    }
    hlen = h.len;
    if (write_all(fd, EDCL_MAGIC, 8, &cv.e) || write_all(fd, &hlen, 8, &cv.e) ||
        write_all(fd, h.p, h.len, &cv.e))
        goto done;
    pos = 16 + h.len;
    for (i = 0; i < no; i++) {
        struct otensor *o = &ot[i];
        const struct src_tensor *ls = ls_of(&cv, o->src->name);
        const long n = o->rows * o->cols;
        uint8_t *enc;
        long r;

        buf = realloc(buf, n * sizeof(float));
        if (!buf) {
            err_set(&cv.e, EDCL_ENOMEM, "out of memory (%s)", o->src->name);
            goto done;
        }
        to_f32(o->src, buf);
        if (ls) {
            float *lv = malloc(numel(ls) * sizeof(float));

            to_f32(ls, lv);
            if (numel(ls) != o->rows * (o->ndim == 1 ? o->cols : 1) &&
                numel(ls) != o->rows) {
                free(lv);
                err_set(&cv.e, EDCL_EFORMAT, "%s: LayerScale size mismatch",
                        o->src->name);
                goto done;
            }
            if (o->ndim == 1)
                for (r = 0; r < n; r++)
                    buf[r] *= lv[r];
            else
                for (r = 0; r < o->rows; r++) {
                    long c;
                    for (c = 0; c < o->cols; c++)
                        buf[r * o->cols + c] *= lv[r];
                }
            free(lv);
        }
        if (strstr(o->src->name, "gate_up_proj") && o->ndim == 2) {
            const long half = o->rows / 2, C = o->cols;
            float *p = malloc(n * sizeof(float));

            for (r = 0; r < o->rows; r++) {
                const long b = r / 8, j = r % 8;
                const long src = j < 4 ? b * 4 + j : half + b * 4 + (j - 4);

                memcpy(p + r * C, buf + src * C, C * sizeof(float));
            }
            free(buf);
            buf = p;
        }
        if (pad_to(fd, &pos, o->off, &cv.e))
            goto done;
        enc = malloc(o->nbytes + o->sbytes + 1);
        if (!enc) {
            err_set(&cv.e, EDCL_ENOMEM, "out of memory (%s)", o->src->name);
            goto done;
        }
        if (o->type == W_F32)
            memcpy(enc, buf, o->nbytes);
        else if (o->type == W_BF16) {
            uint16_t *q = (uint16_t *)enc;
#pragma omp parallel for
            for (r = 0; r < n; r++)
                q[r] = f32_to_bf16(buf[r]);
        }
        else {
            const long qb = o->type == W_Q8 ? o->cols : o->cols / 2;
            uint16_t *s = (uint16_t *)(enc + o->nbytes);
#pragma omp parallel for
            for (r = 0; r < o->rows; r++) {
                if (o->type == W_Q8)
                    quant_q8_row(buf + r * o->cols, o->cols,
                                 (int8_t *)enc + r * qb,
                                 s + r * (o->cols / 32));
                else
                    quant_q4_row(buf + r * o->cols, o->cols, enc + r * qb,
                                 s + r * (o->cols / 32));
            }
        }
        if (write_all(fd, enc, o->nbytes, &cv.e)) {
            free(enc);
            goto done;
        }
        pos += o->nbytes;
        if (o->sbytes) {
            if (pad_to(fd, &pos, o->soff, &cv.e) ||
                write_all(fd, enc + o->nbytes, o->sbytes, &cv.e)) {
                free(enc);
                goto done;
            }
            pos += o->sbytes;
        }
        free(enc);
        done += o->nbytes + o->sbytes;
        if (progress)
            progress(user, total ? (double)done / total : 1.0, "convert");
    }
    if (fsync(fd) < 0 || close(fd) < 0) {
        fd = -1;
        err_set(&cv.e, EDCL_EIO, "%s: %s", tmp, strerror(errno));
        goto done;
    }
    fd = -1;
    if (rename(tmp, out_path) < 0)
        err_set(&cv.e, EDCL_EIO, "rename to %s: %s", out_path, strerror(errno));

done:
    if (fd >= 0) {
        close(fd);
        unlink(tmp);
    }
    rc = cv.e.code;
    if (rc)
        err_out(&cv.e, err, errlen);
    free(buf);
    free(ot);
    sb_free(&h);
    for (i = 0; i < cv.nt; i++)
        free(cv.t[i].name);
    free(cv.t);
    for (i = 0; i < cv.nsh; i++) {
        munmap(cv.sh[i].map, cv.sh[i].size);
        close(cv.sh[i].fd);
    }
    return rc;
}
