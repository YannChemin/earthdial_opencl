/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    .edcl reader (mmap, JSON header, tensor table), the models
 *             directory and the weight status of a variant.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "internal.h"
#include "json.h"

int edcl_weights_parse(const char *s)
{
    if (!s)
        return -1;
    if (!strcasecmp(s, "q8") || !strcasecmp(s, "q8_0"))
        return EDCL_WEIGHTS_Q8;
    if (!strcasecmp(s, "q4") || !strcasecmp(s, "q4_0"))
        return EDCL_WEIGHTS_Q4;
    if (!strcasecmp(s, "bf16") || !strcasecmp(s, "f16"))
        return EDCL_WEIGHTS_BF16;
    return -1;
}

const char *edcl_weights_name(edcl_weights w)
{
    return w == EDCL_WEIGHTS_Q8 ? "q8" : w == EDCL_WEIGHTS_Q4 ? "q4" : "bf16";
}

int edcl_default_models_dir(char *buf, size_t len)
{
    const char *e = getenv("EDCL_MODELS"), *home = getenv("HOME");

    if (e && *e)
        snprintf(buf, len, "%s", e);
    else if (home && *home)
        snprintf(buf, len, "%s/models/earthdial", home);
    else
        return EDCL_EINVAL;
    return EDCL_OK;
}

/* Directory of a variant's Hugging Face files. */
int variant_dir(const char *variant, char *buf, size_t len)
{
    char root[3072];

    if (edcl_default_models_dir(root, sizeof(root)))
        return EDCL_EINVAL;
    snprintf(buf, len, "%s/EarthDial_4B_%s", root, variant);
    return EDCL_OK;
}

int edcl_model_path(const char *variant, edcl_weights w, char *buf, size_t len)
{
    char dir[3584];

    if (variant_dir(variant, dir, sizeof(dir)))
        return EDCL_EINVAL;
    snprintf(buf, len, "%s/%s-%s.edcl", dir, variant, edcl_weights_name(w));
    return EDCL_OK;
}

/* 1 when the safetensors listed by the index (or model.safetensors) are
 * present with the sizes their headers announce. */
int safetensors_complete(const char *dir)
{
    char path[4096];
    FILE *f;
    long n;
    char *txt;
    struct json *j, *wm;
    int i, ok = 1;

    snprintf(path, sizeof(path), "%s/model.safetensors.index.json", dir);
    if (!(f = fopen(path, "rb")))
        return 0;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    txt = malloc(n + 1);
    if (!txt || fread(txt, 1, n, f) != (size_t)n) {
        fclose(f);
        free(txt);
        return 0;
    }
    fclose(f);
    j = json_parse(txt, n, NULL, 0);
    free(txt);
    wm = json_get(j, "weight_map");
    for (i = 0; ok && wm && i < wm->n; i++) {
        struct stat st;
        uint64_t hl, end = 0;
        int fd, k;
        char *hdr;
        struct json *h;

        snprintf(path, sizeof(path), "%s/%s", dir, json_str(wm->items[i], ""));
        if ((fd = open(path, O_RDONLY)) < 0 || fstat(fd, &st) < 0 ||
            read(fd, &hl, 8) != 8 || hl > 100000000) {
            ok = 0;
            if (fd >= 0)
                close(fd);
            break;
        }
        hdr = malloc(hl);
        if (!hdr || read(fd, hdr, hl) != (ssize_t)hl) {
            free(hdr);
            close(fd);
            ok = 0;
            break;
        }
        close(fd);
        h = json_parse(hdr, hl, NULL, 0);
        free(hdr);
        for (k = 0; h && k < h->n; k++) {
            struct json *o = json_get(h->items[k], "data_offsets");

            if (o && o->n == 2 && o->items[1]->num > end)
                end = (uint64_t)o->items[1]->num;
        }
        json_free(h);
        if ((uint64_t)st.st_size != 8 + hl + end)
            ok = 0;
    }
    if (!wm)
        ok = 0;
    json_free(j);
    if (ok) {
        static const char *const need[] = {"config.json", "tokenizer.model",
                                           "added_tokens.json"};

        for (i = 0; i < 3; i++) {
            snprintf(path, sizeof(path), "%s/%s", dir, need[i]);
            if (access(path, R_OK))
                ok = 0;
        }
    }
    return ok;
}

int edcl_weights_status(const char *variant, edcl_weights w,
                        edcl_status *status)
{
    char path[4096], dir[3584];

    if (edcl_model_path(variant, w, path, sizeof(path)) ||
        variant_dir(variant, dir, sizeof(dir)))
        return EDCL_EINVAL;
    if (access(path, R_OK) == 0)
        *status = EDCL_STATUS_PRESENT;
    else if (safetensors_complete(dir))
        *status = EDCL_STATUS_UNCONVERTED;
    else
        *status = EDCL_STATUS_MISSING;
    return EDCL_OK;
}

static enum wtype parse_dtype(const char *s)
{
    if (!strcmp(s, "bf16"))
        return W_BF16;
    if (!strcmp(s, "q8_0"))
        return W_Q8;
    if (!strcmp(s, "q4_0"))
        return W_Q4;
    if (!strcmp(s, "f16"))
        return W_F16;
    return W_F32;
}

int wfile_open(struct wfile *f, const char *path, struct edcl_err *e)
{
    struct stat st;
    uint64_t hl;
    char jerr[256];
    struct json *ts;
    int i;

    memset(f, 0, sizeof(*f));
    f->fd = open(path, O_RDONLY);
    if (f->fd < 0 || fstat(f->fd, &st) < 0) {
        err_set(e, EDCL_EMISSING, "%s: %s", path, strerror(errno));
        if (f->fd >= 0)
            close(f->fd);
        return e->code;
    }
    f->size = st.st_size;
    f->map = mmap(NULL, f->size, PROT_READ, MAP_SHARED, f->fd, 0);
    if (f->map == MAP_FAILED) {
        err_set(e, EDCL_EIO, "%s: mmap: %s", path, strerror(errno));
        close(f->fd);
        return e->code;
    }
    if (f->size < 16 || memcmp(f->map, "EDCL0001", 8)) {
        err_set(e, EDCL_EFORMAT, "%s: not an .edcl file", path);
        wfile_close(f);
        return e->code;
    }
    memcpy(&hl, f->map + 8, 8);
    if (16 + hl > f->size) {
        err_set(e, EDCL_EFORMAT, "%s: truncated header", path);
        wfile_close(f);
        return e->code;
    }
    f->root = json_parse((const char *)f->map + 16, hl, jerr, sizeof(jerr));
    if (!f->root) {
        err_set(e, EDCL_EFORMAT, "%s: %s", path, jerr);
        wfile_close(f);
        return e->code;
    }
    ts = json_get(f->root, "tensors");
    f->nt = ts ? ts->n : 0;
    f->t = calloc(f->nt ? f->nt : 1, sizeof(*f->t));
    for (i = 0; i < f->nt; i++) {
        struct json *o = ts->items[i], *sh = json_get(o, "shape");
        struct tensor *t = &f->t[i];
        int d;

        snprintf(t->name, sizeof(t->name), "%s",
                 json_str(json_get(o, "name"), ""));
        t->type = parse_dtype(json_str(json_get(o, "dtype"), "f32"));
        t->ndim = sh ? sh->n : 0;
        for (d = 0; d < t->ndim && d < 4; d++)
            t->shape[d] = (long)sh->items[d]->num;
        t->offset = (uint64_t)json_num(json_get(o, "offset"), 0);
        t->nbytes = (uint64_t)json_num(json_get(o, "nbytes"), 0);
        t->soffset = (uint64_t)json_num(json_get(o, "soffset"), 0);
        t->sbytes = (uint64_t)json_num(json_get(o, "sbytes"), 0);
        if (t->offset + t->nbytes > f->size ||
            t->soffset + t->sbytes > f->size) {
            err_set(e, EDCL_EFORMAT, "%s: tensor %s past the end of the file",
                    path, t->name);
            wfile_close(f);
            return e->code;
        }
    }
    return EDCL_OK;
}

void wfile_close(struct wfile *f)
{
    if (f->map && f->map != MAP_FAILED)
        munmap((void *)f->map, f->size);
    if (f->fd > 0)
        close(f->fd);
    json_free(f->root);
    free(f->t);
    memset(f, 0, sizeof(*f));
}

const struct tensor *wfile_find(const struct wfile *f, const char *name)
{
    int i;

    for (i = 0; i < f->nt; i++)
        if (strcmp(f->t[i].name, name) == 0)
            return &f->t[i];
    return NULL;
}
