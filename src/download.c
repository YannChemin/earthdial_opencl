/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    First-run fetch of an EarthDial variant from Hugging Face
 *             into <models>/EarthDial_4B_<variant>/ (libcurl): file list
 *             and sizes from the tree API, resumable <file>.part
 *             downloads (HTTP Range), size and sha256 (LFS oid) checks,
 *             rename when complete, then the one-time conversion to .edcl.
 *             Progress (bytes done over the total) goes to the callback
 *             and to a MetaMonitor slot edcl-download-<variant>
 *             (https://github.com/YannChemin/MetaMonitor). Plain
 *             anonymous HTTPS with a generic user agent, no telemetry.
 *             Files already present and complete (for example from
 *             another downloader) are kept; later runs do no network
 *             access at all.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <curl/curl.h>

#include "internal.h"
#include "json.h"

int variant_dir(const char *variant, char *buf, size_t len);
int safetensors_complete(const char *dir);
void mm_write(const char *slot, const char *name, double percent,
              const char *detail, const char *state);

#define HF_BASE "https://huggingface.co"
#define USER_AGENT "edcl/" EDCL_VERSION

/* ------------------------------------------------------------------------
 * SHA-256 (FIPS 180-4). */

struct sha256 {
    uint32_t h[8];
    uint64_t len;
    uint8_t buf[64];
    size_t n;
};

static const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha_block(struct sha256 *s, const uint8_t *p)
{
    uint32_t w[64], a, b, c, d, e, f, g, h;
    int i;

    for (i = 0; i < 16; i++)
        w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 |
               (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (; i < 64; i++) {
        uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);

        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (i = 0; i < 64; i++) {
        uint32_t t1 = h + (ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25)) +
                      ((e & f) ^ (~e & g)) + K256[i] + w[i];
        uint32_t t2 = (ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22)) +
                      ((a & b) ^ (a & c) ^ (b & c));

        h = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
    }
    s->h[0] += a, s->h[1] += b, s->h[2] += c, s->h[3] += d;
    s->h[4] += e, s->h[5] += f, s->h[6] += g, s->h[7] += h;
}

static void sha_init(struct sha256 *s)
{
    static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372,
                                   0xa54ff53a, 0x510e527f, 0x9b05688c,
                                   0x1f83d9ab, 0x5be0cd19};

    memcpy(s->h, h0, sizeof(h0));
    s->len = 0;
    s->n = 0;
}

static void sha_update(struct sha256 *s, const uint8_t *p, size_t n)
{
    s->len += n;
    if (s->n) {
        size_t k = 64 - s->n < n ? 64 - s->n : n;

        memcpy(s->buf + s->n, p, k);
        s->n += k;
        p += k;
        n -= k;
        if (s->n == 64) {
            sha_block(s, s->buf);
            s->n = 0;
        }
    }
    for (; n >= 64; p += 64, n -= 64)
        sha_block(s, p);
    memcpy(s->buf, p, n);
    s->n = n;
}

static void sha_final(struct sha256 *s, char hex[65])
{
    const uint64_t bits = s->len * 8;
    uint8_t pad = 0x80, z = 0, l[8];
    int i;

    sha_update(s, &pad, 1);
    while (s->n != 56)
        sha_update(s, &z, 1);
    for (i = 0; i < 8; i++)
        l[i] = (uint8_t)(bits >> (56 - 8 * i));
    sha_update(s, l, 8);
    for (i = 0; i < 8; i++)
        snprintf(hex + 8 * i, 9, "%08x", s->h[i]);
}

/* sha256 of a file (hex), 0 on success. */
static int sha256_file(const char *path, char hex[65])
{
    static uint8_t buf[1 << 20];
    struct sha256 s;
    FILE *f = fopen(path, "rb");
    size_t n;

    if (!f)
        return -1;
    sha_init(&s);
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0)
        sha_update(&s, buf, n);
    fclose(f);
    sha_final(&s, hex);
    return 0;
}

/* ------------------------------------------------------------------------
 * Transfers. */

static size_t to_sbuf(void *p, size_t sz, size_t n, void *u)
{
    sb_add(u, p, sz * n);
    return sz * n;
}

struct dl {
    long long base, done_before, total;
    const char *variant, *file;
    edcl_progress_fn progress;
    void *user;
    double last;
    char slot[64];
};

static int on_progress(void *data, curl_off_t dltotal, curl_off_t dlnow,
                       curl_off_t ut, curl_off_t un)
{
    struct dl *d = data;
    const double done = (double)(d->done_before + d->base + dlnow);
    const double t = now_seconds();
    char detail[256];

    (void)dltotal, (void)ut, (void)un;
    if (t - d->last < 1.0)
        return 0;
    d->last = t;
    if (d->progress && d->total > 0)
        d->progress(d->user, done / d->total, "download");
    snprintf(detail, sizeof(detail), "%s: %.0f / %.0f MiB", d->file,
             done / 1048576.0, d->total / 1048576.0);
    mm_write(d->slot, "EarthDial download",
             d->total ? 100.0 * done / d->total : -1.0, detail, "running");
    return 0;
}

static CURL *easy(char *errbuf)
{
    CURL *c = curl_easy_init();

    if (!c)
        return NULL;
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(c, CURLOPT_USERAGENT, USER_AGENT);
    curl_easy_setopt(c, CURLOPT_ERRORBUFFER, errbuf);
    curl_easy_setopt(c, CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl_easy_setopt(c, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 30L);
    return c;
}

static long long fsize(const char *p)
{
    struct stat st;

    return stat(p, &st) == 0 ? (long long)st.st_size : -1;
}

/* Fetch one file to dir/name (resuming dir/name.part), check its size and
 * sha256 (when given). */
static int fetch_file(const char *repo, const char *dir, const char *name,
                      long long size, const char *sha, struct dl *d, char *err,
                      size_t errlen)
{
    char url[1024], path[4096], part[4200], cerr[CURL_ERROR_SIZE] = "";
    int tries;

    snprintf(url, sizeof(url), HF_BASE "/%s/resolve/main/%s", repo, name);
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    snprintf(part, sizeof(part), "%s.part", path);
    if (fsize(path) == size) {
        d->done_before += size;
        return 0;
    }
    for (tries = 0; tries < 20; tries++) {
        long long have = fsize(part);
        FILE *f;
        CURL *c;
        CURLcode rc;

        if (have < 0 || have > size)
            have = 0;
        if (have == size)
            break;
        if (tries)
            sleep(10);
        f = fopen(part, have ? "ab" : "wb");
        if (!f)
            return err_fmt(err, errlen, EDCL_EIO, "%s: %s", part,
                           strerror(errno));
        c = easy(cerr);
        d->base = have;
        d->file = name;
        curl_easy_setopt(c, CURLOPT_URL, url);
        curl_easy_setopt(c, CURLOPT_WRITEDATA, f);
        curl_easy_setopt(c, CURLOPT_RESUME_FROM_LARGE, (curl_off_t)have);
        curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, on_progress);
        curl_easy_setopt(c, CURLOPT_XFERINFODATA, d);
        rc = curl_easy_perform(c);
        curl_easy_cleanup(c);
        if (fclose(f) != 0)
            rc = CURLE_WRITE_ERROR;
        if (rc == CURLE_OK && fsize(part) == size)
            break;
    }
    if (fsize(part) != size)
        return err_fmt(err, errlen, EDCL_ENET,
                       "download of %s failed after 20 attempts: %s", url,
                       cerr[0] ? cerr : "size mismatch");
    if (sha && *sha) {
        char hex[65];

        mm_write(d->slot, "EarthDial download", -1.0, "checking sha256",
                 "running");
        if (sha256_file(part, hex) || strcmp(hex, sha)) {
            unlink(part);
            return err_fmt(err, errlen, EDCL_ENET,
                           "%s: sha256 mismatch (expected %s, got %s); the "
                           "partial file was removed",
                           name, sha, hex);
        }
    }
    if (rename(part, path))
        return err_fmt(err, errlen, EDCL_EIO, "rename %s: %s", part,
                       strerror(errno));
    d->done_before += size;
    return 0;
}

static int wanted(const char *p)
{
    static const char *const names[] = {
        "model.safetensors.index.json", "config.json",
        "generation_config.json",       "tokenizer.model",
        "tokenizer_config.json",        "added_tokens.json",
        "special_tokens_map.json"};
    size_t i;

    if (!strncmp(p, "model-", 6) && strstr(p, ".safetensors"))
        return 1;
    for (i = 0; i < sizeof(names) / sizeof(*names); i++)
        if (!strcmp(p, names[i]))
            return 1;
    return 0;
}

static int offline(void)
{
    const char *e = getenv("EDCL_OFFLINE");

    return e && *e && strcmp(e, "0");
}

int edcl_fetch(const char *variant, edcl_progress_fn progress, void *user,
               char *err, size_t errlen)
{
    char repo[128], url[512], dir[3584], cerr[CURL_ERROR_SIZE] = "";
    struct sbuf body;
    struct json *tree = NULL;
    struct dl d;
    long long total = 0, need = 0;
    struct statvfs vfs;
    int i, rc = 0;
    CURL *c;

    if (offline())
        return err_fmt(err, errlen, EDCL_EOFFLINE,
                       "EarthDial_4B_%s is missing and downloads are off "
                       "(EDCL_OFFLINE)",
                       variant);
    if (strcmp(variant, "RGB") && strcmp(variant, "MS") &&
        strcmp(variant, "Methane_UHI"))
        return err_fmt(err, errlen, EDCL_EINVAL,
                       "unknown variant '%s' (RGB, MS or Methane_UHI)",
                       variant);
    variant_dir(variant, dir, sizeof(dir));
    {
        char *p;

        for (p = dir + 1; *p; p++)
            if (*p == '/') {
                *p = '\0';
                mkdir(dir, 0755);
                *p = '/';
            }
        if (mkdir(dir, 0755) && errno != EEXIST)
            return err_fmt(err, errlen, EDCL_EIO, "%s: %s", dir,
                           strerror(errno));
    }
    snprintf(repo, sizeof(repo), "akshaydudhane/EarthDial_4B_%s", variant);
    snprintf(url, sizeof(url), HF_BASE "/api/models/%s/tree/main", repo);
    curl_global_init(CURL_GLOBAL_DEFAULT);
    sb_init(&body);
    c = easy(cerr);
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, to_sbuf);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &body);
    if (curl_easy_perform(c) != CURLE_OK) {
        curl_easy_cleanup(c);
        sb_free(&body);
        return err_fmt(err, errlen, EDCL_ENET, "%s: %s", url, cerr);
    }
    curl_easy_cleanup(c);
    tree = json_parse(body.p ? body.p : "", body.len, NULL, 0);
    sb_free(&body);
    if (!tree || tree->type != J_ARR) {
        json_free(tree);
        return err_fmt(err, errlen, EDCL_ENET, "%s: unexpected answer", url);
    }
    for (i = 0; i < tree->n; i++) {
        const struct json *e = tree->items[i];
        const char *p = json_str(json_get(e, "path"), "");
        long long sz = (long long)json_num(json_get(e, "size"), 0);
        char path[4096];
        long long have;

        if (!wanted(p))
            continue;
        total += sz;
        snprintf(path, sizeof(path), "%s/%s", dir, p);
        if (fsize(path) == sz)
            continue;
        snprintf(path, sizeof(path), "%s/%s.part", dir, p);
        have = fsize(path);
        need += sz - (have > 0 && have <= sz ? have : 0);
    }
    if (statvfs(dir, &vfs) == 0 &&
        (unsigned long long)vfs.f_bavail * vfs.f_frsize <
            (unsigned long long)need + (1ULL << 30)) {
        json_free(tree);
        return err_fmt(err, errlen, EDCL_EIO,
                       "%s: %.1f GiB to download but only %.1f GiB free", dir,
                       need / 1073741824.0,
                       (double)vfs.f_bavail * vfs.f_frsize / 1073741824.0);
    }
    memset(&d, 0, sizeof(d));
    d.total = total;
    d.variant = variant;
    d.progress = progress;
    d.user = user;
    snprintf(d.slot, sizeof(d.slot), "edcl-download-%s", variant);
    fprintf(stderr, "edcl: downloading %s (%.1f GiB, %.1f GiB left) into %s\n",
            repo, total / 1073741824.0, need / 1073741824.0, dir);
    for (i = 0; i < tree->n && !rc; i++) {
        const struct json *e = tree->items[i];
        const char *p = json_str(json_get(e, "path"), "");

        if (!wanted(p))
            continue;
        rc = fetch_file(
            repo, dir, p, (long long)json_num(json_get(e, "size"), 0),
            json_str(json_path(e, "lfs.oid"), NULL), &d, err, errlen);
    }
    json_free(tree);
    mm_write(d.slot, "EarthDial download", rc ? -1.0 : 100.0,
             rc ? err : "complete", rc ? "failed" : "done");
    return rc;
}

/* Path of a ready .edcl for a variant: fetched and converted when needed. */
int ensure_model(edcl_ctx *c, const char *variant, edcl_weights w, int download,
                 char *path, size_t len, struct edcl_err *e)
{
    char dir[3584], msg[1024];
    edcl_status st;
    int rc;

    if (edcl_weights_status(variant, w, &st) ||
        edcl_model_path(variant, w, path, len)) {
        err_set(e, EDCL_EINVAL, "no models directory (set EDCL_MODELS)");
        return e->code;
    }
    if (st == EDCL_STATUS_PRESENT)
        return 0;
    variant_dir(variant, dir, sizeof(dir));
    if (st == EDCL_STATUS_MISSING) {
        if (!download || offline()) {
            err_set(e, EDCL_EOFFLINE,
                    "EarthDial_4B_%s is not in %s and downloads are off "
                    "(--no-download or EDCL_OFFLINE=1)",
                    variant, dir);
            return e->code;
        }
        rc = edcl_fetch(variant, c ? c->progress : NULL, c ? c->user : NULL,
                        msg, sizeof(msg));
        if (rc) {
            err_set(e, rc, "%s", msg);
            return rc;
        }
        if (!safetensors_complete(dir)) {
            err_set(e, EDCL_ENET, "%s: incomplete after the download", dir);
            return e->code;
        }
    }
    log_msg(c, 1, "converting %s to %s (once)...", dir, path);
    rc = edcl_convert(dir, path, w, c ? c->progress : NULL, c ? c->user : NULL,
                      msg, sizeof(msg));
    if (rc)
        err_set(e, rc, "conversion: %s", msg);
    return rc;
}
