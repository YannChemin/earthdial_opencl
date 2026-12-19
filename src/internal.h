/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Internal declarations shared by the library sources.
 *
 * SPDX-License-Identifier: Unlicense
 */

#ifndef EDCL_INTERNAL_H
#define EDCL_INTERNAL_H

#define CL_TARGET_OPENCL_VERSION 120
#include <stddef.h>
#include <stdint.h>

#include <CL/cl.h>

#include "edcl.h"

/* ------------------------------------------------------------------------
 * Errors: the first failure of a call is kept with its message. */

struct edcl_err {
    int code;
    char msg[1024];
};

void err_set(struct edcl_err *e, int code, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));
/* Copy an error into a caller buffer; returns e->code. */
int err_out(const struct edcl_err *e, char *buf, size_t len);
/* Format directly into a caller buffer; returns code. */
int err_fmt(char *buf, size_t len, int code, const char *fmt, ...)
    __attribute__((format(printf, 4, 5)));

/* ------------------------------------------------------------------------
 * Device context. */

enum kname {
    K_GEMM_F32,
    K_GEMM_BF16,
    K_GEMM_Q8,
    K_GEMM_Q4,
    K_GEMMC_F32,
    K_GEMMC_BF16,
    K_GEMMC_Q8,
    K_GEMMC_Q4,
    K_GEMV_F32,
    K_GEMV_BF16,
    K_GEMV_Q8,
    K_GEMV_Q4,
    K_SILU_GATE,
    K_LAYERNORM,
    K_RMSNORM,
    K_ROPE,
    K_KV_STORE,
    K_KV_COPY,
    K_VIT_EMBED,
    K_PIXEL_SHUFFLE,
    K_ATTN_VIT,
    K_ATTN_LLM,
    K_ATTN_DEC,
    K_ATTN_DEC_REDUCE,
    K_ATTN_QK_F32,
    K_ATTN_QK_KV,
    K_ATTN_PV_F32,
    K_ATTN_PV_KV,
    K_ATTN_SOFTMAX,
    K_GEMV_Q8_M2, /* gemv_q8 for M = 2 .. 8 rows; K_GEMV_Q8 is M = 1. */
    K_GEMV_Q8_M3,
    K_GEMV_Q8_M4,
    K_GEMV_Q8_M5,
    K_GEMV_Q8_M6,
    K_GEMV_Q8_M7,
    K_GEMV_Q8_M8,
    K_COUNT
};

struct kstat {
    long calls;
    double seconds, flops, bytes;
};

struct edcl_ctx {
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel k[K_COUNT];
    char device_name[256], platform_name[256];
    cl_ulong global_mem, max_alloc, local_mem;
    cl_uint compute_units;
    int is_gpu, unified, fp16;
    int dec_chunk; /* Keys per attn_dec work-group (at least 96). */
    edcl_profile profile;
    char profile_reason[384];
    edcl_precision precision;
    int verbose, metamonitor;
    edcl_progress_fn progress;
    edcl_log_fn log;
    void *user;
    int prof; /* $EDCL_PROFILE_KERNELS. */
    struct kstat stats[K_COUNT];
    struct kstat blas;  /* Host BLAS Linear layers (cpu profile). */
    float *blas_buf[2]; /* blas.c scratch: weights, gate product. */
    size_t blas_n[2];
    struct edcl_err err; /* First device error of the call. */
    char mm_slot[64];    /* MetaMonitor slot id. */
    double mm_last;
};

void log_msg(const edcl_ctx *c, int level, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));

/* GEMM epilogue activations (as in kernels/common.cl). */
#define ACT_SILU_GATE_HOST 2

/* Buffers. */
cl_mem ocl_alloc(edcl_ctx *c, size_t bytes, const char *what);
int ocl_upload(edcl_ctx *c, cl_mem b, size_t off, const void *src,
               size_t bytes);
int ocl_download(edcl_ctx *c, cl_mem b, size_t off, void *dst, size_t bytes);
int ocl_finish(edcl_ctx *c);

/* Kernel launch with arguments given as (size, pointer) pairs ended by 0.
 * flops and bytes feed the profile table. Errors land in c->err. */
int ocl_run(edcl_ctx *c, enum kname k, int dims, const size_t *gws,
            const size_t *lws, double flops, double bytes, ...);
#define ARG(x) sizeof(x), (const void *)&(x)
#define ARGNULL sizeof(cl_mem), NULL

size_t round_up(size_t x, size_t m);

/* ------------------------------------------------------------------------
 * Weights (.edcl). */

enum wtype { W_F32 = 0, W_BF16 = 1, W_Q8 = 2, W_Q4 = 3, W_F16 = 4 };

struct tensor {
    char name[96];
    enum wtype type;
    int ndim;
    long shape[4];
    uint64_t offset, nbytes;  /* Data. */
    uint64_t soffset, sbytes; /* Block scales (half) of Q8/Q4. */
};

struct wfile {
    int fd;
    const uint8_t *map;
    size_t size;
    char *header; /* JSON text. */
    struct json *root;
    struct tensor *t;
    int nt;
};

int wfile_open(struct wfile *f, const char *path, struct edcl_err *e);
void wfile_close(struct wfile *f);
const struct tensor *wfile_find(const struct wfile *f, const char *name);

/* A weight matrix on the device. */
struct dmat {
    cl_mem w, s; /* Values, block scales (Q8/Q4). */
    enum wtype type;
    int n, k;
};

/* GEMM dispatch: Y[M, ldc] = X[M, K] W^T (+bias) (act) (+R). */
int op_linear(edcl_ctx *c, int M, const struct dmat *W, cl_mem X, int lda,
              cl_mem bias, int act, cl_mem R, int ldr, cl_mem Y, int ldc,
              cl_mem tmp);
int op_layernorm(edcl_ctx *c, int rows, int n, cl_mem X, int ldx, cl_mem Y,
                 int ldy, cl_mem w, cl_mem b, float eps);
int op_rmsnorm(edcl_ctx *c, int rows, int n, cl_mem X, int ldx, cl_mem Y,
               int ldy, cl_mem w, float eps);

/* bf16 / half helpers. */
float bf16_to_f32(uint16_t u);
uint16_t f32_to_bf16(float f);
uint16_t f32_to_half(float f);
float half_to_f32(uint16_t h);

/* Progress (progress.c). */
void prog_report(edcl_ctx *c, double fraction, const char *stage);
void prog_done(edcl_ctx *c, int ok, const char *detail);

double now_seconds(void);
const char *cl_errstr(cl_int e);

/* cpu profile: Linear through the host BLAS (blas.c). Returns 1 when done,
 * 0 when the call does not qualify (the caller runs the kernel), or a
 * negative error. */
int blas_linear(edcl_ctx *c, int M, const struct dmat *W, cl_mem X, int lda,
                cl_mem bias, int act, cl_mem R, int ldr, cl_mem Y, int ldc);

#endif
