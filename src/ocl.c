/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    OpenCL device selection, device profiles, program build,
 *             buffers, kernel launches with per-kernel profiling, and the
 *             GEMM / normalisation dispatch.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>

#include "internal.h"

#include "kernels_cl.h"

static const char *const kernel_names[K_COUNT] = {
    "gemm_f32",     "gemm_bf16",     "gemm_q8",     "gemm_q4",
    "gemm_cpu_f32", "gemm_cpu_bf16", "gemm_cpu_q8", "gemm_cpu_q4",
    "gemv_f32",     "gemv_bf16",     "gemv_q8",     "gemv_q4",
    "silu_gate",    "layernorm",     "rmsnorm",     "rope_apply",
    "kv_store",     "kv_copy",       "vit_embed",   "pixel_shuffle",
    "attn_vit",     "attn_llm",      "attn_dec",    "attn_dec_reduce",
    "attn_qk_f32",  "attn_qk_kv",    "attn_pv_f32", "attn_pv_kv",
    "attn_softmax", "gemv_q8_m2",    "gemv_q8_m3",  "gemv_q8_m4",
    "gemv_q8_m5",   "gemv_q8_m6",    "gemv_q8_m7",  "gemv_q8_m8"};

/* ------------------------------------------------------------------------
 * Errors, messages, small helpers. */

void err_set(struct edcl_err *e, int code, const char *fmt, ...)
{
    va_list ap;

    if (!e || e->code)
        return;
    e->code = code;
    va_start(ap, fmt);
    vsnprintf(e->msg, sizeof(e->msg), fmt, ap);
    va_end(ap);
}

int err_out(const struct edcl_err *e, char *buf, size_t len)
{
    if (buf && len)
        snprintf(buf, len, "%s", e->msg);
    return e->code;
}

int err_fmt(char *buf, size_t len, int code, const char *fmt, ...)
{
    va_list ap;

    if (buf && len) {
        va_start(ap, fmt);
        vsnprintf(buf, len, fmt, ap);
        va_end(ap);
    }
    return code;
}

void log_msg(const edcl_ctx *c, int level, const char *fmt, ...)
{
    char buf[2048];
    va_list ap;

    if (!c)
        return;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (c->log)
        c->log(c->user, level, buf);
    else if (level == 0 || level <= c->verbose)
        fprintf(stderr, "%s%s\n",
                level == 0 ? "edcl: warning: " : "edcl: ", buf);
}

double now_seconds(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

size_t round_up(size_t x, size_t m) { return (x + m - 1) / m * m; }

float bf16_to_f32(uint16_t u)
{
    uint32_t b = (uint32_t)u << 16;
    float f;

    memcpy(&f, &b, 4);
    return f;
}

uint16_t f32_to_bf16(float f)
{
    uint32_t b;

    memcpy(&b, &f, 4);
    if ((b & 0x7fffffff) > 0x7f800000)
        return (uint16_t)((b >> 16) | 0x40);
    b += 0x7fff + ((b >> 16) & 1);
    return (uint16_t)(b >> 16);
}

/* Round to nearest even float to half. */
uint16_t f32_to_half(float f)
{
    uint32_t x, sign, mant;
    int exp;

    memcpy(&x, &f, 4);
    sign = (x >> 16) & 0x8000;
    exp = (int)((x >> 23) & 0xff) - 127 + 15;
    mant = x & 0x7fffff;
    if (((x >> 23) & 0xff) == 0xff)
        return (uint16_t)(sign | 0x7c00 | (mant ? 0x200 : 0));
    if (exp >= 31)
        return (uint16_t)(sign | 0x7c00);
    if (exp <= 0) {
        uint32_t m, r, half_bit;
        int shift;

        if (exp < -10)
            return (uint16_t)sign;
        m = mant | 0x800000;
        shift = 14 - exp;
        r = m >> shift;
        half_bit = 1u << (shift - 1);
        if ((m & (half_bit * 2 - 1)) > half_bit ||
            ((m & (half_bit * 2 - 1)) == half_bit && (r & 1)))
            r++;
        return (uint16_t)(sign | r);
    }
    {
        uint32_t r = ((uint32_t)exp << 10) | (mant >> 13);
        uint32_t rem = mant & 0x1fff;

        if (rem > 0x1000 || (rem == 0x1000 && (r & 1)))
            r++;
        return (uint16_t)(sign | r);
    }
}

float half_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f,
             mant = h & 0x3ff, x;
    float f;

    if (exp == 0) {
        if (mant == 0)
            x = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) {
                mant <<= 1;
                exp--;
            }
            x = sign | (exp << 23) | ((mant & 0x3ff) << 13);
        }
    }
    else if (exp == 31)
        x = sign | 0x7f800000 | (mant << 13);
    else
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    memcpy(&f, &x, 4);
    return f;
}

const char *cl_errstr(cl_int e)
{
    switch (e) {
    case CL_DEVICE_NOT_FOUND:
        return "CL_DEVICE_NOT_FOUND";
    case CL_MEM_OBJECT_ALLOCATION_FAILURE:
        return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
    case CL_OUT_OF_RESOURCES:
        return "CL_OUT_OF_RESOURCES";
    case CL_OUT_OF_HOST_MEMORY:
        return "CL_OUT_OF_HOST_MEMORY";
    case CL_BUILD_PROGRAM_FAILURE:
        return "CL_BUILD_PROGRAM_FAILURE";
    case CL_INVALID_VALUE:
        return "CL_INVALID_VALUE";
    case CL_INVALID_BUFFER_SIZE:
        return "CL_INVALID_BUFFER_SIZE";
    case CL_INVALID_KERNEL_ARGS:
        return "CL_INVALID_KERNEL_ARGS";
    case CL_INVALID_ARG_SIZE:
        return "CL_INVALID_ARG_SIZE";
    case CL_INVALID_ARG_VALUE:
        return "CL_INVALID_ARG_VALUE";
    case CL_INVALID_WORK_GROUP_SIZE:
        return "CL_INVALID_WORK_GROUP_SIZE";
    case CL_INVALID_GLOBAL_WORK_SIZE:
        return "CL_INVALID_GLOBAL_WORK_SIZE";
    case CL_INVALID_MEM_OBJECT:
        return "CL_INVALID_MEM_OBJECT";
    default:
        return "OpenCL error";
    }
}

/* ------------------------------------------------------------------------
 * Profiles. */

const char *edcl_profile_name(edcl_profile p)
{
    static const char *const n[] = {"auto", "cpu", "igpu", "dgpu", "egpu"};

    return p >= 0 && p <= EDCL_PROFILE_EGPU ? n[p] : "?";
}

int edcl_profile_parse(const char *s)
{
    int i;

    for (i = 0; s && i <= EDCL_PROFILE_EGPU; i++)
        if (strcasecmp(s, edcl_profile_name(i)) == 0)
            return i;
    return -1;
}

int edcl_precision_parse(const char *s)
{
    if (s && strcasecmp(s, "fp32") == 0)
        return EDCL_PRECISION_FP32;
    if (s && strcasecmp(s, "fp16") == 0)
        return EDCL_PRECISION_FP16;
    return -1;
}

#ifndef CL_DEVICE_PCI_BUS_INFO_KHR
#define CL_DEVICE_PCI_BUS_INFO_KHR 0x410F
#endif

/* 1 when Linux marks the device's PCI function removable (eGPU). */
static int pci_removable(cl_device_id dev)
{
    struct {
        cl_uint domain, bus, device, function;
    } pci;
    char path[96], buf[32];
    FILE *f;
    int r = 0;

    if (clGetDeviceInfo(dev, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(pci), &pci,
                        NULL) != CL_SUCCESS)
        return 0;
    snprintf(path, sizeof(path),
             "/sys/bus/pci/devices/%04x:%02x:%02x.%x/removable", pci.domain,
             pci.bus, pci.device, pci.function);
    if (!(f = fopen(path, "r")))
        return 0;
    if (fgets(buf, sizeof(buf), f))
        r = strncmp(buf, "removable", 9) == 0;
    fclose(f);
    return r;
}

static edcl_profile detect_profile(cl_device_id dev, char *why, size_t len)
{
    cl_device_type type = 0;
    cl_bool unified = CL_FALSE;
    char pname[256] = "";
    cl_platform_id plat;

    clGetDeviceInfo(dev, CL_DEVICE_TYPE, sizeof(type), &type, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified),
                    &unified, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_PLATFORM, sizeof(plat), &plat, NULL);
    clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
    if (!(type & CL_DEVICE_TYPE_GPU)) {
        snprintf(why, len, "CPU device");
        return EDCL_PROFILE_CPU;
    }
    if (strstr(pname, "Remote")) {
        snprintf(why, len, "remote device (%s)", pname);
        return EDCL_PROFILE_EGPU;
    }
    if (unified == CL_TRUE) {
        snprintf(why, len, "GPU sharing host memory");
        return EDCL_PROFILE_IGPU;
    }
    if (pci_removable(dev)) {
        snprintf(why, len, "GPU on a removable PCI link (Thunderbolt/USB4)");
        return EDCL_PROFILE_EGPU;
    }
    snprintf(why, len, "GPU with its own memory");
    return EDCL_PROFILE_DGPU;
}

/* ------------------------------------------------------------------------
 * Device selection. */

struct cand {
    cl_platform_id p;
    cl_device_id d;
};

static int nocase_has(const char *hay, const char *needle)
{
    size_t n = strlen(needle), i, j;

    for (i = 0; hay[i]; i++) {
        for (j = 0; j < n && hay[i + j]; j++)
            if (tolower((unsigned char)hay[i + j]) !=
                tolower((unsigned char)needle[j]))
                break;
        if (j == n)
            return 1;
    }
    return n == 0;
}

static int candidates(const char *sel, struct cand *out, int max)
{
    cl_platform_id plats[16];
    cl_uint np = 0, p, d;
    int n = 0, pi, di, pass;

    if (clGetPlatformIDs(16, plats, &np) != CL_SUCCESS)
        return 0;
    if (sel && sscanf(sel, "%d:%d", &pi, &di) == 2) {
        cl_device_id devs[16];
        cl_uint nd = 0;

        if (pi < 0 || (cl_uint)pi >= np ||
            clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_ALL, 16, devs, &nd) !=
                CL_SUCCESS ||
            di < 0 || (cl_uint)di >= nd)
            return 0;
        out[0].p = plats[pi];
        out[0].d = devs[di];
        return 1;
    }
    for (pass = 0; pass < 2; pass++)
        for (p = 0; p < np; p++) {
            cl_device_id devs[16];
            cl_uint nd = 0;
            char pname[256] = "";

            clGetPlatformInfo(plats[p], CL_PLATFORM_NAME, sizeof(pname), pname,
                              NULL);
            if (clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 16, devs, &nd) !=
                CL_SUCCESS)
                continue;
            for (d = 0; d < nd && n < max; d++) {
                char dname[256] = "";
                cl_device_type type = 0;

                clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(dname), dname,
                                NULL);
                clGetDeviceInfo(devs[d], CL_DEVICE_TYPE, sizeof(type), &type,
                                NULL);
                if (sel) {
                    if (pass == 1 ||
                        !(nocase_has(pname, sel) || nocase_has(dname, sel) ||
                          (strcasecmp(sel, "pocl") == 0 &&
                           nocase_has(pname, "Portable Computing"))))
                        continue;
                }
                else if ((pass == 0) != ((type & CL_DEVICE_TYPE_GPU) != 0))
                    continue;
                out[n].p = plats[p];
                out[n++].d = devs[d];
            }
        }
    return n;
}

int edcl_list_devices(FILE *out)
{
    cl_platform_id plats[16];
    cl_uint np = 0, p, d;

    if (clGetPlatformIDs(16, plats, &np) != CL_SUCCESS || np == 0) {
        fprintf(out, "No OpenCL platform.\n");
        return EDCL_EDEVICE;
    }
    for (p = 0; p < np; p++) {
        cl_device_id devs[16];
        cl_uint nd = 0;
        char pname[256] = "";

        clGetPlatformInfo(plats[p], CL_PLATFORM_NAME, sizeof(pname), pname,
                          NULL);
        fprintf(out, "Platform %u: %s\n", p, pname);
        if (clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 16, devs, &nd) !=
            CL_SUCCESS)
            continue;
        for (d = 0; d < nd; d++) {
            char dname[256] = "", why[160], ext[8192] = "";
            cl_ulong mem = 0, maxa = 0;
            cl_uint cu = 0;
            edcl_profile pr = detect_profile(devs[d], why, sizeof(why));

            clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(dname), dname,
                            NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem),
                            &mem, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(maxa),
                            &maxa, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu),
                            &cu, NULL);
            clGetDeviceInfo(devs[d], CL_DEVICE_EXTENSIONS, sizeof(ext), ext,
                            NULL);
            fprintf(out,
                    "  %u:%u  %s  %lu MiB (max buffer %lu MiB), %u units, "
                    "fp16 %s, profile %s (%s)\n",
                    p, d, dname, (unsigned long)(mem >> 20),
                    (unsigned long)(maxa >> 20), cu,
                    strstr(ext, "cl_khr_fp16") ? "yes" : "no",
                    edcl_profile_name(pr), why);
        }
    }
    return EDCL_OK;
}

void edcl_ctx_options_default(edcl_ctx_options *o)
{
    memset(o, 0, sizeof(*o));
    o->profile = EDCL_PROFILE_AUTO;
    o->precision = EDCL_PRECISION_FP16;
    o->metamonitor = 1;
}

static int build(edcl_ctx *c, char *log, size_t loglen)
{
    const char *src = kernels_cl;
    size_t len = strlen(src);
    char opts[256], ver[128] = "";
    cl_int e;

    clGetDeviceInfo(c->device, CL_DEVICE_OPENCL_C_VERSION, sizeof(ver), ver,
                    NULL);
    /* Smaller decode chunks give a GPU with its own memory more work-groups
     * in flight (about 20 % faster attn_dec on a Radeon WX 7100); on the
     * Iris Xe and on CPUs 256 is as fast or faster. */
    c->dec_chunk = c->is_gpu && !c->unified ? 128 : 256;
    snprintf(opts, sizeof(opts), "%s -cl-mad-enable -DKV_HALF=%d -DDCH=%d",
             strncmp(ver, "OpenCL C 1.1", 12) == 0 ? "-cl-std=CL1.1"
                                                   : "-cl-std=CL1.2",
             c->precision == EDCL_PRECISION_FP16, c->dec_chunk);
    c->program = clCreateProgramWithSource(c->context, 1, &src, &len, &e);
    if (e != CL_SUCCESS)
        return 0;
    e = clBuildProgram(c->program, 1, &c->device, opts, NULL, NULL);
    if (e != CL_SUCCESS) {
        size_t n = 0;

        clGetProgramBuildInfo(c->program, c->device, CL_PROGRAM_BUILD_LOG,
                              loglen, log, &n);
        if (loglen)
            log[n < loglen ? n : loglen - 1] = '\0';
        clReleaseProgram(c->program);
        c->program = NULL;
        return 0;
    }
    return 1;
}

static void ctx_release(edcl_ctx *c)
{
    int i;

    free(c->blas_buf[0]);
    free(c->blas_buf[1]);
    c->blas_buf[0] = c->blas_buf[1] = NULL;
    c->blas_n[0] = c->blas_n[1] = 0;

    for (i = 0; i < K_COUNT; i++)
        if (c->k[i])
            clReleaseKernel(c->k[i]);
    memset(c->k, 0, sizeof(c->k));
    if (c->program)
        clReleaseProgram(c->program);
    if (c->queue)
        clReleaseCommandQueue(c->queue);
    if (c->context)
        clReleaseContext(c->context);
    c->program = NULL;
    c->queue = NULL;
    c->context = NULL;
}

edcl_ctx *edcl_ctx_create(const edcl_ctx_options *o, char *err, size_t errlen)
{
    edcl_ctx_options def;
    struct cand cand[32];
    const char *sel, *env;
    static char log[8192];
    edcl_ctx *c;
    int n, i, j;

    if (!o) {
        edcl_ctx_options_default(&def);
        o = &def;
    }
    c = calloc(1, sizeof(*c));
    if (!c) {
        err_fmt(err, errlen, EDCL_ENOMEM, "out of memory");
        return NULL;
    }
    c->precision = o->precision;
    c->verbose = o->verbose;
    c->metamonitor = o->metamonitor;
    c->progress = o->progress;
    c->log = o->log;
    c->user = o->user;
    env = getenv("EDCL_PROFILE_KERNELS");
    c->prof = env && *env && strcmp(env, "0") != 0;
    sel = o->device && *o->device ? o->device : getenv("EDCL_DEVICE");
    if (sel && !*sel)
        sel = NULL;
    n = candidates(sel, cand, 32);
    if (n == 0) {
        err_fmt(err, errlen, EDCL_EDEVICE,
                sel ? "no OpenCL device matches '%s' (see --list-devices)"
                    : "no OpenCL device found%s",
                sel ? sel : "");
        free(c);
        return NULL;
    }
    log[0] = '\0';
    for (i = 0; i < n; i++) {
        cl_int e;
        char ext[8192] = "";

        c->platform = cand[i].p;
        c->device = cand[i].d;
        clGetPlatformInfo(c->platform, CL_PLATFORM_NAME,
                          sizeof(c->platform_name), c->platform_name, NULL);
        clGetDeviceInfo(c->device, CL_DEVICE_NAME, sizeof(c->device_name),
                        c->device_name, NULL);
        clGetDeviceInfo(c->device, CL_DEVICE_GLOBAL_MEM_SIZE,
                        sizeof(c->global_mem), &c->global_mem, NULL);
        clGetDeviceInfo(c->device, CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                        sizeof(c->max_alloc), &c->max_alloc, NULL);
        clGetDeviceInfo(c->device, CL_DEVICE_LOCAL_MEM_SIZE,
                        sizeof(c->local_mem), &c->local_mem, NULL);
        clGetDeviceInfo(c->device, CL_DEVICE_MAX_COMPUTE_UNITS,
                        sizeof(c->compute_units), &c->compute_units, NULL);
        clGetDeviceInfo(c->device, CL_DEVICE_EXTENSIONS, sizeof(ext), ext,
                        NULL);
        c->fp16 = strstr(ext, "cl_khr_fp16") != NULL;
        {
            cl_device_type t = 0;
            cl_bool u = CL_FALSE;

            clGetDeviceInfo(c->device, CL_DEVICE_TYPE, sizeof(t), &t, NULL);
            clGetDeviceInfo(c->device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(u),
                            &u, NULL);
            c->is_gpu = (t & CL_DEVICE_TYPE_GPU) != 0;
            c->unified = u == CL_TRUE;
        }
        c->context = clCreateContext(NULL, 1, &c->device, NULL, NULL, &e);
        if (e != CL_SUCCESS)
            continue;
        c->queue = clCreateCommandQueue(c->context, c->device, 0, &e);
        if (e != CL_SUCCESS || !build(c, log, sizeof(log))) {
            log_msg(c, 2, "kernels do not build on <%s> [%s]", c->device_name,
                    c->platform_name);
            ctx_release(c);
            continue;
        }
        for (j = 0; j < K_COUNT; j++) {
            c->k[j] = clCreateKernel(c->program, kernel_names[j], &e);
            if (e != CL_SUCCESS)
                break;
        }
        if (j < K_COUNT) {
            snprintf(log, sizeof(log), "kernel %s missing", kernel_names[j]);
            ctx_release(c);
            continue;
        }
        break;
    }
    if (i == n) {
        err_fmt(err, errlen, EDCL_EDEVICE,
                "OpenCL kernels do not build on any candidate device; last "
                "build log:\n%s",
                log);
        free(c);
        return NULL;
    }

    /* Profile: option, then $EDCL_PROFILE, then detection. */
    c->profile = o->profile;
    if (c->profile == EDCL_PROFILE_AUTO && (env = getenv("EDCL_PROFILE")) &&
        *env) {
        int p = edcl_profile_parse(env);

        if (p < 0) {
            err_fmt(err, errlen, EDCL_EINVAL,
                    "EDCL_PROFILE='%s': expected auto, cpu, igpu, dgpu or "
                    "egpu",
                    env);
            ctx_release(c);
            free(c);
            return NULL;
        }
        c->profile = p;
    }
    if (c->profile == EDCL_PROFILE_AUTO)
        c->profile = detect_profile(c->device, c->profile_reason,
                                    sizeof(c->profile_reason));
    else {
        char why[160];
        edcl_profile det = detect_profile(c->device, why, sizeof(why));

        snprintf(c->profile_reason, sizeof(c->profile_reason),
                 "forced (detected %s: %s)", edcl_profile_name(det), why);
        /* A GPU profile cannot run on a CPU device's terms and back. */
        if (c->profile == EDCL_PROFILE_IGPU && !c->unified) {
            err_fmt(err, errlen, EDCL_EINVAL,
                    "profile igpu forced on <%s>, which does not share host "
                    "memory",
                    c->device_name);
            ctx_release(c);
            free(c);
            return NULL;
        }
    }
    log_msg(c, 1, "OpenCL device: %s [%s], %lu MiB, max buffer %lu MiB",
            c->device_name, c->platform_name,
            (unsigned long)(c->global_mem >> 20),
            (unsigned long)(c->max_alloc >> 20));
    log_msg(c, 1, "profile %s (%s), KV cache %s", edcl_profile_name(c->profile),
            c->profile_reason,
            c->precision == EDCL_PRECISION_FP16 ? "fp16" : "fp32");
    snprintf(c->mm_slot, sizeof(c->mm_slot), "edcl-%d", (int)getpid());
    return c;
}

void edcl_ctx_destroy(edcl_ctx *c)
{
    if (!c)
        return;
    if (c->prof)
        edcl_print_profile(c, stderr);
    ctx_release(c);
    free(c);
}

const char *edcl_ctx_device_name(const edcl_ctx *c) { return c->device_name; }

const char *edcl_ctx_platform_name(const edcl_ctx *c)
{
    return c->platform_name;
}

edcl_profile edcl_ctx_profile(const edcl_ctx *c) { return c->profile; }

const char *edcl_ctx_profile_reason(const edcl_ctx *c)
{
    return c->profile_reason;
}

void edcl_print_profile(const edcl_ctx *c, FILE *out)
{
    int i;

    fprintf(out, "%-18s %8s %10s %10s %10s\n", "kernel", "calls", "seconds",
            "GFLOP/s", "GB/s");
    for (i = 0; i < K_COUNT; i++) {
        const struct kstat *s = &c->stats[i];

        if (!s->calls)
            continue;
        fprintf(out, "%-18s %8ld %10.3f %10.1f %10.1f\n", kernel_names[i],
                s->calls, s->seconds,
                s->seconds > 0 ? s->flops / s->seconds * 1e-9 : 0,
                s->seconds > 0 ? s->bytes / s->seconds * 1e-9 : 0);
    }
    if (c->blas.calls)
        fprintf(out, "%-18s %8ld %10.3f %10.1f %10.1f\n", "blas_linear (host)",
                c->blas.calls, c->blas.seconds,
                c->blas.flops / c->blas.seconds * 1e-9,
                c->blas.bytes / c->blas.seconds * 1e-9);
}

/* ------------------------------------------------------------------------
 * Buffers. */

cl_mem ocl_alloc(edcl_ctx *c, size_t bytes, const char *what)
{
    cl_mem_flags fl = CL_MEM_READ_WRITE;
    cl_int e;
    cl_mem m;

    if (bytes == 0)
        bytes = 4;
    if (bytes > c->max_alloc) {
        err_set(&c->err, EDCL_ENOMEM,
                "%s: %zu MiB exceeds the device's largest buffer (%lu MiB)",
                what, bytes >> 20, (unsigned long)(c->max_alloc >> 20));
        return NULL;
    }
    /* Host-allocated buffers only on CPU devices (on the Iris Xe they made
     * NEO's kernels about 15 % slower). */
    if (c->profile == EDCL_PROFILE_CPU)
        fl |= CL_MEM_ALLOC_HOST_PTR;
    m = clCreateBuffer(c->context, fl, bytes, NULL, &e);
    if (e != CL_SUCCESS) {
        err_set(&c->err, EDCL_ENOMEM, "%s: allocating %zu MiB: %s (%d)", what,
                bytes >> 20, cl_errstr(e), e);
        return NULL;
    }
    return m;
}

int ocl_upload(edcl_ctx *c, cl_mem b, size_t off, const void *src, size_t bytes)
{
    cl_int e;

    if (!bytes)
        return 0;
    if (c->profile == EDCL_PROFILE_IGPU || c->profile == EDCL_PROFILE_CPU) {
        void *p = clEnqueueMapBuffer(c->queue, b, CL_TRUE,
                                     CL_MAP_WRITE_INVALIDATE_REGION, off, bytes,
                                     0, NULL, NULL, &e);
        if (e == CL_SUCCESS) {
            memcpy(p, src, bytes);
            e = clEnqueueUnmapMemObject(c->queue, b, p, 0, NULL, NULL);
        }
    }
    else
        e = clEnqueueWriteBuffer(c->queue, b, CL_TRUE, off, bytes, src, 0, NULL,
                                 NULL);
    if (e != CL_SUCCESS) {
        err_set(&c->err, EDCL_EDEVICE, "upload of %zu bytes: %s (%d)", bytes,
                cl_errstr(e), e);
        return EDCL_EDEVICE;
    }
    return 0;
}

int ocl_download(edcl_ctx *c, cl_mem b, size_t off, void *dst, size_t bytes)
{
    cl_int e;

    if (!bytes)
        return 0;
    if (c->profile == EDCL_PROFILE_IGPU || c->profile == EDCL_PROFILE_CPU) {
        void *p = clEnqueueMapBuffer(c->queue, b, CL_TRUE, CL_MAP_READ, off,
                                     bytes, 0, NULL, NULL, &e);
        if (e == CL_SUCCESS) {
            memcpy(dst, p, bytes);
            e = clEnqueueUnmapMemObject(c->queue, b, p, 0, NULL, NULL);
            clFinish(c->queue);
        }
    }
    else
        e = clEnqueueReadBuffer(c->queue, b, CL_TRUE, off, bytes, dst, 0, NULL,
                                NULL);
    if (e != CL_SUCCESS) {
        err_set(&c->err, EDCL_EDEVICE, "download of %zu bytes: %s (%d)", bytes,
                cl_errstr(e), e);
        return EDCL_EDEVICE;
    }
    return 0;
}

int ocl_finish(edcl_ctx *c)
{
    cl_int e = clFinish(c->queue);

    if (e != CL_SUCCESS) {
        err_set(&c->err, EDCL_EDEVICE, "clFinish: %s (%d)", cl_errstr(e), e);
        return EDCL_EDEVICE;
    }
    return c->err.code;
}

int ocl_run(edcl_ctx *c, enum kname k, int dims, const size_t *gws,
            const size_t *lws, double flops, double bytes, ...)
{
    cl_kernel kn = c->k[k];
    size_t g[3];
    double t0 = 0;
    va_list ap;
    cl_uint i = 0;
    cl_int e;
    int d;

    if (c->err.code)
        return c->err.code;
    va_start(ap, bytes);
    for (;;) {
        size_t sz = va_arg(ap, size_t);
        const void *p;

        if (!sz)
            break;
        p = va_arg(ap, const void *);
        e = clSetKernelArg(kn, i, sz, p);
        if (e != CL_SUCCESS) {
            va_end(ap);
            err_set(&c->err, EDCL_EDEVICE, "%s: argument %u: %s (%d)",
                    kernel_names[k], i, cl_errstr(e), e);
            return EDCL_EDEVICE;
        }
        i++;
    }
    va_end(ap);
    for (d = 0; d < dims; d++)
        g[d] = lws ? round_up(gws[d], lws[d]) : gws[d];
    if (c->prof) {
        clFinish(c->queue);
        t0 = now_seconds();
    }
    e = clEnqueueNDRangeKernel(c->queue, kn, dims, NULL, g, lws, 0, NULL, NULL);
    if (e != CL_SUCCESS) {
        err_set(&c->err, EDCL_EDEVICE, "%s: launch: %s (%d)", kernel_names[k],
                cl_errstr(e), e);
        return EDCL_EDEVICE;
    }
    if (c->prof) {
        clFinish(c->queue);
        c->stats[k].seconds += now_seconds() - t0;
        c->stats[k].calls++;
        c->stats[k].flops += flops;
        c->stats[k].bytes += bytes;
    }
    return 0;
}

/* ------------------------------------------------------------------------
 * Operations. */

static double wbytes(const struct dmat *W)
{
    static const double per[] = {4.0, 2.0, 1.0 + 2.0 / 32, 0.5 + 2.0 / 32};

    return per[W->type] * (double)W->n * W->k;
}

/* act ACT_SILU_GATE (2) writes N/2 columns; the GEMV path then needs tmp
 * (M x N floats) for the raw product. */
int op_linear(edcl_ctx *c, int M, const struct dmat *W, cl_mem X, int lda,
              cl_mem bias, int act, cl_mem R, int ldr, cl_mem Y, int ldc,
              cl_mem tmp)
{
    const int N = W->n, K = W->k;
    const double fl = 2.0 * M * N * K, by = wbytes(W) + 4.0 * M * (K + N);
    cl_mem S = W->s;
    int base;

    if (M <= 8 && K % 128 == 0 && c->profile != EDCL_PROFILE_CPU) {
        /* gemv_q8 covers 2 columns per work-group and has one instance
         * per M; the others cover 4. */
        const int cpg = W->type == W_Q8 ? 2 : 4;
        size_t gws[1] = {(size_t)(N + cpg - 1) / cpg * 64}, lws[1] = {64};

        base = K_GEMV_F32 + W->type;
        if (W->type == W_Q8 && M > 1)
            base = K_GEMV_Q8_M2 + M - 2;
        if (act == 2) {
            int zero = 0, nout = N / 2;
            size_t g2[2] = {(size_t)nout, (size_t)M};

            if (R) {
                err_set(&c->err, EDCL_EINVAL,
                        "residual with SiLU gate in decode");
                return EDCL_EINVAL;
            }
            ocl_run(c, base, 1, gws, lws, fl, by, ARG(M), ARG(N), ARG(K),
                    ARG(X), ARG(lda), ARG(W->w), ARG(S), ARGNULL, ARGNULL,
                    ARG(zero), ARG(tmp), ARG(N), ARG(zero), 0);
            return ocl_run(c, K_SILU_GATE, 2, g2, NULL, 0, 12.0 * M * nout,
                           ARG(M), ARG(nout), ARG(tmp), ARG(N), ARG(Y),
                           ARG(ldc), 0);
        }
        return ocl_run(c, base, 1, gws, lws, fl, by, ARG(M), ARG(N), ARG(K),
                       ARG(X), ARG(lda), ARG(W->w), ARG(S), ARG(bias), ARG(R),
                       ARG(ldr), ARG(Y), ARG(ldc), ARG(act), 0);
    }
    if (c->profile == EDCL_PROFILE_CPU) {
        const int w = act == 2 ? 8 : 4;
        const int r = blas_linear(c, M, W, X, lda, bias, act, R, ldr, Y, ldc);

        if (r)
            return r < 0 ? r : 0;
        size_t gws[2] = {(size_t)(N + w - 1) / w, (size_t)M};

        base = K_GEMMC_F32 + W->type;
        return ocl_run(c, base, 2, gws, NULL, fl, by, ARG(M), ARG(N), ARG(K),
                       ARG(X), ARG(lda), ARG(W->w), ARG(S), ARG(bias), ARG(R),
                       ARG(ldr), ARG(Y), ARG(ldc), ARG(act), 0);
    }
    {
        size_t gws[2] = {(size_t)(N + 127) / 128 * 16,
                         (size_t)(M + 127) / 128 * 16},
               lws[2] = {16, 16};

        base = K_GEMM_F32 + W->type;
        return ocl_run(c, base, 2, gws, lws, fl, by, ARG(M), ARG(N), ARG(K),
                       ARG(X), ARG(lda), ARG(W->w), ARG(S), ARG(bias), ARG(R),
                       ARG(ldr), ARG(Y), ARG(ldc), ARG(act), 0);
    }
}

static size_t norm_ls(const edcl_ctx *c, int n)
{
    size_t ls = 256;

    if (c->profile == EDCL_PROFILE_CPU)
        ls = 16;
    while (ls > 1 && (int)ls > n)
        ls >>= 1;
    return ls;
}

int op_layernorm(edcl_ctx *c, int rows, int n, cl_mem X, int ldx, cl_mem Y,
                 int ldy, cl_mem w, cl_mem b, float eps)
{
    size_t ls = norm_ls(c, n), gws[1] = {(size_t)rows * ls}, lws[1] = {ls};

    return ocl_run(c, K_LAYERNORM, 1, gws, lws, 8.0 * rows * n, 8.0 * rows * n,
                   ARG(X), ARG(ldx), ARG(Y), ARG(ldy), ARG(w), ARG(b), ARG(n),
                   ARG(eps), 0);
}

int op_rmsnorm(edcl_ctx *c, int rows, int n, cl_mem X, int ldx, cl_mem Y,
               int ldy, cl_mem w, float eps)
{
    size_t ls = norm_ls(c, n), gws[1] = {(size_t)rows * ls}, lws[1] = {ls};

    return ocl_run(c, K_RMSNORM, 1, gws, lws, 4.0 * rows * n, 8.0 * rows * n,
                   ARG(X), ARG(ldx), ARG(Y), ARG(ldy), ARG(w), ARG(n), ARG(eps),
                   0);
}
