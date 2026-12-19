/*
 * MODULE:     libedcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Public C API of libedcl: the EarthDial remote-sensing
 *             vision-language model (InternViT-300M + Phi-3-mini) run on
 *             any OpenCL device, with no PyTorch at run time. Captions,
 *             answers, classification and boxes from RGB or multispectral
 *             rasters.
 *
 * SPDX-License-Identifier: Unlicense
 *
 * Typical use:
 *
 *     char err[512];
 *     edcl_ctx *ctx = edcl_ctx_create(NULL, err, sizeof(err));
 *     edcl_model *m = edcl_model_load(ctx, "RGB", NULL, err, sizeof(err));
 *     edcl_image *img;
 *     edcl_image_read("scene.tif", NULL, &img, err, sizeof(err));
 *     edcl_session *s = edcl_session_create(m, err, sizeof(err));
 *     edcl_answer *a;
 *     edcl_chat(s, &img, 1, "[caption] [hr_rgb_0.5] Describe the image.",
 *               NULL, &a, err, sizeof(err));
 *     puts(edcl_answer_text(a));
 *     edcl_answer_free(a);
 *     edcl_session_free(s);
 *     edcl_image_free(img);
 *     edcl_model_free(m);
 *     edcl_ctx_destroy(ctx);
 *
 * Every function that can fail takes an error buffer and returns NULL or a
 * negative EDCL_E* code on failure. The library never prints to stdout and
 * never exits; messages go to the log callback (or stderr when verbose).
 * There is no global state: two contexts in one process are independent.
 */

#ifndef EDCL_H
#define EDCL_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(EDCL_BUILDING) && defined(__GNUC__)
#define EDCL_API __attribute__((visibility("default")))
#else
#define EDCL_API
#endif

#define EDCL_VERSION_MAJOR 0
#define EDCL_VERSION_MINOR 1
#define EDCL_VERSION_PATCH 0
#define EDCL_VERSION "0.1.0"
/* Binary interface version: equal to the library SOVERSION, bumped with it
 * on any incompatible change. The Python module checks it at import. */
#define EDCL_ABI_VERSION 0

/* Error codes (negative return values). */
#define EDCL_OK 0
#define EDCL_EINVAL -1   /* Invalid argument. */
#define EDCL_ENOMEM -2   /* Host or device memory. */
#define EDCL_EIO -3      /* File read or write. */
#define EDCL_EFORMAT -4  /* Malformed weights, image or JSON. */
#define EDCL_EDEVICE -5  /* OpenCL device or kernel failure. */
#define EDCL_ENET -6     /* Download failure. */
#define EDCL_EOFFLINE -7 /* Model missing and downloads disabled. */
#define EDCL_EMISSING -8 /* Model or file missing. */

EDCL_API const char *edcl_version(void);
EDCL_API int edcl_abi_version(void);

/* ------------------------------------------------------------------------
 * Device context. */

typedef enum {
    EDCL_PROFILE_AUTO = 0, /* From the device properties. */
    EDCL_PROFILE_CPU,      /* CPU device (PoCL): kernels without local
                              memory, host-allocated buffers. */
    EDCL_PROFILE_IGPU,     /* GPU sharing host memory: mapped transfers,
                              driver-placed buffers. */
    EDCL_PROFILE_DGPU,     /* GPU with its own memory on internal PCIe. */
    EDCL_PROFILE_EGPU      /* GPU behind a slow link (Thunderbolt,
                              PoCL-Remote): double-buffered uploads. */
} edcl_profile;

typedef enum {
    EDCL_PRECISION_FP32 = 0, /* Activations in single precision. */
    EDCL_PRECISION_FP16      /* Key/value cache stored as half. */
} edcl_precision;

/* Progress of a long call: fraction of the call done (0 to 1, never
 * decreasing) and the current stage ("preprocess", "vit 3/7",
 * "prefill 2/4", "decode 12/100", "download"). */
typedef void (*edcl_progress_fn)(void *user, double fraction,
                                 const char *stage);
/* Messages: level 0 warning, 1 message, 2 detail, 3 debugging. */
typedef void (*edcl_log_fn)(void *user, int level, const char *msg);
/* Streaming: called with each decoded piece of text during generation. */
typedef void (*edcl_token_fn)(void *user, const char *piece);

typedef struct {
    /* "P:D" platform and device indices, or a case-insensitive substring
     * of the platform or device name; NULL reads $EDCL_DEVICE, then picks
     * the first GPU, else the first device. */
    const char *device;
    edcl_profile profile; /* EDCL_PROFILE_AUTO reads $EDCL_PROFILE. */
    edcl_precision precision;
    int verbose; /* 0 silent, 1 messages, 2 details, 3 debugging. */
    /* Report progress to MetaMonitor
     * (https://github.com/YannChemin/MetaMonitor) in addition to the
     * progress callback; 0 turns it off. */
    int metamonitor;
    edcl_progress_fn progress;
    edcl_log_fn log;
    void *user;
} edcl_ctx_options;

typedef struct edcl_ctx edcl_ctx;

EDCL_API void edcl_ctx_options_default(edcl_ctx_options *o);
EDCL_API edcl_ctx *edcl_ctx_create(const edcl_ctx_options *o, char *err,
                                   size_t errlen);
EDCL_API void edcl_ctx_destroy(edcl_ctx *ctx);
EDCL_API const char *edcl_ctx_device_name(const edcl_ctx *ctx);
EDCL_API const char *edcl_ctx_platform_name(const edcl_ctx *ctx);
EDCL_API edcl_profile edcl_ctx_profile(const edcl_ctx *ctx);
EDCL_API const char *edcl_ctx_profile_reason(const edcl_ctx *ctx);
EDCL_API const char *edcl_profile_name(edcl_profile p);
/* "auto", "cpu", "igpu", "dgpu", "egpu"; -1 if unknown. */
EDCL_API int edcl_profile_parse(const char *s);
/* "fp32", "fp16"; -1 if unknown. */
EDCL_API int edcl_precision_parse(const char *s);
/* Print the OpenCL platforms and devices with their detected profile. */
EDCL_API int edcl_list_devices(FILE *out);
/* Per-kernel timing ($EDCL_PROFILE_KERNELS=1): calls, wall time, GFLOP/s
 * and GB/s, since the context was created. */
/* Per-kernel table (calls, time, GFLOP/s, GB/s) of $EDCL_PROFILE_KERNELS=1. */
EDCL_API void edcl_print_profile(const edcl_ctx *ctx, FILE *out);

/* ------------------------------------------------------------------------
 * Weights. Downloaded once into <models>/EarthDial_4B_<variant>/, where
 * <models> is $EDCL_MODELS or ~/models/earthdial, then converted to one
 * .edcl file per weight format next to them. */

typedef enum {
    EDCL_WEIGHTS_Q8 = 0, /* LLM linear layers in Q8_0 (default). */
    EDCL_WEIGHTS_Q4,     /* LLM linear layers in Q4_0. */
    EDCL_WEIGHTS_BF16    /* Everything in bfloat16, the original values. */
} edcl_weights;

/* "q8", "q4", "bf16" (also "f16"); -1 if unknown. */
EDCL_API int edcl_weights_parse(const char *s);
EDCL_API const char *edcl_weights_name(edcl_weights w);

typedef enum {
    EDCL_STATUS_MISSING = 0,     /* Safetensors absent or incomplete. */
    EDCL_STATUS_UNCONVERTED = 1, /* Safetensors present, no .edcl yet. */
    EDCL_STATUS_PRESENT = 2      /* .edcl present for this format. */
} edcl_status;

/* The models root ($EDCL_MODELS or ~/models/earthdial). */
EDCL_API int edcl_default_models_dir(char *buf, size_t len);
/* Path of the .edcl file of a variant ("RGB", "MS", "Methane_UHI"). */
EDCL_API int edcl_model_path(const char *variant, edcl_weights w, char *buf,
                             size_t len);
EDCL_API int edcl_weights_status(const char *variant, edcl_weights w,
                                 edcl_status *status);
/* Download the Hugging Face files of a variant (resumable, sha256
 * checked). Refused when $EDCL_OFFLINE=1. progress may be NULL. */
EDCL_API int edcl_fetch(const char *variant, edcl_progress_fn progress,
                        void *user, char *err, size_t errlen);
/* Convert the safetensors of a variant directory (or the directory given)
 * to an .edcl file. */
EDCL_API int edcl_convert(const char *src_dir, const char *out_path,
                          edcl_weights w, edcl_progress_fn progress, void *user,
                          char *err, size_t errlen);

/* ------------------------------------------------------------------------
 * Model. */

typedef struct {
    edcl_weights weights;
    int max_context;   /* KV cache capacity in tokens; 0 grows on demand. */
    int prefill_chunk; /* Tokens per prefill pass (default 512). */
    int download;      /* 1: fetch and convert when missing (default). */
} edcl_model_options;

typedef struct edcl_model edcl_model;

typedef struct {
    char variant[32];    /* "RGB", "MS", "Methane_UHI" or "custom". */
    char weights[8];     /* "q8", "q4", "bf16". */
    int vocab_size;      /* 32035 or 32038. */
    int image_size;      /* 448. */
    int tokens_per_tile; /* 256. */
    int max_tiles;       /* 6. */
    size_t device_bytes; /* Weights resident on the device. */
} edcl_model_info_t;

EDCL_API void edcl_model_options_default(edcl_model_options *o);
/* variant_or_path: "RGB", "MS", "Methane_UHI", or the path of an .edcl. */
EDCL_API edcl_model *edcl_model_load(edcl_ctx *ctx, const char *variant_or_path,
                                     const edcl_model_options *o, char *err,
                                     size_t errlen);
EDCL_API void edcl_model_free(edcl_model *m);
EDCL_API int edcl_model_info(const edcl_model *m, edcl_model_info_t *info);

/* ------------------------------------------------------------------------
 * Images. */

typedef enum {
    EDCL_NORM_AUTO = 0,  /* imagenet for 1 or 3 bands; others must choose. */
    EDCL_NORM_IMAGENET,  /* RGB model: tiles, ImageNet mean and std. */
    EDCL_NORM_S2_L2A,    /* 12 Sentinel-2 bands, SSL4EO mean and std. */
    EDCL_NORM_S2_NORM,   /* Any bands, mean 0, std 1. */
    EDCL_NORM_L8_NORM,   /* 8 Landsat-8 bands. */
    EDCL_NORM_RGBM_NORM, /* 4 bands, / 255. */
    EDCL_NORM_TREE_NORM, /* 4 bands RGBI, / 255. */
    EDCL_NORM_S1         /* S1 VH as an 8-bit image (as EarthDial's eval):
                            RGB, /255, then the dB mean and std. */
} edcl_norm;

EDCL_API int edcl_norm_parse(const char *s);
EDCL_API const char *edcl_norm_name(edcl_norm n);

typedef enum {
    EDCL_STRETCH_AUTO = 0, /* None for Byte input, p2-p98 otherwise. */
    EDCL_STRETCH_NONE,     /* Clamp to 0-255. */
    EDCL_STRETCH_MINMAX,
    EDCL_STRETCH_PERCENT /* lo and hi percentiles. */
} edcl_stretch;

typedef enum {
    EDCL_TILING_DYNAMIC = 0, /* dynamic_preprocess: up to max_tiles tiles
                                plus a thumbnail (the chat() default). */
    EDCL_TILING_SINGLE       /* One 448 x 448 resize (the authors'
                                inference.py). */
} edcl_tiling;

typedef enum {
    EDCL_MS_BILINEAR = 0, /* Training default. */
    EDCL_MS_AVERAGE,
    EDCL_MS_SUM,
    EDCL_MS_MAX
} edcl_ms_pool;

EDCL_API int edcl_ms_pool_parse(const char *s);

typedef struct {
    const int *bands; /* 1-based band list, NULL for all (RGB: 1,2,3). */
    int nbands;
    edcl_norm norm;
    edcl_stretch stretch;
    double stretch_lo, stretch_hi; /* Percentiles (2, 98) or values. */
    edcl_tiling tiling;
    int max_tiles;     /* 1-12, default 6. */
    edcl_ms_pool pool; /* MS fusion. */
    int uhi_resize;    /* MS: bilinear resize before normalising. */
} edcl_read_options;

typedef struct edcl_image edcl_image;

typedef enum { EDCL_LAYOUT_BSQ = 0, EDCL_LAYOUT_BIP = 1 } edcl_layout;
typedef enum {
    EDCL_DTYPE_U8 = 0,
    EDCL_DTYPE_U16,
    EDCL_DTYPE_I16,
    EDCL_DTYPE_F32
} edcl_dtype;

EDCL_API void edcl_read_options_default(edcl_read_options *o);
EDCL_API int edcl_image_read(const char *path, const edcl_read_options *o,
                             edcl_image **img, char *err, size_t errlen);
/* Wrap caller memory: bands x rows x cols (BSQ) or rows x cols x bands
 * (BIP). The data is read during this call only (no copy is kept beyond
 * the normalised tiles). */
EDCL_API int edcl_image_from_array(const void *data, int bands, int rows,
                                   int cols, edcl_layout layout,
                                   edcl_dtype dtype, const edcl_read_options *o,
                                   edcl_image **img, char *err, size_t errlen);
EDCL_API void edcl_image_free(edcl_image *img);
EDCL_API int edcl_image_size(const edcl_image *img, int *bands, int *rows,
                             int *cols);
/* Number of 448 x 448 tiles (thumbnail included) or MS band groups. */
EDCL_API int edcl_image_tiles(const edcl_image *img);
/* 256-token tiles the image adds to the prompt: its tiles for RGB and S1,
 * 1 for MS (the groups are fused after the ViT). */
EDCL_API int edcl_image_prompt_tiles(const edcl_image *img);
/* GDAL geotransform (6 values) and WKT; 0 when georeferenced. */
EDCL_API int edcl_image_geotransform(const edcl_image *img, double gt[6]);
EDCL_API const char *edcl_image_wkt(const edcl_image *img);
/* The normalised tiles, tiles x bands x 448 x 448 floats (tests). */
EDCL_API const float *edcl_image_pixels(const edcl_image *img, int *tiles,
                                        int *bands);

/* ------------------------------------------------------------------------
 * Chat. */

typedef struct {
    int max_new_tokens; /* Default 100. */
    int min_new_tokens; /* Default 1. */
    int num_beams;      /* 1 greedy (default), 5 as the authors. */
    float length_penalty;
    float temperature; /* > 0 samples. */
    float top_p;
    int top_k;
    uint64_t seed;
    double box_scale; /* Coordinate range of the boxes (default 100). */
    edcl_token_fn on_token;
    void *user;
} edcl_gen_options;

typedef struct edcl_session edcl_session;
typedef struct edcl_answer edcl_answer;

typedef struct {
    char label[128];              /* The <ref> phrase, or "". */
    int oriented;                 /* 1 when an angle was given. */
    double x1, y1, x2, y2, angle; /* As the model wrote them. */
    double px[4], py[4];          /* Corners in source pixel coordinates. */
    int georef;                   /* 1 when mx/my are map coordinates. */
    double mx[4], my[4];          /* Corners in the image CRS. */
    double lon[4], lat[4];        /* Corners in WGS84 (when georef). */
    int image;                    /* Index of the image the box refers to. */
} edcl_box;

EDCL_API void edcl_gen_options_default(edcl_gen_options *o);
EDCL_API edcl_session *edcl_session_create(edcl_model *m, char *err,
                                           size_t errlen);
EDCL_API void edcl_session_free(edcl_session *s);
/* One turn. images are given on the first turn only (they stay for the
 * following turns, as in EarthDial's chat()). The question may contain
 * "<image>" placeholders; when it has none, one "<image>\n" per image is
 * prepended. */
EDCL_API int edcl_chat(edcl_session *s, edcl_image *const *images, int n,
                       const char *question, const edcl_gen_options *o,
                       edcl_answer **answer, char *err, size_t errlen);
EDCL_API const char *edcl_answer_text(const edcl_answer *a);
/* JSON object: answer, tokens, timings, device, profile, tiles, boxes. */
EDCL_API const char *edcl_answer_json(const edcl_answer *a);
EDCL_API const edcl_box *edcl_answer_boxes(const edcl_answer *a, int *n);
/* GeoJSON FeatureCollection of the boxes: WGS84 polygons when the image
 * is georeferenced, else source pixel coordinates (y down). */
EDCL_API const char *edcl_answer_geojson(const edcl_answer *a);
EDCL_API const int *edcl_answer_tokens(const edcl_answer *a, int *n);
EDCL_API void edcl_answer_free(edcl_answer *a);

/* ------------------------------------------------------------------------
 * Tokenizer (exposed for tests and bindings). */

/* Token ids of a text, special tokens matched; returns the count (may
 * exceed max) or a negative code. add_bos prepends <s>. */
EDCL_API int edcl_tokenize(const edcl_model *m, const char *text, int add_bos,
                           int *ids, int max);
/* Text of ids, special tokens skipped when skip_special. Returns the
 * length written (excluding the NUL) or a negative code. */
EDCL_API int edcl_detokenize(const edcl_model *m, const int *ids, int n,
                             int skip_special, char *buf, size_t len);
/* The full prompt text of a question as the phi3-chat template builds it
 * (image placeholders expanded with tiles). Caller frees. */
EDCL_API char *edcl_build_prompt(const edcl_model *m,
                                 const char *const *history, int nhistory,
                                 const char *question,
                                 const int *tiles_per_image, int nimages);

/* ------------------------------------------------------------------------
 * Tests only: copy a named intermediate tensor of the last call
 * ("vit.embed", "vit.layer.N", "vit.out", "proj.shuffle", "proj.out",
 * "llm.embeds", "llm.layer.N", "llm.logits"). Returns the element count,
 * fills shape (up to 4 dims) and copies at most max floats. Recording is
 * enabled with $EDCL_DEBUG_TENSORS=1 before loading. */
EDCL_API long edcl_debug_tensor(const edcl_model *m, const char *name,
                                float *out, long max, int shape[4], int *ndim);

/* Run synthetic timings (ViT tile, prefill of n tokens, decode tokens). */
EDCL_API int edcl_bench(edcl_model *m, FILE *out, char *err, size_t errlen);

#ifdef __cplusplus
}
#endif

#endif /* EDCL_H */
