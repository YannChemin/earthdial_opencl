/*
 * MODULE:     edcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Command-line front end of libedcl: EarthDial captions,
 *             answers, classification, grounding and change detection on
 *             remote sensing images, on any OpenCL device. All work is in
 *             the library; this file parses arguments and prints.
 *
 *               edcl [options] -m RGB|MS|file.edcl -i image [-i image2]
 *                    [--task T] [-q question]
 *               edcl info [--json]
 *               edcl fetch RGB|MS
 *               edcl convert <safetensors dir> <out.edcl> [--weights W]
 *               edcl selftest
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "edcl.h"

#define MAX_IMAGES 4

static void usage(FILE *f)
{
    fputs("Usage: edcl [options] -m RGB|MS|<file.edcl> -i <image> [-i <image>] "
          "[-q <question>]\n"
          "       edcl info [--json] | fetch <variant> | convert <dir> <out> "
          "| selftest\n"
          "\n"
          "Model and device:\n"
          "  -m, --model V          RGB, MS, Methane_UHI or an .edcl file\n"
          "  -w, --weights W        q8 (default), q4 or bf16\n"
          "  -d, --device D         \"P:D\" or a platform/device name part\n"
          "      --profile P        auto, cpu, igpu, dgpu or egpu\n"
          "      --precision P      fp16 (half KV cache, default) or fp32\n"
          "      --models-dir DIR   weights folder (default "
          "$HOME/models/earthdial)\n"
          "      --no-download      fail instead of fetching missing weights\n"
          "      --max-context N    preallocated KV cache (tokens)\n"
          "Image:\n"
          "  -i, --image FILE       image read with GDAL (repeat for change "
          "pairs)\n"
          "  -b, --bands LIST       1-based bands, e.g. 4,3,2\n"
          "      --norm N           auto, imagenet, s2_l2a, s2_norm, l8_norm, "
          "rgbm_norm, tree_norm, s1\n"
          "      --stretch S        auto, none, minmax or LO,HI percentiles\n"
          "      --tiling T         dynamic (default) or single\n"
          "      --max-tiles N      1-12 (default 6)\n"
          "      --pool P           MS fusion: bilinear (default), average, "
          "sum, max\n"
          "      --uhi-resize       MS: bilinear resize before normalising\n"
          "Question:\n"
          "  -t, --task T           caption, grounding, refer, identify, "
          "classify,\n"
          "                         vqa, changedet, treeclassify, uhi\n"
          "  -s, --sensor S         sensor token without brackets (default "
          "from --norm)\n"
          "  -q, --question TEXT    the question (or the object for refer);\n"
          "                         without -q or -t: the caption task\n"
          "      --chat             further questions from stdin, one per "
          "line\n"
          "Generation:\n"
          "      --max-new-tokens N (default 100)\n"
          "      --min-new-tokens N (default 1)\n"
          "      --beams K          1 greedy (default), 5 as the authors\n"
          "      --length-penalty X\n"
          "      --temperature X    > 0 samples\n"
          "      --top-p X, --top-k N, --seed N\n"
          "      --box-scale X      coordinate range of the boxes (default "
          "100)\n"
          "Output:\n"
          "  -f, --format F         text (default), json or geojson\n"
          "  -o, --output FILE      write the result there\n"
          "      --stream           print tokens as they come\n"
          "  -v, --verbose          repeat for more detail\n"
          "      --no-metamonitor   no MetaMonitor progress slot\n"
          "Other:\n"
          "      --list-devices, --bench, --version, -h, --help\n",
          f);
}

static int parse_list(const char *s, int *v, int max)
{
    int n = 0;
    char *e;

    while (*s && n < max) {
        v[n++] = (int)strtol(s, &e, 10);
        if (e == s)
            return -1;
        s = *e == ',' ? e + 1 : e;
        if (*e && *e != ',')
            return -1;
    }
    return n;
}

static void on_progress(void *user, double f, const char *stage)
{
    const int *verbose = user;

    if (*verbose >= 1)
        fprintf(stderr, "\r%-24s %5.1f %%", stage, 100.0 * f);
    if (*verbose >= 1 && f >= 1.0)
        fputc('\n', stderr);
}

static void on_log(void *user, int level, const char *msg)
{
    const int *verbose = user;

    if (level <= *verbose)
        fprintf(stderr, "edcl: %s\n", msg);
}

static void on_token(void *user, const char *piece)
{
    (void)user;
    fputs(piece, stdout);
    fflush(stdout);
}

/* Sensor token for a normalisation, when --sensor is not given. */
static const char *default_sensor(edcl_norm n, const char *task)
{
    if (task && !strcmp(task, "changedet"))
        return "hr_rgb_temp_0.5";
    switch (n) {
    case EDCL_NORM_S2_L2A:
    case EDCL_NORM_S2_NORM:
        return "s2_ms_10";
    case EDCL_NORM_L8_NORM:
        return "l8_ms_30";
    case EDCL_NORM_TREE_NORM:
        return "hr_rgbi_0.5";
    case EDCL_NORM_RGBM_NORM:
        return "hyper_rgb_3";
    case EDCL_NORM_S1:
        return "s1_vh_10";
    default:
        return "hr_rgb_0.5";
    }
}

/* The question in the form of EarthDial's evaluation prompts. */
static char *task_question(const char *task, const char *sensor, const char *q,
                           int nimages, char *err, size_t errlen)
{
    static const struct {
        const char *name, *token, *text;
        int needs_q;
    } presets[] = {
        {"caption", "[caption]", "Describe the image.", 0},
        {"grounding", "[grounding]",
         "Describe the image in detail. Detect objects location. Describe "
         "objects size. Where objects are located?. Describe relation "
         "between objects.",
         0},
        {"refer", "[refer]", "Give me the location of ", 1},
        {"identify", "[identify]", "what object is in this location ", 1},
        {"classify", "[classify]", NULL, 1},
        {"vqa", NULL, NULL, 1},
        {"changedet", "[changedet]", NULL, 1},
        {"treeclassify", "[treeclassify]", NULL, 1},
        {"uhi", "[uhi]", NULL, 1},
    };
    size_t i, len;
    char *r;
    int k;

    for (i = 0; i < sizeof(presets) / sizeof(*presets); i++)
        if (!strcmp(task, presets[i].name))
            break;
    if (i == sizeof(presets) / sizeof(*presets)) {
        snprintf(err, errlen, "unknown task '%s'", task);
        return NULL;
    }
    if (presets[i].needs_q && !q) {
        snprintf(err, errlen, "task %s needs -q", task);
        return NULL;
    }
    len = 64 + strlen(sensor) + (q ? strlen(q) : 0) +
          (presets[i].text ? strlen(presets[i].text) : 0) + 16 * nimages;
    r = malloc(len);
    r[0] = '\0';
    if (presets[i].token) {
        strcat(r, presets[i].token);
        strcat(r, " ");
    }
    strcat(r, "[");
    strcat(r, sensor);
    strcat(r, "]");
    for (k = 0; k < nimages; k++)
        strcat(r, " <image>");
    strcat(r, " \n ");
    if (presets[i].text)
        strcat(r, presets[i].text);
    if (q)
        strcat(r, q);
    return r;
}

static int print_answer(const edcl_answer *a, const char *format, FILE *out,
                        int streamed)
{
    if (!strcmp(format, "json"))
        fprintf(out, "%s\n", edcl_answer_json(a));
    else if (!strcmp(format, "geojson"))
        fputs(edcl_answer_geojson(a), out);
    else if (streamed && out == stdout)
        fputc('\n', out);
    else
        fprintf(out, "%s\n", edcl_answer_text(a));
    return 0;
}

static int cmd_info(int json)
{
    static const char *const variants[] = {"RGB", "MS", "Methane_UHI"};
    static const char *const st[] = {"missing", "unconverted", "present"};
    char dir[4096] = "";
    int v, w;

    edcl_default_models_dir(dir, sizeof(dir));
    if (json) {
        printf("{\"version\":\"%s\",\"abi\":%d,\"models_dir\":\"%s\","
               "\"weights\":{",
               edcl_version(), edcl_abi_version(), dir);
        for (v = 0; v < 3; v++)
            for (w = 0; w < 3; w++) {
                edcl_status s = EDCL_STATUS_MISSING;

                edcl_weights_status(variants[v], (edcl_weights)w, &s);
                printf("%s\"%s-%s\":\"%s\"", v || w ? "," : "", variants[v],
                       edcl_weights_name((edcl_weights)w), st[s]);
            }
        printf("}}\n");
        return 0;
    }
    printf("edcl %s (ABI %d)\nmodels: %s\n", edcl_version(), edcl_abi_version(),
           dir);
    for (v = 0; v < 3; v++)
        for (w = 0; w < 3; w++) {
            edcl_status s = EDCL_STATUS_MISSING;

            edcl_weights_status(variants[v], (edcl_weights)w, &s);
            printf("  %-12s %-5s %s\n", variants[v],
                   edcl_weights_name((edcl_weights)w), st[s]);
        }
    printf("devices:\n");
    edcl_list_devices(stdout);
    return 0;
}

static void conv_progress(void *u, double f, const char *s)
{
    (void)u;
    fprintf(stderr, "\r%s %5.1f %%", s, 100.0 * f);
    if (f >= 1.0)
        fputc('\n', stderr);
}

int main(int argc, char **argv)
{
    enum {
        O_PROFILE = 256,
        O_PRECISION,
        O_MODELS_DIR,
        O_NO_DOWNLOAD,
        O_MAX_CONTEXT,
        O_NORM,
        O_STRETCH,
        O_TILING,
        O_MAX_TILES,
        O_POOL,
        O_UHI,
        O_CHAT,
        O_MAX_NEW,
        O_MIN_NEW,
        O_BEAMS,
        O_LP,
        O_TEMP,
        O_TOP_P,
        O_TOP_K,
        O_SEED,
        O_BOX_SCALE,
        O_STREAM,
        O_NO_MM,
        O_LIST,
        O_BENCH,
        O_VERSION,
        O_JSON
    };
    static const struct option longopts[] = {
        {"model", required_argument, 0, 'm'},
        {"weights", required_argument, 0, 'w'},
        {"device", required_argument, 0, 'd'},
        {"profile", required_argument, 0, O_PROFILE},
        {"precision", required_argument, 0, O_PRECISION},
        {"models-dir", required_argument, 0, O_MODELS_DIR},
        {"no-download", no_argument, 0, O_NO_DOWNLOAD},
        {"max-context", required_argument, 0, O_MAX_CONTEXT},
        {"image", required_argument, 0, 'i'},
        {"bands", required_argument, 0, 'b'},
        {"norm", required_argument, 0, O_NORM},
        {"stretch", required_argument, 0, O_STRETCH},
        {"tiling", required_argument, 0, O_TILING},
        {"max-tiles", required_argument, 0, O_MAX_TILES},
        {"pool", required_argument, 0, O_POOL},
        {"uhi-resize", no_argument, 0, O_UHI},
        {"task", required_argument, 0, 't'},
        {"sensor", required_argument, 0, 's'},
        {"question", required_argument, 0, 'q'},
        {"chat", no_argument, 0, O_CHAT},
        {"max-new-tokens", required_argument, 0, O_MAX_NEW},
        {"min-new-tokens", required_argument, 0, O_MIN_NEW},
        {"beams", required_argument, 0, O_BEAMS},
        {"length-penalty", required_argument, 0, O_LP},
        {"temperature", required_argument, 0, O_TEMP},
        {"top-p", required_argument, 0, O_TOP_P},
        {"top-k", required_argument, 0, O_TOP_K},
        {"seed", required_argument, 0, O_SEED},
        {"box-scale", required_argument, 0, O_BOX_SCALE},
        {"format", required_argument, 0, 'f'},
        {"output", required_argument, 0, 'o'},
        {"stream", no_argument, 0, O_STREAM},
        {"verbose", no_argument, 0, 'v'},
        {"no-metamonitor", no_argument, 0, O_NO_MM},
        {"list-devices", no_argument, 0, O_LIST},
        {"bench", no_argument, 0, O_BENCH},
        {"version", no_argument, 0, O_VERSION},
        {"json", no_argument, 0, O_JSON},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}};
    edcl_ctx_options co;
    edcl_model_options mo;
    edcl_read_options ro;
    edcl_gen_options go;
    const char *model = NULL, *images[MAX_IMAGES], *task = NULL, *sensor = NULL,
               *question = NULL, *format = "text", *output = NULL;
    int nimages = 0, bands[64], nbands = 0, chat = 0, stream = 0, bench = 0,
        json = 0, verbose = 0, c, rc = 1, i;
    char err[2048];
    edcl_ctx *ctx = NULL;
    edcl_model *m = NULL;
    edcl_session *s = NULL;
    edcl_image *img[MAX_IMAGES] = {0};
    FILE *out = stdout;

    edcl_ctx_options_default(&co);
    edcl_model_options_default(&mo);
    edcl_read_options_default(&ro);
    edcl_gen_options_default(&go);
    while ((c = getopt_long(argc, argv, "m:w:d:i:b:t:s:q:f:o:vh", longopts,
                            NULL)) != -1) {
        switch (c) {
        case 'm':
            model = optarg;
            break;
        case 'w':
            if ((mo.weights = edcl_weights_parse(optarg)) < 0) {
                fprintf(stderr, "edcl: unknown weights '%s'\n", optarg);
                return 2;
            }
            break;
        case 'd':
            co.device = optarg;
            break;
        case O_PROFILE: {
            const int p = edcl_profile_parse(optarg);

            if (p < 0) {
                fprintf(stderr, "edcl: unknown profile '%s'\n", optarg);
                return 2;
            }
            co.profile = (edcl_profile)p;
            break;
        }
        case O_PRECISION: {
            const int p = edcl_precision_parse(optarg);

            if (p < 0) {
                fprintf(stderr, "edcl: unknown precision '%s'\n", optarg);
                return 2;
            }
            co.precision = (edcl_precision)p;
            break;
        }
        case O_MODELS_DIR:
            setenv("EDCL_MODELS", optarg, 1);
            break;
        case O_NO_DOWNLOAD:
            mo.download = 0;
            break;
        case O_MAX_CONTEXT:
            mo.max_context = atoi(optarg);
            break;
        case 'i':
            if (nimages == MAX_IMAGES) {
                fprintf(stderr, "edcl: at most %d images\n", MAX_IMAGES);
                return 2;
            }
            images[nimages++] = optarg;
            break;
        case 'b':
            if ((nbands = parse_list(optarg, bands, 64)) <= 0) {
                fprintf(stderr, "edcl: bad band list '%s'\n", optarg);
                return 2;
            }
            ro.bands = bands;
            ro.nbands = nbands;
            break;
        case O_NORM: {
            const int n = edcl_norm_parse(optarg);

            if (n < 0) {
                fprintf(stderr, "edcl: unknown normalisation '%s'\n", optarg);
                return 2;
            }
            ro.norm = (edcl_norm)n;
            break;
        }
        case O_STRETCH:
            if (!strcmp(optarg, "auto"))
                ro.stretch = EDCL_STRETCH_AUTO;
            else if (!strcmp(optarg, "none"))
                ro.stretch = EDCL_STRETCH_NONE;
            else if (!strcmp(optarg, "minmax"))
                ro.stretch = EDCL_STRETCH_MINMAX;
            else if (sscanf(optarg, "%lf,%lf", &ro.stretch_lo,
                            &ro.stretch_hi) == 2 ||
                     sscanf(optarg, "p%lf,p%lf", &ro.stretch_lo,
                            &ro.stretch_hi) == 2)
                ro.stretch = EDCL_STRETCH_PERCENT;
            else {
                fprintf(stderr, "edcl: bad stretch '%s'\n", optarg);
                return 2;
            }
            break;
        case O_TILING:
            ro.tiling = strcmp(optarg, "single") ? EDCL_TILING_DYNAMIC
                                                 : EDCL_TILING_SINGLE;
            break;
        case O_MAX_TILES:
            ro.max_tiles = atoi(optarg);
            break;
        case O_POOL: {
            const int p = edcl_ms_pool_parse(optarg);

            if (p < 0) {
                fprintf(stderr, "edcl: unknown pooling '%s'\n", optarg);
                return 2;
            }
            ro.pool = (edcl_ms_pool)p;
            break;
        }
        case O_UHI:
            ro.uhi_resize = 1;
            break;
        case 't':
            task = optarg;
            break;
        case 's':
            sensor = optarg;
            break;
        case 'q':
            question = optarg;
            break;
        case O_CHAT:
            chat = 1;
            break;
        case O_MAX_NEW:
            go.max_new_tokens = atoi(optarg);
            break;
        case O_MIN_NEW:
            go.min_new_tokens = atoi(optarg);
            break;
        case O_BEAMS:
            go.num_beams = atoi(optarg);
            break;
        case O_LP:
            go.length_penalty = (float)atof(optarg);
            break;
        case O_TEMP:
            go.temperature = (float)atof(optarg);
            break;
        case O_TOP_P:
            go.top_p = (float)atof(optarg);
            break;
        case O_TOP_K:
            go.top_k = atoi(optarg);
            break;
        case O_SEED:
            go.seed = strtoull(optarg, NULL, 10);
            break;
        case O_BOX_SCALE:
            go.box_scale = atof(optarg);
            break;
        case 'f':
            format = optarg;
            if (strcmp(format, "text") && strcmp(format, "json") &&
                strcmp(format, "geojson")) {
                fprintf(stderr, "edcl: unknown format '%s'\n", format);
                return 2;
            }
            break;
        case 'o':
            output = optarg;
            break;
        case O_STREAM:
            stream = 1;
            break;
        case 'v':
            verbose++;
            break;
        case O_NO_MM:
            co.metamonitor = 0;
            break;
        case O_LIST:
            return edcl_list_devices(stdout) < 0;
        case O_BENCH:
            bench = 1;
            break;
        case O_VERSION:
            printf("edcl %s (ABI %d)\n", edcl_version(), edcl_abi_version());
            return 0;
        case O_JSON:
            json = 1;
            break;
        case 'h':
            usage(stdout);
            return 0;
        default:
            usage(stderr);
            return 2;
        }
    }

    /* Subcommands. */
    if (optind < argc) {
        const char *cmd = argv[optind];

        if (!strcmp(cmd, "info"))
            return cmd_info(json);
        if (!strcmp(cmd, "fetch") && optind + 1 < argc) {
            if (edcl_fetch(argv[optind + 1], conv_progress, NULL, err,
                           sizeof(err))) {
                fprintf(stderr, "edcl: %s\n", err);
                return 1;
            }
            return 0;
        }
        if (!strcmp(cmd, "convert") && optind + 2 < argc) {
            if (edcl_convert(argv[optind + 1], argv[optind + 2], mo.weights,
                             conv_progress, NULL, err, sizeof(err))) {
                fprintf(stderr, "edcl: %s\n", err);
                return 1;
            }
            return 0;
        }
        if (!strcmp(cmd, "selftest")) {
            co.verbose = verbose;
            co.metamonitor = 0;
            ctx = edcl_ctx_create(&co, err, sizeof(err));
            if (!ctx) {
                fprintf(stderr, "edcl: %s\n", err);
                return 1;
            }
            printf("device: %s [%s]\nprofile: %s (%s)\n",
                   edcl_ctx_device_name(ctx), edcl_ctx_platform_name(ctx),
                   edcl_profile_name(edcl_ctx_profile(ctx)),
                   edcl_ctx_profile_reason(ctx));
            edcl_ctx_destroy(ctx);
            printf("selftest: kernels built, OK\n");
            return 0;
        }
        fprintf(stderr, "edcl: unknown command '%s'\n", cmd);
        usage(stderr);
        return 2;
    }
    if (!model) {
        usage(stderr);
        return 2;
    }
    if (!bench && nimages == 0 && !chat) {
        fprintf(stderr, "edcl: give an image (-i), --chat or --bench\n");
        return 2;
    }
    /* An image without a question: describe it. */
    if (!bench && !chat && !task && !question)
        task = "caption";

    co.verbose = verbose;
    co.progress = on_progress;
    co.log = on_log;
    co.user = &verbose;
    ctx = edcl_ctx_create(&co, err, sizeof(err));
    if (!ctx)
        goto fail;
    m = edcl_model_load(ctx, model, &mo, err, sizeof(err));
    if (!m)
        goto fail;
    if (bench) {
        if (edcl_bench(m, stdout, err, sizeof(err)))
            goto fail;
        rc = 0;
        goto done;
    }
    for (i = 0; i < nimages; i++)
        if (edcl_image_read(images[i], &ro, &img[i], err, sizeof(err)))
            goto fail;
    s = edcl_session_create(m, err, sizeof(err));
    if (!s)
        goto fail;
    if (output && !(out = fopen(output, "w"))) {
        snprintf(err, sizeof(err), "%s: cannot write", output);
        goto fail;
    }
    if (stream && !strcmp(format, "text") && out == stdout)
        go.on_token = on_token;
    {
        char *q = NULL;
        edcl_answer *a = NULL;

        if (task) {
            edcl_norm n = ro.norm;

            if (n == EDCL_NORM_AUTO)
                n = EDCL_NORM_IMAGENET;
            q = task_question(task, sensor ? sensor : default_sensor(n, task),
                              question, nimages, err, sizeof(err));
            if (!q)
                goto fail;
        }
        else if (question)
            q = strdup(question);
        if (q) {
            if (verbose >= 2)
                fprintf(stderr, "edcl: question: %s\n", q);
            rc = edcl_chat(s, img, nimages, q, &go, &a, err, sizeof(err));
            free(q);
            if (rc)
                goto fail;
            print_answer(a, format, out, go.on_token != NULL);
            edcl_answer_free(a);
        }
        if (chat) {
            char line[8192];
            int first = !q;

            while (fgets(line, sizeof(line), stdin)) {
                line[strcspn(line, "\n")] = '\0';
                if (!line[0])
                    continue;
                rc = edcl_chat(s, img, first ? nimages : 0, line, &go, &a, err,
                               sizeof(err));
                first = 0;
                if (rc)
                    goto fail;
                print_answer(a, format, out, go.on_token != NULL);
                fflush(out);
                edcl_answer_free(a);
            }
        }
    }
    rc = 0;
    goto done;
fail:
    fprintf(stderr, "edcl: %s\n", err);
    rc = 1;
done:
    if (out && out != stdout)
        fclose(out);
    edcl_session_free(s);
    for (i = 0; i < nimages; i++)
        edcl_image_free(img[i]);
    edcl_model_free(m);
    edcl_ctx_destroy(ctx);
    return rc;
}
