# edcl: EarthDial on OpenCL

`libedcl` runs [EarthDial](https://github.com/hiyamdebary/EarthDial)
(InternViT-300M image encoder, pixel shuffle, MLP projector, Phi-3-mini
language model: 4 billion parameters) on any OpenCL 1.2 device:
integrated, discrete and external GPUs, and CPUs through PoCL. No Python,
PyTorch or CUDA at run time.

It captions remote sensing images and classifies their land cover. It
answers questions about them, describes the changes between two dates and
finds objects as boxes. Input can be RGB, multispectral (Sentinel-2,
Landsat-8) or SAR, from any GDAL raster. Boxes come back in pixel, map and
WGS84 coordinates (GeoJSON).

- `libedcl.so.0` and `include/edcl.h`: the library; all the work is done here.
- `edcl`: the command (text, JSON for programs and language models, GeoJSON).
- `edcl` Python module: ctypes over the library, numpy in and out.
- `edcl-convert`: the numpy reference converter of the checkpoints.

## Build and install

```sh
sudo apt install cmake ocl-icd-opencl-dev opencl-c-headers libgdal-dev \
    libcurl4-openssl-dev libopenblas-dev pkgconf python3-numpy
cmake -S . -B build && cmake --build build -j
sudo cmake --install build
```

The host BLAS (pkg-config `blas`, on Debian the `libblas.so.3` alternative,
OpenBLAS when installed) serves the `cpu` profile's prefill;
`-DEDCL_BLAS=OFF` builds without it, and the CPU then runs the OpenCL
kernels for every product.

Debian packages (`libedcl0`, `libedcl-dev`, `edcl`, `python3-edcl`,
`edcl-convert`): `dpkg-buildpackage -us -uc -b`.

An OpenCL driver is needed. On Intel GPUs, use the compute-runtime (NEO):
it was 4.5 times faster than Mesa rusticl on similar work. On Debian
trixie, install 25.27.34303.5 and run `sudo ldconfig` afterwards.

## Weights

The first run of a variant downloads its checkpoint from Hugging Face
(`akshaydudhane/EarthDial_4B_<variant>`) and converts it into one `.edcl`
file:

- Location: `$HOME/models/earthdial/EarthDial_4B_<variant>/`, or
  `$EDCL_MODELS`.
- Size: about 8.3 GB downloaded, plus 4.8 GB for the q8 file.
- Downloads resume, and every file is checked against its LFS sha256.
- The requests are anonymous HTTPS with a generic user agent and no
  telemetry.
- Later runs make no network access. `--no-download` or `EDCL_OFFLINE=1`
  forbids it.

| Variant | Input | Status |
|---|---|---|
| `RGB` | RGB tiles, ImageNet normalisation | tested |
| `MS` | multispectral band groups (S2 12 bands, L8, RGBI) and S1 | tested |
| `Methane_UHI` | methane and urban heat island data | not downloaded, not tested |

`edcl info` shows the state of each variant. `edcl fetch RGB` downloads
without running.

## Command

```sh
edcl -m RGB -i scene.tif                          # caption (default task)
edcl -m RGB -i scene.tif -t classify
edcl -m RGB -i scene.tif -q "How many tennis courts are there?"
edcl -m RGB -i scene.tif -t refer -q "the airplane" -f geojson -o boxes.geojson
edcl -m RGB -i pre.tif -i post.tif -t changedet
edcl -m MS -i s2.tif -b 1,2,3,4,5,6,7,8,9,10,12,13 --norm s2_l2a -t classify
edcl -m RGB -i scene.tif --chat                   # more questions from stdin
edcl -m RGB --bench
```

`-f json` gives the following fields:

- `answer` and `tokens`;
- `prompt_tokens` and `reused_tokens`;
- `timings`, per stage;
- `device`, `profile` and `tiles`;
- `boxes`.

Greedy decoding is the default. `--beams 5` decodes as the authors'
evaluation does. See `edcl(1)` for all options.

## C

```c
#include <edcl.h>

edcl_ctx_options co;  edcl_model_options mo;
edcl_read_options ro; edcl_gen_options go;
edcl_image *img; edcl_answer *a; char err[512];

edcl_ctx_options_default(&co);
edcl_ctx *ctx = edcl_ctx_create(&co, err, sizeof err);
edcl_model_options_default(&mo);
edcl_model *m = edcl_model_load(ctx, "RGB", &mo, err, sizeof err);
edcl_read_options_default(&ro);
edcl_image_read("scene.tif", &ro, &img, err, sizeof err);
edcl_session *s = edcl_session_create(m, err, sizeof err);
edcl_gen_options_default(&go);
edcl_chat(s, &img, 1, "Describe the image.", &go, &a, err, sizeof err);
puts(edcl_answer_text(a));
```

Link with `pkg-config --cflags --libs edcl`, or `find_package(edcl)` and
`edcl::edcl` in CMake. `libedcl(3)` has the complete example.

## Python

```python
import edcl

with edcl.Context() as ctx, ctx.load("RGB") as model:
    img = edcl.Image.read("scene.tif")          # or edcl.Image.from_array(a)
    with model.session() as s:
        out = s.chat([img], "Describe the image.", on_token=print)
        print(out["answer"], out["timings"])
        print(s.chat([], "Is there water?")["answer"])   # reuses the cache
```

The module finds `libedcl.so.0` with `ctypes.util.find_library`, or
through `EDCL_LIBRARY`. It checks the ABI and raises `edcl.Error` with the
library's message.

## Devices and profiles

At start-up the library reads the device type, unified memory, memory
sizes and extensions, and from them derives a profile. `--profile` /
`profile=` forces one; a forced profile that cannot run is an error.

| Profile | Device | Strategy |
|---|---|---|
| `cpu` | CPU (PoCL) | host BLAS for products of 16 rows or more (prefill, ViT), kernels without local memory for decode, host-allocated buffers, tiled flash attention |
| `igpu` | GPU sharing host memory | mapped transfers, driver-placed buffers |
| `dgpu` | GPU on internal PCIe | weights resident, copies |
| `egpu` | GPU behind a slow link | weights resident, no streaming |

`EDCL_PROFILE_KERNELS=1` prints, per kernel, the calls, seconds, GFLOP/s
and GB/s.

## Performance

These figures are from an Intel i7-1165G7 with Iris Xe and NEO, on mains
power (AC online, battery fully charged, power profile "balanced"), on 18
December 2026. The weights were q8 and the key/value cache fp16.

| Stage | Time |
|---|---|
| ViT and projector, 1 tile | 1.11 s |
| Prefill, 512 tokens | 3.9 s (131 tokens/s) |
| Prefill, 2048 tokens | 17.4 s (117 tokens/s) |
| Decode, greedy | 4.0 tokens/s |
| Decode, 5 beams | 1.5 steps/s |
| Caption, 5 tiles (1364 prompt tokens) | ViT 5.3 s, prefill 12.3 s, decode 4.0 tokens/s |

Kernel rates against the device:

- Prefill GEMMs reach 850-1000 GFLOP/s, against an fp32 peak of about
  2.1 TFLOP/s.
- Measured read bandwidth is 32.7 GB/s. Decode is bound by that bandwidth:
  the Q8 GEMV reaches 15-19 GB/s.

The decode figures above predate the decode kernels of 19 December 2026
(one GEMV instance per beam count, coalesced decode attention). On the Iris
Xe those kernels give the same tokens; with another workload running on
the laptop, 5-beam decode went from 1.5 to 2.4 steps/s on the bench.

On an AMD Radeon Pro WX 7100 (Polaris, 16 GiB, Mesa rusticl with
`RUSTICL_ENABLE=radeonsi`, profile `dgpu`), on 19 December 2026, while a
`llama-server` kept the GPU busy (so these are lower bounds), the 5-tile
caption took ViT 3.5-4.5 s and prefill 7.4 s, and decoded:

| Run | Before the decode kernels | After |
|---|---|---|
| RGB caption, greedy | 7.5 tokens/s | 11.6 tokens/s |
| RGB caption, 5 beams | 3.2 tokens/s | 6.1 tokens/s |
| MS classify, greedy | 5.0-5.9 tokens/s | 11.7 tokens/s |

There the Q8 GEMV went from 30 to 59-66 GB/s and the decode attention from
25-32 to 57-84 GB/s, against 160 GB/s for a plain read probe. The tokens are
identical to the Iris Xe's.

Through PoCL with the `cpu` profile, on 19 December 2026, a single-tile
caption (340 prompt tokens) gave the same tokens with and without the
host BLAS (`EDCL_BLAS=0` turns it off):

| CPU | Prefill, kernels | Prefill, OpenBLAS | BLAS rate |
|---|---|---|---|
| i7-1165G7, 4 cores (another workload running) | 450 s | 20.6 s | 170 GFLOP/s |
| Ryzen 9 3950X, 16 cores (Ollama using about 9 cores) | 83-86 s | 16.2 s | 170-214 GFLOP/s |

BLAS and its dequantisation loops use one thread per physical core:
`OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` override that. With
OpenBLAS's OpenMP build, 32 threads on the 3950X ran at 65-125 GFLOP/s,
against 170-214 with 16. The thread counts are set around each product
and restored afterwards, so a host program keeps its own. Decode on the
CPU (1.2-1.6 tokens/s) still runs the OpenCL kernels.

### Against PyTorch on the same CPU

On 20 December 2026 the same single-tile caption ran on the Ryzen 9 3950X.
The prompt was 338 tokens, decoding was greedy and each answer was 43
tokens. Every run was pinned to 4 physical cores (`taskset -c 0-3`, 4
threads) on an otherwise idle desktop on mains power, and started only
after 5 minutes at idle temperature. The PyTorch reference is EarthDial's
own `InternVLChatModel`, run with transformers 4.37.2, torch 2.6 (Debian)
and bf16 weights. It was given the same pixels and prompt ids as edcl.

| Run | ViT and projector | Prefill | Decode | Total |
|---|---|---|---|---|
| PyTorch, bf16 | 60.8 s | 80.1 s | 3.0 tokens/s | 154.8 s |
| edcl on PoCL, `cpu` profile, bf16 weights | 13.4 s | 12.3 s | 2.9 tokens/s | 40.5 s |
| edcl on PoCL, `cpu` profile, q8 weights | 13.7 s | 12.5 s | 1.5 tokens/s | 55.4 s |
| edcl, Radeon Pro WX 7100 (`dgpu`), bf16 weights | 0.5 s | 1.3 s | 8.0 tokens/s | 7.3 s |

The Radeon run comes from `tests/dbg_dump`, which also copied the
debugging tensors back to the host, so its times are slight overestimates.
The PyTorch timing script is `tests/pytorch_time.py`.

- **Speed:** on the CPU, edcl runs the image and prompt stages 4.5 to 6.5
  times faster than PyTorch, and decodes at the same speed with bf16
  weights.
- **Weight format on a CPU:** q8 decodes at half the speed of bf16 there,
  so bf16 is the better choice on a CPU. The q8 default suits GPUs, whose
  decode is bound by memory bandwidth.
- **Tokens:** the three edcl runs gave identical tokens. PyTorch in bf16
  differed in one token, a box coordinate of 43 instead of 47, because it
  also computes in bf16, whereas edcl computes in fp32 from bf16 weights.
  edcl's agreement with fp32 PyTorch is given under Fidelity.

## Fidelity

The port reproduces EarthDial's Python inference, transformers 4.37.2 and
Pillow, and was checked against them:

| Stage | Check |
|---|---|
| Tokenizer | ids and decoded text identical to the slow `LlamaTokenizer` on 330 strings |
| Preprocessing, RGB tiles | bit-exact with Pillow bicubic and `dynamic_preprocess` |
| Preprocessing, MS / UHI / S1 | within 1e-5 / 1e-4 / 2e-3 |
| Forward pass, bf16 file against fp32 PyTorch (RGB and MS) | logits within 3e-4 relative (cosine 0.99999996), same top-5 tokens |
| Generation | greedy, beam 2/3/5 (`BeamSearchScorer` semantics) and long-RoPE prompts: token-identical to EarthDial + transformers 4.37.2 on 30 cases with small random models |
| Converter | C converter byte-identical to `tools/edcl-convert.py` (q8, q4, bf16) |

Tests:

- `build/test_kernels`: kernels against host references.
- `python/tests`: the Python module.
- `tests/convert_test.py`: the C converter against the reference.
- `tests/tokenizer_test.py` and `tests/preprocess_test.py`.
- `tests/pytorch_time.py`: PyTorch CPU timing on a `dbg_dump` directory.
- `tests/reference.py` and `tests/generate_reference.py`: the PyTorch
  comparisons. These need EarthDial's environment.
- `ctest` runs the C and Python tests.

## Licences

- This port: [Unlicense](LICENSE) (public domain).
- EarthDial code: MIT (IBM Research). The port contains none of its files.
- Base models: Phi-3-mini (MIT) and InternViT-300M (MIT).
- Weights: not distributed with edcl, but downloaded by the user under
  their own terms. `EarthDial_4B_MS` is tagged Apache-2.0.
  `EarthDial_4B_RGB` carries no licence tag, so check with the authors
  before redistributing the weights or their results commercially.

## Caveats

- **Band order** is not detected: it is the order in the file, and a
  normalisation preset expects a fixed one (Sentinel-2 has 12 bands here,
  without B10). A band count that does not match the preset is an error.
- **BigEarthNet S2 pooling** is `average` in EarthDial's classification
  evaluation and `bilinear` everywhere else: the `pooling` key of that
  dataset is misspelled `'po,oling'` in the evaluation script, so the code
  falls back to the `average` default. `--pool` keeps the `bilinear`
  default of the training path; pass `--pool average` to compare with
  published BigEarthNet S2 numbers.
- **Box coordinates** are in 0..100 over the whole image (the GeoChat
  convention), not pixels of the 448 grid; `--box-scale` changes it.
- **Methane_UHI** has not been run: its weights are not downloaded, so
  its tasks (`uhi`, and the `l8_ms_30` and `hyper_rgb_3` sensors) are
  untested.

Progress is also reported to
[MetaMonitor](https://github.com/YannChemin/MetaMonitor) (`--no-metamonitor`
or `metamonitor=False` turns it off).
