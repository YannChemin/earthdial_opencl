"""Preprocessing of libedcl against EarthDial's own Python code.

MODULE:     libedcl tests
AUTHOR(S):  Yann Chemin
PURPOSE:    Run dynamic_preprocess, build_transform, MultiChannelResize and
            bilinear_interpolate_and_concat, taken from the EarthDial source
            tree ($EARTHDIAL_SRC, default ~/dev/EarthDial) with ast so that
            its heavy imports are not needed, on synthetic images, and
            compare with build/prep_dump. Needs numpy, torch, torchvision,
            Pillow and GDAL.

SPDX-License-Identifier: Unlicense
"""

import ast
import math
import os
import pathlib
import subprocess

import numpy as np
import pytest

gdal_mod = pytest.importorskip("osgeo.gdal")
gdal_mod.UseExceptions()

torch = pytest.importorskip("torch")
T = pytest.importorskip("torchvision.transforms")
Image = pytest.importorskip("PIL.Image")
gdal = pytest.importorskip("osgeo.gdal")

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOL = ROOT / "build" / "prep_dump"
ED = pathlib.Path(os.environ.get("EARTHDIAL_SRC", os.path.expanduser("~/dev/EarthDial")))
DATASET = ED / "src/earthdial/train/dataset.py"
CONSTANTS = ED / "src/earthdial/train/constants.py"
MODELING = ED / "src/earthdial/model/internvl_chat/modeling_internvl_chat.py"
S = 448


def extract(path, names, env):
    """Exec the named top-level functions/classes (or methods) of a file."""
    tree = ast.parse(path.read_text())
    nodes = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            node.decorator_list = []
            nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    return env


@pytest.fixture(scope="module")
def ed():
    if not TOOL.exists() or not DATASET.exists():
        pytest.skip("build/prep_dump or the EarthDial source is missing")
    from torchvision.transforms.functional import InterpolationMode
    import torch.nn.functional as F

    env = {"T": T, "torch": torch, "F": F, "InterpolationMode": InterpolationMode,
           "math": math, "np": np}
    exec(CONSTANTS.read_text(), env)
    extract(DATASET, {"find_closest_aspect_ratio", "dynamic_preprocess",
                      "MultiChannelResize", "build_transform", "expand2square"}, env)
    extract(MODELING, {"bilinear_interpolate_and_concat"}, env)
    return env


def run_c(tmp_path, img, norm, tiling="dynamic", max_tiles=6, uhi=0, bands=None):
    out = tmp_path / "out.f32"
    args = [str(TOOL), "image", str(img), str(out), norm, tiling, str(max_tiles), str(uhi)]
    if bands:
        args.append(",".join(map(str, bands)))
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    nt, gw, gh = map(int, r.stdout.split())
    return np.fromfile(out, np.float32).reshape(nt, 3, S, S), (gw, gh)


def rgb_image(tmp_path, w, h, seed, ext="png"):
    rng = np.random.default_rng(seed)
    # Smooth structure plus noise, so the resampler is exercised on edges.
    y, x = np.mgrid[0:h, 0:w]
    base = 127 + 100 * np.sin(x / 7.0 + seed) * np.cos(y / 11.0)
    a = np.stack([base, 255 - base, (x * 3 + y) % 256], -1)
    a = np.clip(a + rng.normal(0, 25, a.shape), 0, 255).astype(np.uint8)
    p = tmp_path / f"rgb_{w}x{h}.{ext}"
    Image.fromarray(a, "RGB").save(p)
    return p


@pytest.mark.parametrize("w,h,max_tiles", [
    (448, 448, 6), (300, 500, 6), (1000, 700, 6), (2000, 120, 6),
    (97, 1203, 6), (640, 480, 12), (1024, 1024, 6), (800, 600, 1),
    (513, 512, 4), (224, 224, 6)])
def test_rgb_dynamic(ed, tmp_path, w, h, max_tiles):
    p = rgb_image(tmp_path, w, h, w + h)
    c, grid = run_c(tmp_path, p, "imagenet", max_tiles=max_tiles)
    img = Image.open(p).convert("RGB")
    tiles = ed["dynamic_preprocess"](img, image_size=S, use_thumbnail=True, max_num=max_tiles)
    tf = ed["build_transform"](is_train=False, input_size=S, normalize_type="imagenet")
    ref = torch.stack([tf(t) for t in tiles]).numpy()
    assert c.shape == ref.shape
    # Identical 8-bit pixels give identical floats.
    assert np.abs(c - ref).max() < 1e-6


def test_rgb_single(ed, tmp_path):
    p = rgb_image(tmp_path, 700, 300, 5)
    c, _ = run_c(tmp_path, p, "imagenet", tiling="single")
    tf = ed["build_transform"](is_train=False, input_size=S, normalize_type="imagenet")
    ref = tf(Image.open(p).convert("RGB")).numpy()[None]
    assert np.abs(c - ref).max() < 1e-6


def test_grid_order(ed):
    # The C table must give the same choice as the Python set iteration.
    for mx in range(1, 13):
        for w, h in [(100, 100), (200, 100), (100, 200), (300, 100), (448 * 3, 448 * 2),
                     (896, 448), (1000, 333), (50, 600), (448 * 6, 448)]:
            ratios = sorted({(i, j) for n in range(1, mx + 1) for i in range(1, n + 1)
                             for j in range(1, n + 1) if 1 <= i * j <= mx},
                            key=lambda x: x[0] * x[1])
            ed["find_closest_aspect_ratio"](w / h, ratios, w, h, S)


def ms_tif(tmp_path, nb, w, h, seed, dtype=gdal.GDT_UInt16, scale=3000):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    arr = np.stack([scale * (1 + np.sin(x / (5.0 + b) + y / 9.0)) / 2 + rng.normal(0, 50, (h, w))
                    for b in range(nb)]).clip(0, 65535)
    if dtype != gdal.GDT_Float32:
        arr = np.round(arr).astype(np.uint16)
    p = tmp_path / f"ms_{nb}_{w}x{h}.tif"
    ds = gdal.GetDriverByName("GTiff").Create(str(p), w, h, nb, dtype)
    for b in range(nb):
        ds.GetRasterBand(b + 1).WriteArray(arr[b])
    ds = None
    return p, arr


def ms_reference(ed, arr, norm):
    tf = ed["build_transform"](is_train=False, input_size=S, normalize_type=norm)
    pv = torch.tensor(np.array(arr), dtype=torch.float32).unsqueeze(0)
    pv = torch.stack([tf(x) for x in pv])[0]
    groups = []
    for i in range(0, pv.shape[0], 3):
        sub = pv[i:i + 3]
        if sub.shape[0] < 3:
            sub = torch.cat([sub] + [sub[-1:]] * (3 - sub.shape[0]), 0)
        groups.append(sub)
    return torch.stack(groups).numpy()


@pytest.mark.parametrize("nb,norm,w,h", [
    (12, "s2_l2a", 120, 120), (12, "s2_l2a", 64, 64), (10, "s2_norm", 32, 32),
    (8, "l8_norm", 100, 80), (4, "rgbm_norm", 500, 500), (4, "tree_norm", 304, 304),
    (5, "s2_norm", 448, 448)])
def test_ms(ed, tmp_path, nb, norm, w, h):
    p, arr = ms_tif(tmp_path, nb, w, h, nb * w)
    c, _ = run_c(tmp_path, p, norm)
    ref = ms_reference(ed, arr, norm)
    assert c.shape == ref.shape
    rel = np.abs(c - ref).max() / max(np.abs(ref).max(), 1e-6)
    assert rel < 1e-5, rel


def test_ms_band_count_checked(tmp_path):
    p, _ = ms_tif(tmp_path, 5, 32, 32, 1)
    r = subprocess.run([str(TOOL), "image", str(p), str(tmp_path / "x"), "s2_l2a",
                        "dynamic", "6", "0"], capture_output=True, text=True)
    assert r.returncode != 0 and "12 bands" in r.stderr


def test_uhi(ed, tmp_path):
    cv2 = pytest.importorskip("cv2")
    p, arr = ms_tif(tmp_path, 8, 150, 130, 3)
    c, _ = run_c(tmp_path, p, "l8_norm", uhi=1)
    a = np.stack([cv2.resize(b.astype(np.float32), (S, S), interpolation=cv2.INTER_LINEAR)
                  for b in arr.astype(np.float32)])
    ref = ms_reference(ed, a, "l8_norm")
    rel = np.abs(c - ref).max() / np.abs(ref).max()
    assert rel < 1e-4, rel


@pytest.mark.parametrize("w,h", [(800, 800), (300, 200), (448, 448)])
def test_s1(ed, tmp_path, w, h):
    p = rgb_image(tmp_path, w, h, 7, ext="jpg")
    c, _ = run_c(tmp_path, p, "s1")
    tf = ed["build_transform"](is_train=False, input_size=S, normalize_type="s1")
    ref = tf(Image.open(p).convert("RGB")).numpy()[None]
    # The JPEG decoders of GDAL and Pillow may differ by one level.
    rel = np.abs(c - ref).max() / np.abs(ref).max()
    assert rel < 2e-3, rel


@pytest.mark.parametrize("G,pool", [(1, "bilinear"), (2, "bilinear"), (4, "bilinear"),
                                    (3, "bilinear"), (5, "bilinear"), (4, "average"),
                                    (4, "sum"), (4, "max")])
def test_ms_pool(ed, tmp_path, G, pool):
    rng = np.random.default_rng(G)
    feats = rng.normal(0, 1, (G, 1024, 1024)).astype(np.float32)
    feats.tofile(tmp_path / "in.f32")
    r = subprocess.run([str(TOOL), "pool", str(tmp_path / "in.f32"), str(G), "1024", "1024",
                        pool, str(tmp_path / "out.f32")])
    assert r.returncode == 0
    c = np.fromfile(tmp_path / "out.f32", np.float32).reshape(1024, 1024)
    t = [torch.from_numpy(f)[None] for f in feats]
    if pool == "bilinear":
        ref = ed["bilinear_interpolate_and_concat"](None, t).numpy().reshape(1024, 1024)
    elif pool == "average":
        ref = torch.stack(t).mean(0)[0].numpy()
    elif pool == "sum":
        ref = torch.stack(t).sum(0)[0].numpy()
    else:  # Upstream returns (values, indices); the values are what is meant.
        ref = torch.stack(t).max(0).values[0].numpy()
    assert np.abs(c - ref).max() < 1e-5


CLASSIFICATION = (ED / "src/earthdial/eval/rs_classification/classification_test.py")


def ds_collections():
    """The evaluation dataset table, read from the EarthDial source."""
    tree = ast.parse(CLASSIFICATION.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") == "ds_collections" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("ds_collections not found")


def test_bigearthnet_s2_pooling_typo():
    """Settle TODO Section 2.4: which pooling does BigEarthNet S2 use?

    The 'pooling' key of BigEarthNet_S2 is spelled 'po,oling' in
    classification_test.py, so ClassificationDataset.__init__ takes its
    default, 'average' -- not the 'bilinear' the other multispectral
    datasets use, and not the value 'average' the typo was meant to give
    (which is the same, so the typo is harmless for the result, but the
    mechanism is what a reader has to know).

    It is only reached for the multispectral branch of __getitem__: the
    RGB datasets (AID, UCM, WHU_19, BigEarthNet_RGB) never call
    sequential_vit_features and pass 'pooling': None. edcl's --pool
    default stays 'bilinear', which is what dataloader.py (the training
    path) uses for every MS dataset.
    """
    if not CLASSIFICATION.exists():
        pytest.skip("the EarthDial source is missing")
    ds = ds_collections()
    ben = ds["BigEarthNet_S2"]
    assert "pooling" not in ben and "po,oling" in ben
    # The default of ClassificationDataset.__init__, as written upstream.
    assert ben["po,oling"] == "average"
    assert ben["normalization"] == "s2_l2a" and ben["bands"] == 12
    # Every other multispectral dataset spells it, and asks for bilinear.
    ms = {k: v.get("pooling") for k, v in ds.items() if "bands" in v}
    assert ms == {"rs_LCZ_test": "bilinear", "TreeSatAI": "bilinear",
                  "BigEarthNet_S2": None, "STARCOP_test": "bilinear",
                  "UHI_test": "bilinear"}
    # The RGB datasets have no pooling at all.
    assert all(v.get("pooling") is None and "bands" not in v
               for v in ds.values() if "bands" not in v)
