"""The C converter (libedcl edcl_convert) against tools/edcl-convert.py.

SPDX-License-Identifier: Unlicense

A synthetic EarthDial-shaped checkpoint is written with numpy (bf16,
f16 and f32 tensors, LayerScale vectors, a 4D patch embedding, a fused
gate/up matrix, rows with ties and all-zero blocks), converted by both
implementations in q8, q4 and bf16, and the two files compared: same
tensor table, identical blob bytes, same parsed header. Needs a
tokenizer.model: $EDCL_TEST_TOKENIZER, or the one of a downloaded
variant; skipped otherwise.

Run: EDCL_LIBRARY=build/libedcl.so.0 python3 -m pytest tests/convert_test.py
"""

import ctypes
import importlib.machinery
import importlib.util
import json
import os
import shutil
import struct

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _lib():
    path = os.environ.get("EDCL_LIBRARY", os.path.join(ROOT, "build", "libedcl.so.0"))
    lib = ctypes.CDLL(path)
    lib.edcl_convert.restype = ctypes.c_int
    lib.edcl_convert.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
    ]
    return lib


def _pyconv():
    """The reference converter: $EDCL_CONVERT (installed, no suffix) or
    tools/edcl-convert.py."""
    path = os.environ.get("EDCL_CONVERT", os.path.join(ROOT, "tools", "edcl-convert.py"))
    loader = importlib.machinery.SourceFileLoader("edcl_convert", path)
    spec = importlib.util.spec_from_loader("edcl_convert", loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tokenizer():
    cands = [os.environ.get("EDCL_TEST_TOKENIZER")]
    base = os.environ.get("EDCL_MODELS", os.path.expanduser("~/models/earthdial"))
    for v in ("EarthDial_4B_RGB", "EarthDial_4B_MS", "EarthDial_4B_Methane_UHI"):
        cands.append(os.path.join(base, v, "tokenizer.model"))
    for c in cands:
        if c and os.path.exists(c):
            return c
    pytest.skip("no tokenizer.model available")


def _bf16(a):
    b = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def _write_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for name, (dtype, arr) in tensors.items():
        if dtype == "BF16":
            raw = _bf16(arr).tobytes()
        elif dtype == "F16":
            raw = arr.astype(np.float16).tobytes()
        else:
            raw = arr.astype(np.float32).tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    tok = _tokenizer()
    d = tmp_path_factory.mktemp("ckpt")
    rng = np.random.default_rng(7)
    D, F, H, I, V = 64, 96, 96, 128, 40
    r = lambda *s: rng.standard_normal(s).astype(np.float32) * 0.05  # noqa: E731
    t = {
        "vision_model.embeddings.class_embedding": ("BF16", r(1, 1, D)),
        "vision_model.embeddings.patch_embedding.weight": ("BF16", r(D, 3, 14, 14)),
        "vision_model.embeddings.patch_embedding.bias": ("BF16", r(D)),
        "vision_model.embeddings.position_embedding": ("BF16", r(1, 5, D)),
        "vision_model.encoder.layers.0.attn.qkv.weight": ("BF16", r(3 * D, D)),
        "vision_model.encoder.layers.0.attn.proj.weight": ("BF16", r(D, D)),
        "vision_model.encoder.layers.0.attn.proj.bias": ("BF16", r(D)),
        "vision_model.encoder.layers.0.ls1": ("BF16", r(D) * 10),
        "vision_model.encoder.layers.0.ls2": ("F32", r(D) * 10),
        "vision_model.encoder.layers.0.mlp.fc1.weight": ("BF16", r(F, D)),
        "vision_model.encoder.layers.0.mlp.fc2.weight": ("F16", r(D, F)),
        "vision_model.encoder.layers.0.mlp.fc2.bias": ("BF16", r(D)),
        "vision_model.encoder.layers.0.norm1.weight": ("BF16", r(D) + 1),
        "mlp1.0.weight": ("BF16", r(4 * D) + 1),
        "mlp1.1.weight": ("BF16", r(H, 4 * D)),
        "mlp1.1.bias": ("BF16", r(H)),
        "language_model.model.embed_tokens.weight": ("BF16", r(V, H)),
        "language_model.model.layers.0.self_attn.qkv_proj.weight": ("BF16", r(3 * H, H)),
        "language_model.model.layers.0.mlp.gate_up_proj.weight": ("BF16", r(2 * I, H)),
        "language_model.model.layers.0.mlp.down_proj.weight": ("BF16", r(H, I)),
        "language_model.model.layers.0.input_layernorm.weight": ("BF16", r(H) + 1),
        "language_model.lm_head.weight": ("BF16", r(V, H)),
        # Columns not a multiple of 32: stays bf16 in the quantised files.
        "language_model.model.odd.weight": ("BF16", r(8, 40)),
    }
    # Edge cases for the quantisers: an all-zero block, a block with tied
    # maxima of opposite sign, halves exactly at the rounding boundary.
    w = t["language_model.lm_head.weight"][1]
    w[0, :32] = 0.0
    w[1, :32] = 0.0
    w[1, 3], w[1, 9] = -0.5, 0.5
    w[2, :32] = np.arange(32, dtype=np.float32) / 31.0 * 0.25
    _write_safetensors(d / "model-00001-of-00001.safetensors", t)
    with open(d / "model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": {k: "model-00001-of-00001.safetensors" for k in t}}, f)
    with open(d / "config.json", "w") as f:
        json.dump({"architectures": ["InternVLChatModel"], "downsample_ratio": 0.5}, f)
    with open(d / "added_tokens.json", "w") as f:
        json.dump({"<|end|>": 32007, "<IMG_CONTEXT>": 32013}, f)
    with open(d / "generation_config.json", "w") as f:
        json.dump({"eos_token_id": 32007}, f)
    shutil.copy(tok, d / "tokenizer.model")
    return str(d)


def _read(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:8] == b"EDCL0001"
    (hl,) = struct.unpack("<Q", data[8:16])
    return json.loads(data[16 : 16 + hl]), data


@pytest.mark.parametrize("weights,code", [("q8", 0), ("q4", 1), ("bf16", 2)])
def test_c_matches_reference(checkpoint, tmp_path, weights, code):
    c_out, py_out = str(tmp_path / "c.edcl"), str(tmp_path / "py.edcl")
    err = ctypes.create_string_buffer(1024)
    rc = _lib().edcl_convert(checkpoint.encode(), c_out.encode(), code, None, None, err, 1024)
    assert rc == 0, err.value.decode()
    _pyconv().convert(checkpoint, py_out, weights, log=None)

    hc, dc = _read(c_out)
    hp, dp = _read(py_out)
    for key in ("format", "weights", "source", "transforms", "config", "generation_config",
                "tokenizer_config", "added_tokens", "special_tokens_map"):
        assert hc[key] == hp[key], key
    tc, tp = hc["tokenizer"], hp["tokenizer"]
    assert tc["pieces"] == tp["pieces"]
    assert tc["types"] == tp["types"]
    np.testing.assert_array_equal(np.float32(tc["scores"]), np.float32(tp["scores"]))
    for k in tc:
        if k not in ("pieces", "scores", "types"):
            assert tc[k] == tp[k], k

    names_c = [t["name"] for t in hc["tensors"]]
    assert names_c == [t["name"] for t in hp["tensors"]]
    assert not any(n.endswith((".ls1", ".ls2")) for n in names_c)
    for a, b in zip(hc["tensors"], hp["tensors"]):
        for k in ("dtype", "shape", "nbytes", "sbytes"):
            assert a.get(k) == b.get(k), (a["name"], k)
        blob_c = dc[a["offset"] : a["offset"] + a["nbytes"]]
        blob_p = dp[b["offset"] : b["offset"] + b["nbytes"]]
        assert blob_c == blob_p, a["name"]
        if "sbytes" in a:
            assert dc[a["soffset"] : a["soffset"] + a["sbytes"]] == dp[b["soffset"] : b["soffset"] + b["sbytes"]], a["name"]

    types = {t["name"]: t["dtype"] for t in hc["tensors"]}
    lin = {"q8": "q8_0", "q4": "q4_0", "bf16": "bf16"}[weights]
    assert types["language_model.lm_head.weight"] == lin
    assert types["language_model.model.odd.weight"] == "bf16"
    assert types["language_model.model.embed_tokens.weight"] == "bf16"
    assert types["vision_model.encoder.layers.0.attn.qkv.weight"] == ("f32" if weights == "bf16" else "bf16")
    shape = {t["name"]: t["shape"] for t in hc["tensors"]}
    assert shape["vision_model.embeddings.patch_embedding.weight"] == [64, 588]


def test_layerscale_and_interleave(checkpoint, tmp_path):
    """Values of the bf16 file against the transformations applied by hand."""
    out = str(tmp_path / "b.edcl")
    _pyconv().convert(checkpoint, out, "bf16", log=None)
    h, data = _read(out)
    tab = {t["name"]: t for t in h["tensors"]}
    conv = _pyconv()
    where = conv.open_shards(checkpoint)

    def get(name, dtype=np.float32):
        t = tab[name]
        return np.frombuffer(data, dtype, t["nbytes"] // np.dtype(dtype).itemsize, t["offset"])

    pre = "vision_model.encoder.layers.0."
    w = where[pre + "mlp.fc2.weight"].f32(pre + "mlp.fc2.weight")
    ls2 = where[pre + "ls2"].f32(pre + "ls2")
    np.testing.assert_array_equal(get(pre + "mlp.fc2.weight").reshape(w.shape), w * ls2[:, None])
    b = where[pre + "attn.proj.bias"].f32(pre + "attn.proj.bias")
    ls1 = where[pre + "ls1"].f32(pre + "ls1")
    np.testing.assert_array_equal(get(pre + "attn.proj.bias"), b * ls1)

    n = "language_model.model.layers.0.mlp.gate_up_proj.weight"
    gu = where[n].f32(n)
    out_rows = (get(n, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(gu.shape)
    half = gu.shape[0] // 2
    np.testing.assert_array_equal(out_rows[0:4], gu[0:4])
    np.testing.assert_array_equal(out_rows[4:8], gu[half : half + 4])
    np.testing.assert_array_equal(out_rows[8:12], gu[4:8])


def test_q8_dequant_error(checkpoint):
    """Q8_0 round trip within half a quantisation step per element."""
    conv = _pyconv()
    where = conv.open_shards(checkpoint)
    n = "language_model.model.layers.0.self_attn.qkv_proj.weight"
    w = where[n].f32(n)
    q, s = conv.quant_q8(w)
    d = np.repeat(s.astype(np.float32), 32, axis=1)
    err = np.abs(q.astype(np.float32) * d - w)
    assert np.all(err <= d * 0.5 + 1e-7 + np.abs(w) * 1e-3)
