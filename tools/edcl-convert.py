#!/usr/bin/env python3
"""Reference converter from an EarthDial Hugging Face directory to .edcl.

MODULE:     edcl-convert
AUTHOR(S):  Yann Chemin
PURPOSE:    numpy implementation of the .edcl conversion done in C by
            libedcl (src/convert.c), kept as the reference the tests
            compare the C converter against: same tensor table, same
            transformations (LayerScale folding, 2D patch embedding,
            gate/up rows interleaved by fours), same encodings (f32,
            bf16 round-to-nearest-even, Q8_0, Q4_0 with half scales).

SPDX-License-Identifier: Unlicense

Usage: edcl-convert SRC_DIR OUT.edcl [--weights q8|q4|bf16]

Only numpy is needed: safetensors files are read directly (numpy has no
bfloat16, so the safetensors package cannot load them).
"""

import argparse
import json
import os
import struct
import sys

import numpy as np

MAGIC = b"EDCL0001"
ALIGN = 256


def round_up(x, a=ALIGN):
    return (x + a - 1) // a * a


# Safetensors.


class Shard:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            (hl,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hl))
        size = os.path.getsize(path)
        if hl + 8 > size:
            sys.exit("{}: truncated safetensors header".format(path))
        self.map = np.memmap(path, dtype=np.uint8, mode="r")
        self.base = 8 + hl
        self.tensors = {}
        for name, v in header.items():
            if name == "__metadata__":
                continue
            if v["dtype"] not in ("BF16", "F16", "F32"):
                sys.exit("{}: tensor {}: unsupported dtype {}".format(path, name, v["dtype"]))
            a, b = v["data_offsets"]
            if self.base + b > size:
                sys.exit(
                    "{}: tensor {} lies past the end of the file (incomplete download?)".format(path, name)
                )
            self.tensors[name] = (v["dtype"], tuple(v["shape"]), self.base + a, self.base + b)

    def f32(self, name):
        dt, shape, a, b = self.tensors[name]
        raw = self.map[a:b]
        if dt == "F32":
            return raw.view(np.float32).reshape(shape).copy()
        u = raw.view(np.uint16)
        if dt == "F16":
            return u.view(np.float16).astype(np.float32).reshape(shape)
        return (u.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def open_shards(src):
    idx = os.path.join(src, "model.safetensors.index.json")
    files = []
    if os.path.exists(idx):
        with open(idx) as f:
            wm = json.load(f).get("weight_map") or {}
        for fn in wm.values():
            if fn not in files:
                files.append(fn)
        if not files:
            sys.exit("{}: no weight_map".format(idx))
    else:
        files = ["model.safetensors"]
    shards = [Shard(os.path.join(src, fn)) for fn in files]
    where = {}
    for s in shards:
        for n in s.tensors:
            where[n] = s
    return where


# Encodings.


def f32_to_bf16(x):
    """Round to nearest even; NaN kept quiet."""
    b = np.ascontiguousarray(x, np.float32).view(np.uint32)
    nan = (b & 0x7FFFFFFF) > 0x7F800000
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)
    r[nan] = ((b[nan] >> 16) | 0x40).astype(np.uint16)
    return r


def lround(x):
    """C lroundf: halves away from zero, exact in float32."""
    a = np.abs(x)
    f = np.floor(a)
    r = f + ((a - f) >= 0.5)
    return np.copysign(r, x)


def quant_q8(w):
    """Q8_0 rows: int8 values and half scales, d = max|x| / 127."""
    rows, cols = w.shape
    v = w.reshape(rows, cols // 32, 32)
    amax = np.abs(v).max(axis=2)
    s = (amax / np.float32(127.0)).astype(np.float32).astype(np.float16)
    d = s.astype(np.float32)
    with np.errstate(divide="ignore"):
        idv = np.where(d > 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    q = lround((v * idv[:, :, None]).astype(np.float32))
    q = np.clip(q, -127, 127).astype(np.int8)
    return q.reshape(rows, cols), s


def quant_q4(w):
    """Q4_0 rows: d = m / -8 with m the element of largest magnitude
    (first on ties), q = clamp(round(x / d) + 8, 0, 15), byte i holding
    element i (low nibble) and element i + 16 (high nibble)."""
    rows, cols = w.shape
    v = w.reshape(rows, cols // 32, 32)
    arg = np.abs(v).argmax(axis=2)
    mx = np.take_along_axis(v, arg[:, :, None], axis=2)[:, :, 0]
    s = (mx / np.float32(-8.0)).astype(np.float32).astype(np.float16)
    d = s.astype(np.float32)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    q = lround((v * idv[:, :, None]).astype(np.float32)) + 8
    q = np.clip(q, 0, 15).astype(np.uint8)
    packed = q[:, :, :16] | (q[:, :, 16:] << 4)
    return packed.reshape(rows, cols // 2), s


# Tokenizer (sentencepiece_model.proto, the fields libedcl reads).


def _varint(b, p):
    v = shift = 0
    while True:
        c = b[p]
        p += 1
        v |= (c & 0x7F) << shift
        if not c & 0x80:
            return v, p
        shift += 7


def _fields(b):
    p = 0
    while p < len(b):
        key, p = _varint(b, p)
        field, wt = key >> 3, key & 7
        if wt == 0:
            v, p = _varint(b, p)
        elif wt == 1:
            v, p = b[p : p + 8], p + 8
        elif wt == 5:
            v, p = b[p : p + 4], p + 4
        elif wt == 2:
            n, p = _varint(b, p)
            v, p = b[p : p + n], p + n
        else:
            raise ValueError("unsupported protobuf wire type {}".format(wt))
        yield field, wt, v


def tokenizer_json(path):
    with open(path, "rb") as f:
        data = f.read()
    pieces, scores, types = [], [], []
    tok = {
        "model_type": 1,
        "byte_fallback": 0,
        "add_dummy_prefix": 1,
        "remove_extra_whitespaces": 1,
        "escape_whitespaces": 1,
        "precompiled_charsmap": 0,
        "normalizer": "",
    }
    for field, wt, v in _fields(data):
        if field == 1 and wt == 2:
            piece, score, typ = b"", 0.0, 1
            for f2, w2, x in _fields(v):
                if f2 == 1 and w2 == 2:
                    piece = x
                elif f2 == 2 and w2 == 5:
                    (score,) = struct.unpack("<f", x)
                elif f2 == 3 and w2 == 0:
                    typ = x
            pieces.append(piece.decode("utf-8", "surrogateescape"))
            scores.append(score)
            types.append(typ)
        elif field == 2 and wt == 2:
            for f2, w2, x in _fields(v):
                if f2 == 3 and w2 == 0:
                    tok["model_type"] = x
                elif f2 == 35 and w2 == 0:
                    tok["byte_fallback"] = x
        elif field == 3 and wt == 2:
            for f2, w2, x in _fields(v):
                if f2 == 1 and w2 == 2:
                    tok["normalizer"] = x.decode()
                elif f2 == 2 and w2 == 2:
                    tok["precompiled_charsmap"] = int(len(x) > 0)
                elif f2 == 3 and w2 == 0:
                    tok["add_dummy_prefix"] = x
                elif f2 == 4 and w2 == 0:
                    tok["remove_extra_whitespaces"] = x
                elif f2 == 5 and w2 == 0:
                    tok["escape_whitespaces"] = x
    if not pieces:
        sys.exit("{}: no sentencepiece pieces".format(path))
    tok["pieces"], tok["scores"], tok["types"] = pieces, scores, types
    return tok


# Conversion.


def out_type(name, ndim, weights):
    matrix = ndim >= 2 and name.endswith(".weight")
    if not matrix or "norm" in name or "position_embedding" in name or "class_embedding" in name:
        return "f32"
    if name.startswith("language_model."):
        if "embed_tokens" in name:
            return "bf16"
        return {"q8": "q8_0", "q4": "q4_0", "bf16": "bf16"}[weights]
    return "f32" if weights == "bf16" else "bf16"


def load_json(src, fn, required):
    p = os.path.join(src, fn)
    if not os.path.exists(p):
        if required:
            sys.exit("{}: missing".format(p))
        return None
    with open(p) as f:
        return json.load(f)


def ls_name(name):
    for part, ls in ((".attn.proj.", ".ls1"), (".mlp.fc2.", ".ls2")):
        i = name.find(part)
        if i >= 0:
            return name[:i] + ls
    return None


def convert(src, out, weights="q8", log=print):
    where = open_shards(src)
    names = sorted(where, key=lambda s: s.encode())
    table = []
    for n in names:
        if n.endswith(".ls1") or n.endswith(".ls2"):
            continue
        dt, shape, _, _ = where[n].tensors[n]
        shape = list(shape)
        if "patch_embedding.weight" in n and len(shape) == 4:
            shape = [shape[0], shape[1] * shape[2] * shape[3]]
        rows = shape[0] if len(shape) >= 2 else 1
        cols = int(np.prod(shape[1:] if len(shape) >= 2 else shape))
        t = out_type(n, len(shape), weights)
        if t in ("q8_0", "q4_0") and cols % 32:
            t = "bf16"
        if "gate_up_proj" in n and rows % 8:
            sys.exit("{}: rows not a multiple of 8".format(n))
        if t == "f32":
            nb, sb = rows * cols * 4, 0
        elif t == "bf16":
            nb, sb = rows * cols * 2, 0
        else:
            nb = rows * cols // (1 if t == "q8_0" else 2)
            sb = rows * (cols // 32) * 2
        table.append({"name": n, "dtype": t, "shape": shape, "rows": rows, "cols": cols, "nbytes": nb, "sbytes": sb})

    header = {
        "format": 1,
        "weights": weights,
        "source": src,
        "transforms": ["ls_folded", "patch_embed_2d", "gate_up_interleave4"],
        "config": load_json(src, "config.json", True),
        "generation_config": load_json(src, "generation_config.json", False),
        "tokenizer_config": load_json(src, "tokenizer_config.json", False),
        "added_tokens": load_json(src, "added_tokens.json", True),
        "special_tokens_map": load_json(src, "special_tokens_map.json", False),
        "tokenizer": tokenizer_json(os.path.join(src, "tokenizer.model")),
    }
    # Two passes: offsets depend on the header size, which depends on
    # the offsets' digits; lay out after a generous estimate, then pad.
    base = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    data0 = round_up(16 + len(base) + len(table) * 256 + 64 + 32)
    pos = data0
    tensors = []
    for t in table:
        e = {"name": t["name"], "dtype": t["dtype"], "shape": t["shape"], "offset": pos, "nbytes": t["nbytes"]}
        t["offset"] = pos
        pos = round_up(pos + t["nbytes"])
        if t["sbytes"]:
            e["soffset"], e["sbytes"] = pos, t["sbytes"]
            t["soffset"] = pos
            pos = round_up(pos + t["sbytes"])
        tensors.append(e)
    header["tensors"] = tensors
    hb = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    if 16 + len(hb) > data0:
        sys.exit("header larger than planned")
    hb += b" " * (data0 - 16 - len(hb))

    tmp = out + ".part"
    with open(tmp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k, t in enumerate(table):
            n = t["name"]
            w = where[n].f32(n).reshape(t["rows"], t["cols"])
            ls = ls_name(n)
            if ls and ls in where:
                lv = where[ls].f32(ls).reshape(-1)
                if lv.size != t["rows"] and not (t["rows"] == 1 and lv.size == t["cols"]):
                    sys.exit("{}: LayerScale size mismatch".format(n))
                if t["rows"] == 1:
                    w = (w * lv[None, :]).astype(np.float32)
                else:
                    w = (w * lv[:, None]).astype(np.float32)
            if "gate_up_proj" in n and len(t["shape"]) == 2:
                half = t["rows"] // 2
                r = np.arange(t["rows"])
                b, j = r // 8, r % 8
                srcr = np.where(j < 4, b * 4 + j, half + b * 4 + (j - 4))
                w = w[srcr]
            f.seek(t["offset"])
            if t["dtype"] == "f32":
                f.write(np.ascontiguousarray(w, np.float32).tobytes())
            elif t["dtype"] == "bf16":
                f.write(f32_to_bf16(w.reshape(-1)).tobytes())
            else:
                q, s = quant_q8(w) if t["dtype"] == "q8_0" else quant_q4(w)
                f.write(q.tobytes())
                f.seek(t["soffset"])
                f.write(s.view(np.uint16).tobytes())
            if log:
                log("convert {:5.1f} % {}".format(100.0 * (k + 1) / len(table), n))
        f.truncate()
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", help="Hugging Face model directory (safetensors, config, tokenizer.model)")
    ap.add_argument("out", help="output .edcl file")
    ap.add_argument("--weights", choices=("q8", "q4", "bf16"), default="q8")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args()
    convert(a.src, a.out, a.weights, log=None if a.quiet else (lambda m: print(m, file=sys.stderr)))


if __name__ == "__main__":
    main()
