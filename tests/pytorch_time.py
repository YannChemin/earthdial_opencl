#!/usr/bin/env python3
"""PyTorch CPU bf16 timing of EarthDial, for the libedcl README (TODO P10.3).

MODULE:     libedcl tests
AUTHOR(S):  Yann Chemin
PURPOSE:    Run EarthDial's InternVLChatModel in bfloat16 on the CPU with
            transformers 4.37.2 on the pixels and prompt ids that
            build/dbg_dump wrote, greedy, and time the ViT and projector,
            the prefill (up to the first new token) and the decode. The
            tokens are compared with the dump's own.

            pytorch_time.py <dump dir> <safetensors dir> <threads> <max_new>

SPDX-License-Identifier: Unlicense
"""

import importlib.machinery
import json
import os
import sys
import time
import types

import numpy as np
import torch


def stub(name, **attrs):
    """Register an empty module, so that unused imports resolve."""
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    mod.__path__ = []
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


class DropPath(torch.nn.Module):
    """The identity: drop path does nothing in eval mode."""

    def __init__(self, *a, **k):
        super().__init__()

    def forward(self, x):
        return x


def main():
    dump, hf, threads, max_new = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    stub("peft", LoraConfig=object, get_peft_model=lambda *a, **k: None)
    stub("timm")
    stub("timm.models")
    stub("timm.models.layers", DropPath=DropPath)
    sys.path.insert(0, os.environ.get("EARTHDIAL_SRC", os.path.expanduser("~/dev/EarthDial/src")))
    import transformers

    assert transformers.__version__ == "4.37.2", transformers.__version__
    from earthdial.model.internvl_chat.modeling_internvl_chat import InternVLChatModel

    t0 = time.time()
    model = InternVLChatModel.from_pretrained(hf, torch_dtype=torch.bfloat16).eval()
    model.img_context_token_id = 32013
    t_load = time.time() - t0

    meta = json.load(open(os.path.join(dump, "meta.json")))
    T = meta["tiles"]
    pix = torch.from_numpy(np.fromfile(os.path.join(dump, "pixels.f32"), np.float32)
                           .reshape(T, 3, 448, 448).copy()).to(torch.bfloat16)
    ids = [int(x) for x in open(os.path.join(dump, "prompt_ids.txt")).read().split()]
    got = [int(x) for x in open(os.path.join(dump, "tokens.txt")).read().split()]

    # Time extract_feature (ViT and projector) inside generate().
    marks = {}
    extract = model.extract_feature

    def timed_extract(p):
        t = time.time()
        r = extract(p)
        marks["vit"] = time.time() - t
        return r

    model.extract_feature = timed_extract

    # The streamer gets [[bos]] first (generation from inputs_embeds), then
    # one token per step: its time stamps split prefill from decode.
    class Stamps:
        def __init__(self):
            self.t = []

        def put(self, v):
            self.t.append(time.time())

        def end(self):
            pass

    st = Stamps()
    gen = dict(num_beams=1, max_new_tokens=max_new, min_new_tokens=1, do_sample=False,
               temperature=0.0, eos_token_id=32007)
    t0 = time.time()
    ref = model.generate(pixel_values=pix, input_ids=torch.tensor([ids]),
                         attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                         streamer=st, **gen)[0].tolist()
    t_all = time.time() - t0
    ref = ref[1:]
    n = len(ref)
    first = st.t[1] - t0
    prefill = first - marks["vit"]
    decode = st.t[-1] - st.t[1]
    same = sum(a == b for a, b in zip(ref, got))
    out = dict(torch=torch.__version__, threads=threads, tiles=T, prompt_tokens=len(ids),
               load_s=round(t_load, 2), vit_s=round(marks["vit"], 2),
               prefill_s=round(prefill, 2), decode_s=round(decode, 2),
               tokens=n, tokens_per_s=round((n - 1) / decode, 3) if n > 1 else None,
               total_s=round(t_all, 2), edcl_tokens=len(got),
               identical=ref == got, same_positions=same)
    print(json.dumps(out))
    if ref != got:
        print("pytorch:", ref)
        print("libedcl:", got)


if __name__ == "__main__":
    main()
