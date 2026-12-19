#!/usr/bin/env python3
"""PyTorch fp32 reference for libedcl, from EarthDial's own modules.

MODULE:     libedcl tests
AUTHOR(S):  Yann Chemin
PURPOSE:    Recompute what build/dbg_dump recorded (ViT embeddings and
            layers, projector output, LLM input embeddings, hidden states,
            last-position logits) with EarthDial's InternVisionModel,
            InternVLChatModel.extract_feature and the bundled
            Phi3DecoderLayer, in float32 on the CPU. The 3.8 B language
            model does not fit in 15 GB at fp32, so its layers are built,
            run over the whole prompt and freed one at a time (the "split
            reference"). Inputs are the dump's own pixels and prompt ids,
            which tests/preprocess_test.py and tests/tokenizer_test.py
            check against EarthDial's preprocessing and the 4.37.2
            tokenizer.

            reference.py <dump dir> <safetensors dir> [--json out.json]

            Needs torch, transformers, einops, timm and safetensors (the
            EarthDial tree is imported from $EARTHDIAL_SRC, default
            ~/dev/EarthDial/src, with a stub for the unused peft import).

SPDX-License-Identifier: Unlicense
"""

import argparse
import importlib.machinery
import json
import os
import sys
import time
import types

import numpy as np
import torch

ED_SRC = os.environ.get("EARTHDIAL_SRC", os.path.expanduser("~/dev/EarthDial/src"))


def import_earthdial():
    if "peft" not in sys.modules:
        peft = types.ModuleType("peft")
        peft.__spec__ = importlib.machinery.ModuleSpec("peft", None)
        peft.LoraConfig = object
        peft.get_peft_model = lambda *a, **k: None
        sys.modules["peft"] = peft
    sys.path.insert(0, ED_SRC)
    from earthdial.model.internvl_chat import modeling_intern_vit as miv
    from earthdial.model.internvl_chat import configuration_intern_vit as civ
    from earthdial.model.internvl_chat.modeling_internvl_chat import InternVLChatModel
    from earthdial.model.phi3 import modeling_phi3 as mp
    from earthdial.model.phi3.configuration_phi3 import Phi3Config

    return miv, civ, InternVLChatModel, mp, Phi3Config


class Weights:
    """Tensors of a sharded safetensors checkpoint, read on demand as fp32."""

    def __init__(self, d):
        from safetensors import safe_open

        self.dir = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.files = {}
        self.open = safe_open

    def get(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = self.open(os.path.join(self.dir, f), "pt")
        return self.files[f].get_tensor(name).float()

    def prefix(self, p):
        return {k[len(p):]: self.get(k) for k in self.map if k.startswith(p)}


def stats(name, ref, got):
    ref = np.asarray(ref, np.float64).ravel()
    got = np.asarray(got, np.float64).ravel()
    if ref.shape != got.shape:
        return {"name": name, "error": f"shape {got.shape} vs reference {ref.shape}"}
    d = np.abs(ref - got)
    scale = np.abs(ref).max() + 1e-30
    cos = float(ref @ got / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-30))
    return {"name": name, "max_abs": float(d.max()), "max_rel": float(d.max() / scale),
            "rms_rel": float(np.sqrt((d ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-30)),
            "cosine": cos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("hf_dir")
    ap.add_argument("--json")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    miv, civ, Chat, mp, Phi3Config = import_earthdial()
    cfg = json.load(open(os.path.join(a.hf_dir, "config.json")))
    meta = json.load(open(os.path.join(a.dump, "meta.json")))
    W = Weights(a.hf_dir)
    res = []

    def dump(name):
        shape = meta[name]
        return np.fromfile(os.path.join(a.dump, name + ".f32"), np.float32).reshape(shape)

    # Vision. "groups": MS band groups fused after the ViT (one tile of
    # tokens), else dynamic tiles.
    T = meta["tiles"]
    ms = meta.get("groups", 0)
    pix = torch.from_numpy(np.fromfile(os.path.join(a.dump, "pixels.f32"), np.float32)
                           .reshape(T, 3, 448, 448).copy())
    vcfg = civ.InternVisionConfig(**cfg["vision_config"])
    vcfg.use_flash_attn = False
    t0 = time.time()
    vit = miv.InternVisionModel(vcfg).float().eval()
    vit.load_state_dict(W.prefix("vision_model."))
    out = vit(pixel_values=pix, output_hidden_states=True, return_dict=True)
    hs = out.hidden_states
    for name, ref in [("vit.embed", hs[0]), ("vit.layer.0", hs[1]), ("vit.layer.11", hs[12]),
                      ("vit.layer.23", hs[24]), ("vit.out", out.last_hidden_state)]:
        if name in meta:
            res.append(stats(name, ref.reshape(-1, ref.shape[-1]).numpy(), dump(name)))
    # Projector through extract_feature itself.
    stub = types.SimpleNamespace(select_layer=cfg.get("select_layer", -1),
                                 downsample_ratio=cfg.get("downsample_ratio", 0.5),
                                 ps_version=cfg.get("ps_version", "v2"), vision_model=vit)
    stub.pixel_shuffle = lambda x, scale_factor=0.5: Chat.pixel_shuffle(stub, x, scale_factor)
    D, H = vcfg.hidden_size, cfg["llm_config"]["hidden_size"]
    k = int(1 / stub.downsample_ratio) ** 2
    stub.mlp1 = torch.nn.Sequential(torch.nn.LayerNorm(D * k), torch.nn.Linear(D * k, H),
                                    torch.nn.GELU(), torch.nn.Linear(H, H))
    stub.mlp1.load_state_dict(W.prefix("mlp1."))
    if ms:
        # sequential_vit_features with bilinear pooling, then chat()'s
        # extract_feature on the fused [1, 1024, 1024] features.
        groups = [g[None, 1:, :] for g in out.last_hidden_state]
        pooled = Chat.bilinear_interpolate_and_concat(None, groups)
        res = [r for r in res if r["name"] != "vit.out"]
        res.append(stats("vit.out", pooled.reshape(-1, D).numpy(), dump("vit.out")))
        feats = Chat.extract_feature(stub, pooled.reshape(1, 1024, D)).reshape(-1, H)
    else:
        feats = Chat.extract_feature(stub, pix).reshape(-1, H)
    if "proj.out" in meta:
        res.append(stats("proj.out", feats.numpy(), dump("proj.out")))
    del vit, out, hs
    t_vit = time.time() - t0

    # Language model, one layer at a time.
    ids = [int(x) for x in open(os.path.join(a.dump, "prompt_ids.txt")).read().split()]
    N = len(ids)
    emb = W.get("language_model.model.embed_tokens.weight")
    x = emb[torch.tensor(ids)].clone()
    del emb
    sel = torch.tensor(ids) == 32013
    assert int(sel.sum()) == feats.shape[0], (int(sel.sum()), feats.shape)
    x[sel] = feats
    if "llm.embeds" in meta:
        m = meta["llm.embeds"][0]
        res.append(stats("llm.embeds", x[:m].numpy(), dump("llm.embeds")))
    pcfg = Phi3Config(**cfg["llm_config"])
    pcfg._attn_implementation = "eager"
    h = x[None]
    pos = torch.arange(N)[None]
    mask = torch.full((N, N), torch.finfo(torch.float32).min).triu(1)[None, None]
    t0 = time.time()
    for li in range(pcfg.num_hidden_layers):
        layer = mp.Phi3DecoderLayer(pcfg, li).float().eval()
        layer.load_state_dict(W.prefix(f"language_model.model.layers.{li}."))
        h = layer(h, attention_mask=mask, position_ids=pos)[0]
        del layer
        name = f"llm.layer.{li}"
        if name in meta:
            res.append(stats(name, h[0, -1:].numpy(), dump(name)))
        print(f"\rlayer {li + 1}/{pcfg.num_hidden_layers}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    norm = mp.Phi3RMSNorm(H, eps=pcfg.rms_norm_eps)
    norm.weight.data = W.get("language_model.model.norm.weight")
    last = norm(h[0, -1:])
    logits = (last @ W.get("language_model.lm_head.weight").T).float()[0]
    t_llm = time.time() - t0
    got = dump("llm.logits")[0]
    st = stats("llm.logits", logits.numpy(), got)
    ref_top = torch.topk(logits, 5).indices.tolist()
    got_top = np.argsort(-got)[:5].tolist()
    st["top5_ref"] = ref_top
    st["top5_got"] = got_top
    st["argmax_equal"] = ref_top[0] == got_top[0]
    res.append(st)
    toks = [int(t) for t in open(os.path.join(a.dump, "tokens.txt")).read().split()]
    report = {"tensors": res, "first_token_ref": ref_top[0],
              "first_token_got": toks[0] if toks else None,
              "seconds": {"vit": t_vit, "llm": t_llm}, "prompt_tokens": N}
    for r in res:
        if "error" in r:
            print(f"{r['name']:14s} ERROR {r['error']}")
        else:
            print(f"{r['name']:14s} max_rel {r['max_rel']:.3e}  rms_rel {r['rms_rel']:.3e}  "
                  f"cos {r['cosine']:.8f}")
    print("top5 reference", ref_top, "libedcl", got_top)
    if a.json:
        json.dump(report, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
