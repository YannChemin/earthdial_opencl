#!/usr/bin/env python3
"""Write a tiny random EarthDial checkpoint for the generation tests.

MODULE:     libedcl tests
AUTHOR(S):  Yann Chemin
PURPOSE:    Build EarthDial's own InternVLChatModel with the real tokenizer
            and the structure of EarthDial_4B_RGB, but 2 ViT layers of
            width 128 (2 heads of 64) and 2 Phi-3 layers of width 192 (2
            heads of 96), random weights stored in bfloat16, and
            original_max_position_embeddings 512 so that prompts over 512
            tokens use the long RoPE factors. lm_head is scaled so that
            next-token distributions are peaked (beam search then has
            clear winners) and the <|end|> row is boosted so that some
            hypotheses finish.

            make_tiny.py <EarthDial_4B_RGB dir> <out dir> [--seed N]

SPDX-License-Identifier: Unlicense
"""

import argparse
import copy
import json
import os
import shutil

import torch

from reference import import_earthdial

FILES = ["tokenizer.model", "tokenizer_config.json", "added_tokens.json",
         "special_tokens_map.json", "generation_config.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eos-boost", type=float, default=1.6)
    ap.add_argument("--eos-like", type=int, default=-1,
                    help="make <|end|> compete with this token's row")
    a = ap.parse_args()
    import sys

    sys.path.insert(0, os.environ.get("EARTHDIAL_SRC", os.path.expanduser("~/dev/EarthDial/src")))
    import_earthdial()
    from earthdial.model.internvl_chat.configuration_internvl_chat import InternVLChatConfig
    from earthdial.model.internvl_chat.modeling_internvl_chat import InternVLChatModel

    cfg = json.load(open(os.path.join(a.src, "config.json")))
    tiny = copy.deepcopy(cfg)
    v = tiny["vision_config"]
    v.update(hidden_size=128, num_attention_heads=2, intermediate_size=256,
             num_hidden_layers=2, use_flash_attn=False)
    llm = tiny["llm_config"]
    llm.update(hidden_size=192, num_attention_heads=2, num_key_value_heads=2,
               intermediate_size=384, num_hidden_layers=2,
               original_max_position_embeddings=512)
    rs = llm["rope_scaling"]
    half = 96 // 2
    rs["short_factor"] = [1.0 + 0.02 * i for i in range(half)]
    rs["long_factor"] = [1.0 + 0.5 * i for i in range(half)]
    llm["attn_implementation"] = "eager"
    llm["_attn_implementation"] = "eager"
    torch.manual_seed(a.seed)
    model = InternVLChatModel(InternVLChatConfig(**tiny)).float()
    sd = model.state_dict()
    g = torch.Generator().manual_seed(a.seed)
    out = {}
    for k, t in sd.items():
        if t.ndim == 1 and ("norm" in k or k.endswith("ls1") or k.endswith("ls2")
                            or ".0.weight" in k and k.startswith("mlp1")):
            x = 1.0 + 0.1 * torch.randn(t.shape, generator=g)
        elif t.ndim == 1:
            x = 0.02 * torch.randn(t.shape, generator=g)
        else:
            fan_in = t[0].numel()
            x = torch.randn(t.shape, generator=g) / fan_in ** 0.5
        if k == "language_model.lm_head.weight":
            x = x * 6.0
            x[32007] *= a.eos_boost
            if a.eos_like >= 0:
                x[32007] = x[a.eos_like] + 0.35 * x[32007] / a.eos_boost
        if k == "language_model.model.embed_tokens.weight":
            x = x * 0.5
        out[k] = x.to(torch.bfloat16).contiguous()
    os.makedirs(a.out, exist_ok=True)
    from safetensors.torch import save_file

    shard = "model-00001-of-00001.safetensors"
    save_file(out, os.path.join(a.out, shard), metadata={"format": "pt"})
    json.dump({"metadata": {"total_size": sum(t.numel() * 2 for t in out.values())},
               "weight_map": {k: shard for k in out}},
              open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
    json.dump(tiny, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    for f in FILES:
        shutil.copy(os.path.join(a.src, f), os.path.join(a.out, f))
    print(f"tiny EarthDial in {a.out}: {sum(t.numel() for t in out.values()) / 1e6:.1f} M parameters")


if __name__ == "__main__":
    main()
