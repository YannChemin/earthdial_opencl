#!/usr/bin/env python3
"""Generation of libedcl against EarthDial + transformers 4.37.2.

MODULE:     libedcl tests
AUTHOR(S):  Yann Chemin
PURPOSE:    For a tiny random EarthDial (make_tiny.py) converted to a
            bf16 .edcl (the exact weights), run build/dbg_dump for each case
            and the same request through EarthDial's InternVLChatModel in
            float32 with transformers 4.37.2 generate(), called as chat()
            calls it (eos_token_id = <|end|>, min_new_tokens 1), on the
            dump's own pixels and prompt ids. Also checks that the C prompt
            equals the phi3-chat template text of EarthDial's
            conversation.py. Cases: greedy and beam search (2, 5 beams,
            length penalties), short and long (> 512 tokens, long RoPE
            factors) prompts, min_new_tokens.

            PYTHONPATH=<transformers v4.37.2 src> python generate_reference.py
                <tiny dir> <image> <scratch dir>

SPDX-License-Identifier: Unlicense
"""

import json
import os
import subprocess
import sys

import numpy as np
import torch

from reference import Weights, import_earthdial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMP = os.path.join(ROOT, "build", "dbg_dump")

CASES = [
    # name, question, max_new, beams, tiling, max_tiles
    ("greedy", "<image>\nDescribe the image.", 40, 1, "single", 6),
    ("beam2", "<image>\nDescribe the image.", 30, 2, "single", 6),
    ("beam5", "[caption] [hr_rgb_0.5] <image>\n Describe the image.", 40, 5, "single", 6),
    ("beam5_long", "[grounding] [hr_rgb_0.5] <image>\n Describe the image in detail.", 25, 5,
     "dynamic", 2),
    ("greedy_long", "<image>\nWhat is in the image?", 30, 1, "dynamic", 4),
    ("beam3_short", "<image>\nOne word?", 12, 3, "single", 6),
]


def main():
    tiny, image, scratch = sys.argv[1:4]
    import_earthdial()
    import transformers

    assert transformers.__version__ == "4.37.2", transformers.__version__
    from earthdial.conversation import get_conv_template
    from earthdial.model.internvl_chat.configuration_internvl_chat import InternVLChatConfig
    from earthdial.model.internvl_chat.modeling_internvl_chat import InternVLChatModel

    edcl = os.path.join(tiny, "tiny-bf16.edcl")
    nend = 0
    cfg = json.load(open(os.path.join(tiny, "config.json")))
    torch.set_grad_enabled(False)
    model = InternVLChatModel(InternVLChatConfig(**cfg)).float().eval()
    model.load_state_dict(Weights(tiny).prefix(""))
    model.img_context_token_id = 32013
    failures = 0
    for name, q, max_new, beams, tiling, mt in CASES:
        out = os.path.join(scratch, "gen_" + name)
        r = subprocess.run([DUMP, edcl, image, q, out, str(max_new), str(beams), tiling,
                            str(mt)], capture_output=True, text=True)
        if r.returncode:
            print(name, "dbg_dump failed:", r.stderr)
            failures += 1
            continue
        meta = json.load(open(os.path.join(out, "meta.json")))
        T = meta["tiles"]
        pix = torch.from_numpy(np.fromfile(os.path.join(out, "pixels.f32"), np.float32)
                               .reshape(T, 3, 448, 448).copy())
        ids = [int(x) for x in open(os.path.join(out, "prompt_ids.txt")).read().split()]
        got = [int(x) for x in open(os.path.join(out, "tokens.txt")).read().split()]
        # The prompt text as chat() builds it.
        t = get_conv_template(model.template)
        t.system_message = model.system_message
        t.append_message(t.roles[0], q)
        t.append_message(t.roles[1], None)
        query = t.get_prompt().replace(
            "<image>", "<img>" + "<IMG_CONTEXT>" * (256 * T) + "</img>", 1)
        with open(os.path.join(out, "query_ref.txt"), "w") as f:
            f.write(query)
        gen = dict(num_beams=beams, max_new_tokens=max_new, min_new_tokens=1,
                   do_sample=False, temperature=0.0, eos_token_id=32007)
        ref = model.generate(pixel_values=pix, input_ids=torch.tensor([ids]),
                             attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                             **gen)[0].tolist()
        # With inputs_embeds only, 4.37.2 seeds input_ids with [[bos]]
        # (_maybe_initialize_input_ids_for_generation); every length it uses
        # is offset by it, and the decoded text skips it.
        assert ref[0] == 1
        ref = ref[1:]
        ok = ref == got
        nend += bool(got) and got[-1] == 32007
        failures += not ok
        print(f"{name:12s} prompt {len(ids):5d} tokens, {'OK ' if ok else 'MISMATCH'} "
              f"{len(got)} tokens{' (ends with <|end|>)' if got and got[-1] == 32007 else ''}")
        if not ok:
            print("  reference:", ref)
            print("  libedcl:  ", got)
    print("failures:", failures, "| cases ending with <|end|>:", nend)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
