#!/usr/bin/env python3
"""Golden token ids for the tokenizer test.

MODULE:     libedcl tests
AUTHOR(S):  Yann Chemin
PURPOSE:    Encode a corpus of strings with the Hugging Face slow
            LlamaTokenizer of transformers 4.37.2 (the version EarthDial
            was run with) and write ids and decoded text
            (skip_special_tokens=True) to tests/data/tokenizer_golden.jsonl.
            Run with a Python that has sentencepiece, and the 4.37.2 source
            on PYTHONPATH: ``git -C ~/dev/transformers archive v4.37.2
            src/transformers | tar -x -C DIR`` (its dependency version
            check must be disabled in that copy).

SPDX-License-Identifier: Unlicense
"""

import json
import sys

from transformers import LlamaTokenizer

SYSTEM = (
    "你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，"
    "英文名叫InternVL, 是一个有用无害的人工智能助手。"
)
TASKS = ["[caption]", "[classify]", "[identify]", "[grounding]", "[refer]",
         "[changedet]", "[treeclassify]"]
SENSORS = ["[s2_rgb_10]", "[l8_rgb_30]", "[s2_ms_10]", "[hr_rgb_0.5]",
           "[hr_rgb_temp_0.5]", "[hr_rgbi_0.5]", "[s1_vh_10]", "[s1_vh_1]"]
SPECIALS = ["<s>", "</s>", "<unk>", "<|endoftext|>", "<|assistant|>",
            "<|system|>", "<|end|>", "<|user|>", "<img>", "</img>",
            "<IMG_CONTEXT>", "<quad>", "</quad>", "<ref>", "</ref>", "<box>",
            "</box>", "<|placeholder1|>", "<|placeholder6|>"]


def prompt(question, n_ctx=3, history=()):
    s = "<|system|>\n" + SYSTEM + "<|end|>"
    for q, a in history:
        s += "<|user|>\n" + q + "<|end|>" + "<|assistant|>\n" + a + "<|end|>"
    s += "<|user|>\n" + question + "<|end|><|assistant|>\n"
    img = "<img>" + "<IMG_CONTEXT>" * n_ctx + "</img>"
    return s.replace("<image>", img)


def corpus():
    c = [
        "", " ", "  ", "a", " a", "a ", "  leading", "trailing  ",
        "Hello world", "Hello  world", "Hello\tworld", "Hello\nworld",
        "Hello\n\nworld\n", "\n", "\n\n", "\t", "\r\n",
        "Describe the image.", "What is in this image?",
        "Is there a river in the image? Answer yes or no.",
        "Classify the image into one of: forest, river, urban, farmland.",
        "The quick brown fox jumps over the lazy dog.",
        "Une image satellite montrant un champ de blé près de Nantes.",
        "Ça déborde : élévation, forêt, rivière, côte d'Opale, œuvre.",
        "Ünïcödé façade naïve café résumé",
        "数字 12345 和坐标 47.2184° N, 1.5536° W",
        "日本語のテキスト", "한국어 텍스트", "Русский текст", "العربية",
        "emoji 😀🛰️🌍🔥", "🛰", "👨‍👩‍👧", "a😀b",
        "0", "1", "12", "123", "1234567890", "3.14159", "-42", "1e-5",
        "1,000,000", "47.2184, -1.5536", "[[10, 20, 30, 40]]",
        "[[10, 20, 30, 40, 45]]", "{<10><20><30><40>|<45>}",
        "x1=12 y1=34 x2=56 y2=78", "EPSG:32630", "2026-12-18T09:24:00Z",
        "path/to/file.tif", "https://example.org/a?b=c&d=e",
        "C++ and C# and F#", "snake_case CamelCase kebab-case",
        "x" * 50, "ab" * 40, " ." * 20, "....", "!!!", "???", "---",
        "▁", "▁hello", "hello▁world", " ▁ ", "▁▁",
        "\u00a0nbsp", "zero\u200bwidth", "\u3000ideographic space",
        "tab\tseparated\tvalues", "multiple   spaces   here",
        "ends with newline\n", "  \n  mixed \t whitespace \n",
        SYSTEM,
        "<image>\nDescribe the image.",
        "<s>", "</s>", "<unk>", "<s>hello", "hello</s>", "hello </s> world",
        "hello</s>  world", "<|end|>", "<|end|>  x", "<|user|>\n hi",
        "<|assistant|>\n\n answer", "a<|end|>b", "a <|end|> b",
        "<img></img>", "<img> </img>", "<ref>car</ref><box>[[1, 2, 3, 4]]</box>",
        "<ref> the red car </ref>", "<quad>(1,2),(3,4)</quad>",
        "<|endoftext|>", "<|placeholder1|>x", "<IMG_CONTEXT><IMG_CONTEXT>",
        "<<s>>", "</s</s>>", "<img", "img>", "[caption", "caption]",
    ]
    for s in SPECIALS:
        c += [s, " " + s, s + " ", "x" + s + "y", "x " + s + " y",
              s + "\n" + "text"]
    for t in TASKS:
        for sn in SENSORS:
            c.append(t + " " + sn + " <image>\n Describe.")
        c.append(t + "What?")
        c.append(" " + t + " q")
    for sn in SENSORS:
        c.append(sn + "\n" + "question?")
    c += [
        prompt("<image>\n[caption] [hr_rgb_0.5] Describe the image."),
        prompt("[refer] [hr_rgb_0.5] <image> \n Give me the location of the plane"),
        prompt("[changedet] [hr_rgb_temp_0.5] <image> <image> \n What changed?"),
        prompt("<image>\nWhat is this?", n_ctx=5,
               history=[("<image>\nHi", "Hello! A field."),
                        ("More?", "  It has a road.  ")]),
        prompt("[classify] [s2_ms_10] <image>\nClassify. Answer in one word."),
        prompt("Text only question?"),
    ]
    for i in range(30):
        c.append(f"Region {i}: object at [[{i * 7 % 100}, {i * 13 % 100}, "
                 f"{(i * 7 + 20) % 100}, {(i * 13 + 15) % 100}]] angle {i * 3}")
    return c


def main():
    path = sys.argv[1]
    out = sys.argv[2]
    tok = LlamaTokenizer.from_pretrained(path)
    assert tok.legacy is False
    with open(out, "w", encoding="utf-8") as f:
        for s in corpus():
            ids = tok(s).input_ids
            dec = tok.decode(ids, skip_special_tokens=True)
            f.write(json.dumps({"text": s, "ids": ids, "decoded": dec},
                               ensure_ascii=False) + "\n")
    print(f"{len(corpus())} strings written to {out}")


if __name__ == "__main__":
    main()
