"""Tokenizer of libedcl against the transformers 4.37.2 slow tokenizer.

MODULE:     libedcl tests
AUTHOR(S):  Yann Chemin
PURPOSE:    Feed the corpus of tests/data/tokenizer_golden.jsonl (written
            by make_tokenizer_golden.py) to build/tok_dump and require
            identical ids and decoded text. $EDCL_TEST_MODEL names the
            .edcl (default: the RGB q8 file under ~/models/earthdial).

SPDX-License-Identifier: Unlicense
"""

import json
import os
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "data" / "tokenizer_golden.jsonl"
TOOL = ROOT / "build" / "tok_dump"
MODEL = pathlib.Path(
    os.environ.get(
        "EDCL_TEST_MODEL",
        os.path.expanduser("~/models/earthdial/EarthDial_4B_RGB/RGB-q8.edcl"),
    )
)


def load():
    return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def results():
    if not TOOL.exists() or not MODEL.exists():
        pytest.skip("build/tok_dump or the .edcl model is missing")
    cases = load()
    stdin = "".join(json.dumps(c["text"]) + "\n" for c in cases)
    out = subprocess.run(
        [str(TOOL), str(MODEL)], input=stdin, capture_output=True, text=True,
        check=True,
    ).stdout.splitlines()
    assert len(out) == 2 * len(cases)
    return [
        (c, [int(x) for x in out[2 * i].split()], json.loads(out[2 * i + 1]))
        for i, c in enumerate(cases)
    ]


def test_corpus_size():
    assert len(load()) >= 200


def test_ids(results):
    bad = [(c["text"], c["ids"], ids) for c, ids, _ in results if ids != c["ids"]]
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"


def test_decode(results):
    bad = [(c["text"], c["decoded"], d) for c, _, d in results if d != c["decoded"]]
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"
