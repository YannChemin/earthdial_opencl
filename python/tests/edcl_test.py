"""Tests of the edcl ctypes binding.

SPDX-License-Identifier: Unlicense
"""

import numpy as np
import pytest

import edcl


def test_abi_and_version():
    assert edcl._lib.edcl_abi_version() == edcl.ABI_VERSION
    assert edcl.library_version().count(".") == 2


def test_models_dir():
    assert edcl.default_models_dir()


def test_bad_options_raise():
    with pytest.raises(edcl.Error):
        edcl.Context(profile="tpu")
    with pytest.raises(edcl.Error):
        edcl.weights_status("RGB", "q3")


def test_context(ctx):
    assert ctx.device_name
    assert ctx.profile in ("cpu", "igpu", "dgpu", "egpu")
    assert ctx.profile_reason


def test_image_from_array_layouts(rgb_array):
    with edcl.Image.from_array(rgb_array, tiling="single") as a:
        assert a.shape == (3, 200, 300)
        assert a.tiles == 1
        pa = a.pixels()
    bip = np.ascontiguousarray(np.moveaxis(rgb_array, 0, -1))
    with edcl.Image.from_array(bip, layout="bip", tiling="single") as b:
        pb = b.pixels()
    assert pa.shape == (1, 3, 448, 448)
    np.testing.assert_array_equal(pa, pb)
    # A non-contiguous view is converted once, with the same result.
    with edcl.Image.from_array(bip.transpose(2, 0, 1), tiling="single") as c:
        np.testing.assert_array_equal(c.pixels(), pa)


def test_image_dynamic_tiles(rgb_array):
    with edcl.Image.from_array(rgb_array) as img:
        # 300 x 200 (aspect 1.5): 3 x 2 grid plus the thumbnail.
        assert img.tiles == 7
        assert img.geotransform is None


def test_ms_needs_norm():
    a = np.ones((12, 64, 64), np.float32)
    with pytest.raises(edcl.Error):
        edcl.Image.from_array(a)
    with edcl.Image.from_array(a, norm="s2_l2a") as img:
        assert img.tiles == 4


def test_image_read_missing():
    with pytest.raises(edcl.Error):
        edcl.Image.read("/nonexistent/x.tif")


def test_tokenizer_round_trip(model):
    ids = model.tokenize("Describe the image.")
    assert ids == [20355, 915, 278, 1967, 29889]
    assert model.detokenize(ids) == "Describe the image."
    assert model.info["vocab_size"] == 32035


def test_chat_streams_and_matches(model, rgb_array, test_image):
    img = (
        edcl.Image.read(test_image, tiling="single")
        if test_image
        else edcl.Image.from_array(rgb_array, tiling="single")
    )
    pieces = []
    with model.session() as s:
        out = s.chat([img], "Describe the image.", max_new_tokens=12, on_token=pieces.append)
    assert out["answer"]
    assert out["tiles"] == [1]
    assert 0 < len(out["tokens"]) <= 12
    assert "".join(pieces).strip().startswith(out["answer"][:5])
    # Greedy decoding is deterministic: a new session gives the same tokens.
    with model.session() as s:
        again = s.chat([img], "Describe the image.", max_new_tokens=12)
    assert again["tokens"] == out["tokens"]
    img.close()


def test_multi_turn_reuses_cache(model, rgb_array):
    img = edcl.Image.from_array(rgb_array, tiling="single")
    with model.session() as s:
        s.chat([img], "Describe the image.", max_new_tokens=6)
        second = s.chat([], "What colours dominate?", max_new_tokens=6)
    assert second["reused_tokens"] > 256
