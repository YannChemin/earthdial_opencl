"""Shared fixtures for the edcl Python tests.

SPDX-License-Identifier: Unlicense

The model tests need the RGB Q8 weights already present (no download);
they are skipped otherwise. EDCL_TEST_IMAGE names an RGB GeoTIFF to use;
the default is a small synthetic array.
"""

import os

import numpy as np
import pytest

import edcl


@pytest.fixture(scope="session")
def ctx():
    with edcl.Context(metamonitor=False) as c:
        yield c


@pytest.fixture(scope="session")
def model(ctx):
    if edcl.weights_status("RGB", "q8") != "present":
        pytest.skip("RGB q8 weights not converted")
    m = ctx.load("RGB", weights="q8", download=False)
    yield m
    m.close()


@pytest.fixture()
def rgb_array():
    rng = np.random.default_rng(1)
    a = np.zeros((3, 200, 300), np.uint8)
    a[0] = np.linspace(0, 255, 300, dtype=np.uint8)[None, :]
    a[1] = np.linspace(0, 255, 200, dtype=np.uint8)[:, None]
    a[2] = rng.integers(0, 255, (200, 300), dtype=np.uint8)
    return a


@pytest.fixture()
def test_image():
    return os.environ.get("EDCL_TEST_IMAGE")
