import numpy as np
import pytest
from PIL import Image

from tt_rad_dino.host.preprocess import SIZE, preprocess, resize_shape
from tt_rad_dino.reference.rad_dino import WEIGHTS_REPO, WEIGHTS_REVISION


@pytest.fixture(scope="module")
def upstream():
    transformers = pytest.importorskip("transformers")
    return transformers.AutoImageProcessor.from_pretrained(WEIGHTS_REPO, revision=WEIGHTS_REVISION, use_fast=False)


def _synthetic(size, mode):
    rng = np.random.default_rng(sum(size))
    channels = {"L": (), "RGB": (3,), "RGBA": (4,)}[mode]
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], *channels), dtype=np.uint8), mode)


def _upstream(processor, image):
    return processor(image, return_tensors="np")["pixel_values"][0]


@pytest.mark.parametrize(
    "size,mode",
    [((1857, 1317), "L"), ((968, 592), "L"), ((600, 900), "RGB"), ((518, 518), "L"), ((519, 2000), "RGBA"), ((700, 701), "RGB")],
)
def test_matches_upstream_processor_on_synthetic(upstream, size, mode):
    image = _synthetic(size, mode)
    ours = preprocess(image)
    assert ours.shape == (3, SIZE, SIZE) and ours.dtype == np.float32
    np.testing.assert_allclose(ours, _upstream(upstream, image), rtol=0, atol=1e-6)


def test_matches_upstream_processor_on_samples(upstream, sample_paths):
    for path in sample_paths:
        np.testing.assert_allclose(preprocess(path), _upstream(upstream, Image.open(path)), rtol=0, atol=1e-6)


def test_grayscale_replicates_to_three_identical_channels(sample_paths):
    x = preprocess(sample_paths[0])
    assert np.array_equal(x[0], x[1]) and np.array_equal(x[1], x[2])


@pytest.mark.parametrize("w,h,expected", [(1857, 1317, (730, 518)), (592, 968, (518, 847)), (518, 518, (518, 518))])
def test_resize_keeps_shortest_edge(w, h, expected):
    assert resize_shape(w, h) == expected


def test_constant_image_normalizes_to_known_value():
    x = preprocess(Image.new("L", (800, 600), 255))
    np.testing.assert_allclose(x, (1.0 - 0.5307) / 0.2583, atol=1e-6)
