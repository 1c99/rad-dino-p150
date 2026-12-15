"""Input guards of the API and the server (I2, I3, M12): decoded size, aspect ratio, bit depth, format, truncation.
Each rejected input must fail fast with InputError on the API, and with 4xx on the server before the device lock."""

from __future__ import annotations

import base64
import importlib
import io
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tt_rad_dino.host.preprocess import MAX_ASPECT, MAX_PIXELS, InputError, load_image

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "cxr_normal.jpeg"


def png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def encoded(im: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def truncated_jpeg() -> bytes:
    raw = SAMPLE.read_bytes()
    return raw[: len(raw) // 2]


def sixteen_bit_png() -> bytes:
    return png(Image.fromarray(np.linspace(0, 4095, 64 * 64).astype(np.uint16).reshape(64, 64)))


def raw_png(depth: int, color_type: int, channels: int, w: int = 64, h: int = 64, text: bytes = b"") -> bytes:
    """A PNG written by hand: Pillow cannot save 16-bit colour, but it decodes one as 8-bit RGB(A)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    row = b"\x00" + b"\x0f\xff" * (w * channels * depth // 16)
    ihdr = struct.pack(">IIBBBBB", w, h, depth, color_type, 0, 0, 0)
    extra = chunk(b"tEXt", text) if text else b""
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + extra + chunk(b"IDAT", zlib.compress(row * h))
            + chunk(b"IEND", b""))


CASES = {
    "thin_strip": (lambda: png(Image.new("L", (1, 4000))), 400, "aspect"),
    "over_pixel_cap": (lambda: png(Image.new("1", (8000, 8000))), 413, "pixels"),
    "decompression_bomb": (lambda: png(Image.new("1", (14000, 14000))), 413, "pixels"),
    "truncated_jpeg": (truncated_jpeg, 400, "truncated"),
    "sixteen_bit_png": (sixteen_bit_png, 400, "I;16"),
    "sixteen_bit_rgb_png": (lambda: raw_png(16, 2, 3), 400, "16-bit"),
    "sixteen_bit_rgba_png": (lambda: raw_png(16, 6, 4), 400, "16-bit"),
    "sixteen_bit_gray_alpha_png": (lambda: raw_png(16, 4, 2), 400, "16-bit"),
    "bmp": (lambda: encoded(Image.new("L", (64, 64)), "BMP"), 400, "JPEG or PNG"),
}


def test_limits_cover_real_chest_xrays():
    assert MAX_PIXELS >= 4300 * 4300, "a 43 cm detector at 100 um must pass"
    assert MAX_ASPECT >= 1.5


@pytest.mark.parametrize("name", sorted(CASES))
def test_api_rejects(name):
    make, status, words = CASES[name]
    with pytest.raises(InputError, match=words) as e:
        load_image(make())
    assert e.value.status == status


@pytest.mark.parametrize("array", [np.zeros((64, 64), np.uint16), np.zeros((64, 64), np.float32)],
                         ids=["uint16", "float32"])
def test_api_rejects_non_8bit_arrays(array):
    from tt_rad_dino.api import prepare

    with pytest.raises(InputError, match="8-bit"):
        prepare(array)


def test_api_accepts_the_samples_and_decodes_fully():
    im = load_image(SAMPLE.read_bytes())
    assert im.im is not None, "decoded pixels, not just the header"
    load_image(png(Image.new("RGB", (300, 600))))
    load_image(raw_png(8, 2, 3))


def opened(data: bytes, decode: bool) -> Image.Image:
    im = Image.open(io.BytesIO(data))
    if decode:
        im.load()
    return im


@pytest.mark.parametrize("decode", [False, True], ids=["lazy", "decoded"])
def test_api_rejects_a_16bit_colour_png_passed_as_a_pil_image(decode):
    """A decoded PngImageFile has an empty tile list, so its source bit depth is gone (R-M1 follow-up)."""
    with pytest.raises(InputError, match="16-bit"):
        load_image(opened(raw_png(16, 2, 3), decode))


def test_file_metadata_cannot_mark_a_decoded_16bit_png_as_checked():
    """P-RD-V1 / C-RD-C2(a): Pillow copies PNG tEXt chunks into im.info, so the marker must live elsewhere."""
    for key in (b"tt_rad_dino.checked", b"_tt_rad_dino_checked"):
        im = opened(raw_png(16, 2, 3, text=key + b"\x001"), decode=True)
        assert im.info, "Pillow exposed the tEXt chunk"
        with pytest.raises(InputError, match="16-bit"):
            load_image(im)


def test_api_rejects_a_pil_image_decoded_from_another_format():
    with pytest.raises(InputError, match="JPEG or PNG"):
        load_image(opened(encoded(Image.new("RGB", (64, 64)), "TIFF"), decode=True))


def test_api_accepts_pil_images_whose_bit_depth_is_known():
    load_image(opened(raw_png(8, 2, 3), decode=False))
    load_image(load_image(raw_png(8, 2, 3)))
    load_image(Image.new("RGB", (300, 600)))
    load_image(opened(SAMPLE.read_bytes(), decode=True))


class Recorder:
    backend, profile, weights, device_info = "stub", "fast", {}, {}
    info = {}

    def __init__(self):
        self.calls = []

    def __call__(self, image, **kw):
        self.calls.append(image)
        raise AssertionError("the model must not run for a rejected image")

    def close(self):
        pass


@pytest.mark.parametrize("name", sorted(CASES))
def test_server_rejects_before_the_model(name):
    import tt_rad_dino.server.app as appmod

    make, status, words = CASES[name]
    app = importlib.reload(appmod).create_app()
    rec = Recorder()
    app.state.rad_dino.model_factory = lambda: rec
    with TestClient(app) as c:
        r = c.post("/predict", json={"image": base64.b64encode(make()).decode()})
    assert r.status_code == status, r.text
    assert words in r.json()["detail"]
    assert rec.calls == []


def _mpo_bytes() -> bytes:
    """A two-frame MPO, the multi-picture JPEG many phones and cameras write; Pillow opens it as format MPO."""
    a = Image.fromarray((np.arange(64 * 64).reshape(64, 64) % 256).astype(np.uint8)).convert("RGB")
    buf = io.BytesIO()
    a.save(buf, format="MPO", save_all=True, append_images=[a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)])
    return buf.getvalue()


def test_mpo_jpeg_is_accepted_through_prepare():
    # Image.open(formats=("JPEG", "PNG")) returns an MPO image for these files; prepare() decodes once and
    # then preprocess() re-checks the decoded image, which must not refuse the MPO format it came from.
    from tt_rad_dino.api import prepare

    raw = _mpo_bytes()
    assert Image.open(io.BytesIO(raw)).format == "MPO"
    out = prepare(raw)
    assert (out.info["width"], out.info["height"]) == (64, 64)
    assert tuple(out.pixels.shape) == (1, 3, 518, 518)
