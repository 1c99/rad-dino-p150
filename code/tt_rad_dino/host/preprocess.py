"""Host pre-processing, numerically identical to upstream `BitImageProcessor(use_fast=False)` for microsoft/rad-dino.

Upstream recipe (preprocessor_config.json at the pinned revision): convert to RGB, resize the shortest edge to 518
with PIL bicubic, center-crop 518x518, scale by 1/255, normalize with mean 0.5307 / std 0.2583 per channel.
`tests/test_preprocess.py` checks this against the upstream processor.

`load_image` is the input contract of the API and the server: JPEG or PNG, 8-bit, at most MAX_PIXELS decoded pixels,
an aspect ratio of at most MAX_ASPECT, fully decoded. The resize to a 518 px short side makes host memory grow with
the aspect ratio (518 * 518 * aspect pixels), so a 1 x 4000 strip would need gigabytes. 16-bit and float images
are refused rather than rescaled: upstream `.convert("RGB")` clips them to white, and only the caller knows the
window (DICOM VOI LUT) that maps them to the 8-bit range RAD-DINO was trained on. Pillow decodes a 16-bit colour
PNG (RGB, RGBA, gray + alpha) straight to 8-bit RGB(A) by dropping the low byte, so its mode looks 8-bit; the
PNG's own row format (the decoder's raw mode, read before decoding) is checked as well. A PNG passed as a PIL image
that is already decoded no longer has that row format, so it is refused unless `load_image` itself decoded it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

SIZE = 518
MEAN = np.float32(0.5307)
STD = np.float32(0.2583)
MAX_PIXELS = 50_000_000
MAX_ASPECT = 4.0
FORMATS = ("JPEG", "PNG")
CHECKED = "_tt_rad_dino_checked"  # an attribute on the image object: file metadata (im.info) cannot set it


class InputError(ValueError):
    """An image the package refuses. `status` is the HTTP code the server answers with."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def check_image(im: Image.Image) -> None:
    w, h = im.size
    if w * h > MAX_PIXELS:
        raise InputError(f"image: {w} x {h} = {w * h} pixels, limit {MAX_PIXELS}", 413)
    if min(w, h) < 1 or max(w, h) / min(w, h) > MAX_ASPECT:
        raise InputError(f"image: {w} x {h}, aspect ratio limit {MAX_ASPECT:g}")
    if im.mode in ("I", "F") or im.mode.startswith("I;"):
        raise InputError(f"image: mode {im.mode} is not 8-bit; window it to 8-bit (0-255) first")
    if im.format == "PNG" and any(";16" in str(t[3]) for t in im.tile):
        raise InputError(f"image: 16-bit {im.mode} PNG is not 8-bit; window it to 8-bit (0-255) first")
    if im.format == "PNG" and not im.tile and im.mode in ("RGB", "RGBA", "LA") and not getattr(im, CHECKED, False):
        raise InputError(f"image: decoded {im.mode} PNG, so a 16-bit source cannot be ruled out; "
                         "pass the file path or bytes, or an image from Image.open() before .load()")


def load_image(source: str | Path | bytes | Image.Image) -> Image.Image:
    """A fully decoded image that passes `check_image`; raises InputError otherwise."""
    if isinstance(source, Image.Image):
        if source.format not in (None, *FORMATS, "MPO"):  # MPO: a multi-picture JPEG, opened via the JPEG plugin
            raise InputError(f"image: {source.format} image, expected a JPEG or PNG file or an in-memory image")
        check_image(source)
        return _decode(source)
    import io

    try:
        im = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source, formats=FORMATS)
    except Image.DecompressionBombError as e:
        raise InputError(f"image: too many pixels ({e})", 413) from None
    except (Image.UnidentifiedImageError, OSError, SyntaxError) as e:
        raise InputError(f"image: not a readable JPEG or PNG file ({e})") from None
    check_image(im)
    return _decode(im)


def _decode(im: Image.Image) -> Image.Image:
    try:
        im.load()
    except (OSError, SyntaxError, ValueError) as e:
        raise InputError(f"image: decoding failed, file truncated or corrupt ({e})") from None
    setattr(im, CHECKED, True)
    return im


def resize_shape(width: int, height: int, shortest_edge: int = SIZE) -> tuple[int, int]:
    """(new_width, new_height) with the shortest edge at `shortest_edge`, matching transformers' int() truncation."""
    short, long = (width, height) if width <= height else (height, width)
    new_long = int(shortest_edge * long / short)
    return (shortest_edge, new_long) if width <= height else (new_long, shortest_edge)


def preprocess(image: str | Path | bytes | Image.Image) -> np.ndarray:
    """One image to a float32 (3, 518, 518) CHW array."""
    rgb = load_image(image).convert("RGB")
    resized = np.asarray(rgb.resize(resize_shape(*rgb.size), resample=Image.Resampling.BICUBIC))
    h, w = resized.shape[:2]
    top, left = (h - SIZE) // 2, (w - SIZE) // 2
    crop = resized[top : top + SIZE, left : left + SIZE]
    scaled = crop.astype(np.float32) * np.float32(1 / 255)
    return ((scaled - MEAN) / STD).transpose(2, 0, 1).copy()


def batch(images: list) -> torch.Tensor:
    return torch.from_numpy(np.stack([preprocess(im) for im in images]))
