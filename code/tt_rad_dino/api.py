"""Python API: `RadDino.from_pretrained(...)` returns a context-managed encoder on the `tt` or `cpu_fp32` backend.

    from tt_rad_dino import RadDino

    with RadDino.from_pretrained(device_id=0) as m:
        out = m("chest_xray.jpeg")
    print(out.to_dict())

`POST /predict` of the server returns `out.to_dict()` plus its own decode time, so both surfaces agree.
`ttnn` is imported only when the `tt` backend opens.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from tt_rad_dino.host.preprocess import InputError, load_image, preprocess
from tt_rad_dino.reference.rad_dino import EMBED_DIM, GRID, WEIGHTS_FILENAME, WEIGHTS_REPO, WEIGHTS_REVISION, load_reference
from tt_rad_dino.tt.profiles import PROFILES, RESIDUAL

PACKAGE_DIR = Path(__file__).resolve().parent
PROBE_FILE = PACKAGE_DIR / "probe" / "pneumonia_probe.json"
SAMPLES_DIR = PACKAGE_DIR / "samples"
BACKENDS = ("tt", "cpu_fp32")


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 3)


@dataclass
class Probe:
    """The shipped logistic-regression pneumonia probe on the CLS embedding (probe/README.md)."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def load(cls, path: Path = PROBE_FILE) -> "Probe":
        p = json.loads(path.read_text())
        return cls(np.array(p["mean"]), np.array(p["scale"]), np.array(p["coef"]), float(p["intercept"]))

    def __call__(self, emb: np.ndarray) -> dict:
        logit = float(((emb.astype(np.float64) - self.mean) / self.scale) @ self.coef + self.intercept)
        return {"logit": logit, "p_pneumonia": 1.0 / (1.0 + math.exp(-logit))}


@dataclass
class RadDinoOutput:
    """One image's embedding. `to_dict()` is the JSON body of `POST /predict` (minus the server's decode time)."""

    cls: np.ndarray
    patch: np.ndarray | None
    probe: dict | None
    image: dict
    backend: str
    profile: str
    timing_ms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        out: dict[str, Any] = {
            "model": RadDino.MODEL_NAME,
            "backend": self.backend,
            "profile": self.profile,
            "image": self.image,
            "cls": [float(v) for v in self.cls],
            "cls_norm": float(np.linalg.norm(self.cls.astype(np.float64))),
        }
        if self.patch is not None:
            buf = io.BytesIO()
            np.save(buf, self.patch.astype(np.float32), allow_pickle=False)
            out["patch_tokens"] = {"shape": list(self.patch.shape), "grid": [GRID, GRID], "dtype": "float32",
                                   "format": "npy", "data": base64.b64encode(buf.getvalue()).decode()}
        if self.probe is not None:
            out["probe"] = self.probe
        out["timing_ms"] = dict(self.timing_ms)
        return out


Encoder = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class PreparedImage:
    """A decoded, checked and pre-processed image: everything host-side that runs before the encoder."""

    pixels: torch.Tensor  # (1, 3, 518, 518) float32
    info: dict
    preprocess_ms: float


def prepare(image: str | Path | bytes | Any) -> PreparedImage:
    """Decode, check (`host.preprocess.load_image`) and pre-process one image; raises InputError on a refused one."""
    t0 = time.perf_counter()
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            raise InputError(f"image: array dtype {image.dtype}, expected uint8 (8-bit; window it first)")
        from PIL import Image

        image = Image.fromarray(image)
    raw = bytes(image) if isinstance(image, (bytes, bytearray)) else None
    pil = load_image(raw if raw is not None else image)
    info = {"width": pil.width, "height": pil.height, "mode": pil.mode}
    if raw is not None:
        info["sha256"] = hashlib.sha256(raw).hexdigest()
    return PreparedImage(torch.from_numpy(preprocess(pil))[None], info, _ms(t0))


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return default if v in (None, "") else int(v)


class RadDino:
    """RAD-DINO (microsoft/rad-dino) image encoder: a chest X-ray in, a 768-d CLS embedding and 37x37 patch tokens out."""

    MODEL_NAME = "rad-dino-p150"
    ENV_PREFIX = "RAD_DINO"
    DEFAULT_REPO = WEIGHTS_REPO
    DEFAULT_REVISION = WEIGHTS_REVISION
    DEFAULT_PROFILE = "fast"
    WEIGHTS_FILES = (WEIGHTS_FILENAME,)

    def __init__(self, encode: Encoder, close: Callable[[], None], *, backend: str, profile: str, weights: dict,
                 device: dict, probe: Probe):
        self._encode, self._close = encode, close
        self.backend, self.profile, self.weights, self.device_info = backend, profile, weights, device
        self.probe = probe
        self.boot_ms: dict[str, float] = {}

    @classmethod
    def resolve_weights(cls, model_id: str | None = None, revision: str | None = None,
                        weights_dir: str | Path | None = None) -> tuple[Path, dict]:
        """The local model.safetensors: `weights_dir`, then RAD_DINO_WEIGHTS_DIR, then the HF snapshot at the pin."""
        local = weights_dir or os.environ.get(f"{cls.ENV_PREFIX}_WEIGHTS_DIR")
        repo = model_id or cls.DEFAULT_REPO
        rev = (revision or os.environ.get("TT_MODEL_WEIGHTS_REVISION") or os.environ.get("TT_WEIGHTS_REVISION")
               or cls.DEFAULT_REVISION)
        if local:
            path = Path(local).expanduser()
            path = path / WEIGHTS_FILENAME if path.is_dir() else path
            if not path.is_file():
                raise FileNotFoundError(f"{path} not found (weights_dir / {cls.ENV_PREFIX}_WEIGHTS_DIR)")
            return path, {"repo": repo, "revision": rev, "path": "local"}
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo, WEIGHTS_FILENAME, revision=rev)), {"repo": repo, "revision": rev}

    @classmethod
    def from_pretrained(cls, model_id: str | None = None, *, revision: str | None = None, profile: str | None = None,
                        backend: str | None = None, device_id: int | None = None,
                        weights_dir: str | Path | None = None, warmup: bool | None = None) -> "RadDino":
        backend = backend or os.environ.get(f"{cls.ENV_PREFIX}_BACKEND") or "tt"
        profile = profile or os.environ.get(f"{cls.ENV_PREFIX}_PROFILE") or cls.DEFAULT_PROFILE
        device_id = _env_int("TT_DEVICE_ID", 0) if device_id is None else device_id
        warmup = os.environ.get(f"{cls.ENV_PREFIX}_WARMUP", "1") != "0" if warmup is None else warmup
        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r}: expected one of {BACKENDS}")
        if profile not in PROFILES:
            raise ValueError(f"profile {profile!r}: expected one of {sorted(PROFILES)}")
        boot: dict[str, float] = {}
        t0 = time.perf_counter()
        path, weights = cls.resolve_weights(model_id, revision, weights_dir)
        probe = Probe.load()
        boot["weights"] = _ms(t0)
        t0 = time.perf_counter()
        if backend == "tt":
            from tt_rad_dino.tt.encoder import TtEncoder

            enc = TtEncoder(profile, device_id, path)
            encode, close = enc, enc.close
        else:
            ref = load_reference(torch.float32, path)

            @torch.inference_mode()
            def encode(pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                out = ref(pixels.float())
                return out.cls, out.patch

            close = lambda: None  # noqa: E731
        try:  # from here on the device is open: any failure must close it before re-raising
            if backend == "tt":
                grid = enc.device.compute_with_storage_grid_size()
                device = {"type": "p150", "device_id": device_id, "grid": f"{grid.x}x{grid.y}",
                          "dispatch": enc.dispatch, "simulator": bool(os.environ.get("TT_METAL_SIMULATOR"))}
            else:
                device = {"type": "cpu", "dtype": "float32"}
            boot["device"] = _ms(t0)
            model = cls(encode, close, backend=backend, profile=profile, weights=weights, device=device, probe=probe)
            if warmup:
                t0 = time.perf_counter()
                model(SAMPLES_DIR / "cxr_normal.jpeg")
                boot["warmup"] = _ms(t0)
        except BaseException:
            close()
            raise
        model.boot_ms = boot
        return model

    def __call__(self, image: str | Path | bytes | Any, *, return_patch_tokens: bool = False,
                 probe: bool = True) -> RadDinoOutput:
        """Encode one image (path, file bytes, PIL image, an HxW / HxWx3 uint8 array, or a `prepare()` result)."""
        if self._encode is None:
            raise RuntimeError("model is closed")
        t_all = time.perf_counter()
        prep = image if isinstance(image, PreparedImage) else prepare(image)
        timing = {"preprocess": prep.preprocess_ms}
        t0 = time.perf_counter()
        cls_t, patch_t = self._encode(prep.pixels)
        timing["model_call"] = _ms(t0)
        cls = cls_t[0].float().numpy()
        patch = patch_t[0].float().numpy() if return_patch_tokens else None
        if cls.shape != (EMBED_DIM,):
            raise RuntimeError(f"encoder returned CLS of shape {cls.shape}")
        for name, arr in (("cls", cls), ("patch", patch)):
            if arr is not None and not np.isfinite(arr).all():
                raise RuntimeError(f"encoder returned a non-finite {name}: {int((~np.isfinite(arr)).sum())} values")
        t0 = time.perf_counter()
        p = self.probe(cls) if probe else None
        timing["probe"] = _ms(t0)
        timing["total"] = _ms(t_all)
        return RadDinoOutput(cls=cls, patch=patch, probe=p, image=prep.info, backend=self.backend, profile=self.profile,
                             timing_ms=timing)

    @property
    def info(self) -> dict:
        return {"model": self.MODEL_NAME, "backend": self.backend, "profile": self.profile,
                "precision": profile_row(self.profile) if self.backend == "tt" else CPU_FP32_PRECISION, "weights": self.weights, "device": self.device_info,
                "boot_ms": self.boot_ms}

    def close(self) -> None:
        close, self._close, self._encode = self._close, None, None
        if close is not None:
            close()

    def __enter__(self) -> "RadDino":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


CPU_FP32_PRECISION = {"name": "cpu_fp32", "weights": "float32", "activations": "float32"}


def profile_row(name: str) -> dict:
    p = PROFILES[name]
    kern = lambda k: None if k is None else {"fidelity": k.fidelity, "fp32_acc": k.fp32_acc}  # noqa: E731
    return {"name": p.name, "matmul_weights": p.weight_dtype, "matmul_weight_overrides": dict(p.weight_dtype_overrides),
            "patch_embed_weights": p.embed_weight_dtype, "other_weights": "bfloat16",
            "matmul": kern(p.matmul), "sdpa": kern(p.sdpa),
            "layernorm": kern(p.layernorm), "block_activations": "bfloat16", "residual": RESIDUAL,
            "final_norm": RESIDUAL}
