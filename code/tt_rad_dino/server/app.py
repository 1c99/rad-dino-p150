"""ASGI app of rad-dino-p150, served by tt-model-manager as `kind: tt-dit-server`:

    python -m uvicorn --host 0.0.0.0 --port 20000 --lifespan on tt_rad_dino.server.app:app

Importing this module reads no environment, opens no device and downloads nothing. The lifespan builds the model
with `RadDino.from_pretrained()` (weights, then device, then warm-up), so uvicorn's `Application startup complete`
means ready. A startup failure raises and uvicorn exits non-zero; there is no fallback to another backend.
`POST /predict` decodes and pre-processes the image, then calls the Python API under one lock (batch 1, one chip)
and returns `RadDinoOutput.to_dict()`. At most MAX_PENDING /predict calls are admitted at once (the rest get 503),
so waiting calls cannot take every worker thread; the other routes are `async` and never need one. A body over
MAX_BODY_BYTES gets 413 before it is parsed, whether or not it declares a Content-Length.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import json
import math
import os
import re
import threading
import time
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from tt_rad_dino import PACKAGE_REPO, __version__

MODEL_NAME = "rad-dino-p150"
TASK = "chest X-ray image embedding (CLS + patch tokens) with a pneumonia linear probe"
SOURCE = {"repo": PACKAGE_REPO, "license": "Apache-2.0"}
MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_BODY_BYTES = (MAX_IMAGE_BYTES + 2) // 3 * 4 + 64 * 1024  # base64 of the largest image plus the JSON around it
MAX_PENDING = 4


def parse_mesh_shape(text: str) -> tuple[int, ...]:
    """'1x1', '(1, 1)' and '1,1' all mean (1, 1)."""
    nums = re.findall(r"\d+", text or "")
    if not nums:
        raise ValueError(f"bad mesh shape {text!r}")
    return tuple(int(n) for n in nums)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str
    return_patch_tokens: bool = False
    probe: bool = True


class BodyLimit:
    """ASGI middleware: 413 for a request body over MAX_BODY_BYTES, by Content-Length or by counting the stream."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = MAX_BODY_BYTES
        length = dict(scope["headers"]).get(b"content-length")
        if length is not None and int(length) > limit:
            return await self._reject(send, limit)
        seen = 0

        async def counted():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > limit:
                raise HTTPException(413, f"request body over {limit} bytes")
            return message

        await self.app(scope, counted, send)

    @staticmethod
    async def _reject(send, limit: int) -> None:
        body = json.dumps({"detail": f"request body over {limit} bytes"}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


def _default_factory():
    from tt_rad_dino.api import RadDino

    return RadDino.from_pretrained()


class State:
    def __init__(self) -> None:
        self.model: Any = None
        self.status = "starting"
        self.error: str | None = None
        self.lock = threading.Lock()
        self.pending = 0
        self.pending_lock = threading.Lock()
        self.model_factory: Callable[[], Any] = _default_factory
        self.mesh_shape: tuple[int, ...] = (1, 1)


def _decode_image(b64: str):
    """base64 -> a decoded, checked, pre-processed image (`api.prepare`), before the device lock is taken."""
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(400, f"image: not valid base64 ({e})") from None
    if not raw:
        raise HTTPException(400, "image: empty")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"image: {len(raw)} bytes, limit {MAX_IMAGE_BYTES}")
    from tt_rad_dino.api import InputError, prepare

    try:
        return prepare(raw)
    except InputError as e:
        raise HTTPException(e.status, str(e)) from None


def _check_finite(out) -> None:
    """500 for any non-finite output field (PACKAGING_SPEC section 6), whatever the model object checked itself."""
    import numpy as np

    if not np.isfinite(out.cls).all():
        raise HTTPException(500, "non-finite output: cls")
    if out.patch is not None and not np.isfinite(out.patch).all():
        raise HTTPException(500, "non-finite output: patch_tokens")
    if out.probe is not None and not all(math.isfinite(v) for v in out.probe.values()):
        raise HTTPException(500, "non-finite output: probe")


def create_app() -> FastAPI:
    state = State()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        state.mesh_shape = parse_mesh_shape(os.environ.get("TT_MESH_SHAPE", "1x1"))
        if state.mesh_shape != (1, 1):
            state.status, state.error = "error", f"TT_MESH_SHAPE {state.mesh_shape}: this package runs on one chip (1x1)"
            raise RuntimeError(state.error)
        try:
            state.model = state.model_factory()
        except BaseException as e:
            state.status, state.error = "error", f"{type(e).__name__}: {e}"
            raise
        state.status = "ok"
        try:
            yield
        finally:
            with state.lock:
                model, state.model = state.model, None
                state.status = "starting"
                if model is not None:
                    model.close()

    app = FastAPI(title=MODEL_NAME, version=__version__, lifespan=lifespan)
    app.add_middleware(BodyLimit)
    app.state.rad_dino = state

    async def health() -> dict:
        m = state.model
        return {"status": state.status, "model": MODEL_NAME, "backend": getattr(m, "backend", None),
                "profile": getattr(m, "profile", None), "device": getattr(m, "device_info", None), "error": state.error}

    @app.get("/")
    async def root() -> dict:
        return {"model": MODEL_NAME, "routes": ["GET /", "GET /health", "GET /v1/health", "GET /info",
                                                 "GET /v1/models", "POST /predict"]}

    app.get("/health")(health)
    app.get("/v1/health")(health)

    @app.get("/info")
    async def info() -> dict:
        m = state.model
        mi = m.info if m is not None else {}
        return {"model": MODEL_NAME, "version": __version__, "task": TASK, "status": state.status,
                "backend": mi.get("backend"), "profile": mi.get("profile"), "precision": mi.get("precision"),
                "hardware": "p150" if mi.get("backend") == "tt" else "cpu", "weights": mi.get("weights"), "device": mi.get("device"),
                "mesh_shape": "x".join(map(str, state.mesh_shape)),
                "input": "one image file (JPEG / PNG, base64): a frontal chest X-ray, resized and centre-cropped to 518 x 518",
                "output": "768-d CLS embedding; optional 37 x 37 x 768 patch tokens; pneumonia linear-probe probability",
                "boot_ms": mi.get("boot_ms"), "source": SOURCE, "error": state.error}

    @app.get("/v1/models")
    async def models() -> dict:
        repo = (state.model.weights or {}).get("repo") if state.model is not None else None
        return {"object": "list", "data": [{"id": repo or "microsoft/rad-dino", "object": "model", "owned_by": "1c99"}]}

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict:
        t_all = time.perf_counter()
        if state.model is None:
            raise HTTPException(503, f"model not ready (status {state.status})")
        with state.pending_lock:
            if state.pending >= MAX_PENDING:
                raise HTTPException(503, f"busy: {state.pending} requests in progress, limit {MAX_PENDING}; retry")
            state.pending += 1
        try:
            return _predict(req, t_all)
        finally:
            with state.pending_lock:
                state.pending -= 1

    def _predict(req: PredictRequest, t_all: float) -> dict:
        t0 = time.perf_counter()
        image = _decode_image(req.image)
        decode_ms = round((time.perf_counter() - t0) * 1000, 3)
        t0 = time.perf_counter()
        with state.lock:
            lock_wait_ms = round((time.perf_counter() - t0) * 1000, 3)
            if state.model is None:
                raise HTTPException(503, "model is shutting down")
            try:
                out = state.model(image, return_patch_tokens=req.return_patch_tokens, probe=req.probe)
            except HTTPException:
                raise
            except Exception as e:  # noqa: BLE001 -- the detail is the API's error report
                raise HTTPException(500, f"inference failed: {type(e).__name__}: {e}") from None
        _check_finite(out)
        body = out.to_dict()
        body["timing_ms"] = {"decode": decode_ms, "lock_wait": lock_wait_ms, **body["timing_ms"],
                             "total": round((time.perf_counter() - t_all) * 1000, 3)}
        return body

    return app


app = create_app()
