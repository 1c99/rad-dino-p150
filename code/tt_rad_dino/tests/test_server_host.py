"""The server app with a stub model through TestClient: routes, error codes, /v1/models. No device, no weights."""

from __future__ import annotations

import base64
import hashlib
import importlib
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tt_rad_dino.api import RadDinoOutput

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "cxr_normal.jpeg"


class Stub:
    backend, profile = "cpu_fp32", "fast"
    weights = {"repo": "microsoft/rad-dino", "revision": "110cbc18d5133582e320b43d53bf5c44e410c936"}
    device_info = {"type": "stub"}

    def __init__(self, cls_value: float = 0.5, fail: bool = False, patch_value: float = 0.0):
        self.cls_value, self.fail, self.closed, self.calls = cls_value, fail, False, []
        self.patch_value = patch_value

    @property
    def info(self):
        return {"backend": self.backend, "profile": self.profile, "precision": {"name": "stub"},
                "weights": self.weights, "device": self.device_info, "boot_ms": {}}

    def __call__(self, raw, *, return_patch_tokens=False, probe=True):
        self.calls.append((raw, return_patch_tokens, probe))
        if self.fail:
            raise RuntimeError("device fell over")
        patch = None
        if return_patch_tokens:
            patch = np.zeros((1369, 768), np.float32)
            patch[5, 3] = self.patch_value
        return RadDinoOutput(cls=np.full(768, self.cls_value, np.float32), patch=patch,
                             probe={"logit": 0.0, "p_pneumonia": 0.5} if probe else None, image={"width": 1},
                             backend=self.backend, profile=self.profile, timing_ms={"model_call": 1.0, "total": 1.0})

    def close(self):
        self.closed = True


def make_client(model, monkeypatch=None, mesh="1x1"):
    import tt_rad_dino.server.app as appmod

    app = importlib.reload(appmod).create_app()
    app.state.rad_dino.model_factory = lambda: model
    if monkeypatch:
        monkeypatch.setenv("TT_MESH_SHAPE", mesh)
    return app, TestClient(app)


def body(**kw):
    return {"image": base64.b64encode(SAMPLE.read_bytes()).decode(), **kw}


def test_routes_and_predict():
    stub = Stub()
    app, c = make_client(stub)
    with c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/v1/health").json()["backend"] == "cpu_fp32"
        assert "POST /predict" in c.get("/").json()["routes"]
        info = c.get("/info").json()
        for k in ("model", "task", "status", "backend", "profile", "precision", "hardware", "weights", "device",
                  "mesh_shape", "input", "output", "boot_ms", "source"):
            assert k in info, k
        assert info["source"]["repo"].endswith("/rad-dino-p150")
        assert c.get("/v1/models").json() == {"object": "list", "data": [
            {"id": "microsoft/rad-dino", "object": "model", "owned_by": "1c99"}]}
        r = c.post("/predict", json=body())
        assert r.status_code == 200
        out = r.json()
        assert len(out["cls"]) == 768 and out["probe"]["p_pneumonia"] == 0.5 and "patch_tokens" not in out
        assert {"decode", "model_call", "total"} <= set(out["timing_ms"])
        assert stub.calls[-1][0].info["sha256"] == hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
        r = c.post("/predict", json=body(return_patch_tokens=True, probe=False))
        out = r.json()
        assert out["patch_tokens"]["shape"] == [1369, 768] and "probe" not in out
        assert len(base64.b64decode(out["patch_tokens"]["data"])) == 1369 * 768 * 4 + 128
    assert stub.closed, "shutdown must close the model"


@pytest.mark.parametrize("payload,code", [
    ({"image": "not base64 !!"}, 400),
    ({"image": base64.b64encode(b"not an image").decode()}, 400),
    ({"image": ""}, 400),
    ({"image": "aGVsbG8=", "extra": 1}, 422),
    ({}, 422),
])
def test_bad_requests(payload, code):
    _, c = make_client(Stub())
    with c:
        assert c.post("/predict", json=payload).status_code == code


def test_inference_failure_is_500():
    _, c = make_client(Stub(fail=True))
    with c:
        r = c.post("/predict", json=body())
        assert r.status_code == 500 and "device fell over" in r.json()["detail"]


def test_non_finite_output_is_500():
    _, c = make_client(Stub(cls_value=math.nan))
    with c:
        r = c.post("/predict", json=body())
        assert r.status_code == 500 and "cls" in r.json()["detail"]


def test_non_finite_patch_tokens_are_500():
    _, c = make_client(Stub(patch_value=math.nan))
    with c:
        assert c.post("/predict", json=body()).status_code == 200, "patch tokens not asked for"
        r = c.post("/predict", json=body(return_patch_tokens=True))
        assert r.status_code == 500 and "patch" in r.json()["detail"]


def test_not_ready_is_503():
    app, c = make_client(Stub())
    r = c.post("/predict", json=body())  # no lifespan: the model was never built
    assert r.status_code == 503
    assert c.get("/health").json()["status"] == "starting"


def test_startup_failure_raises():
    def boom():
        raise RuntimeError("no device")

    app, c = make_client(None)
    app.state.rad_dino.model_factory = boom
    with pytest.raises(RuntimeError, match="no device"):
        with c:
            pass
    assert app.state.rad_dino.status == "error"


def test_mesh_other_than_1x1_refused(monkeypatch):
    _, c = make_client(Stub(), monkeypatch, mesh="1x2")
    with pytest.raises(RuntimeError, match="one chip"):
        with c:
            pass
