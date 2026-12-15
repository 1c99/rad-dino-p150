"""Server under load (M10, M11): health stays responsive while /predict calls wait on the device, extra /predict
calls get 503 instead of queueing without bound, and an oversize body gets 413 before it is parsed."""

from __future__ import annotations

import base64
import functools
import importlib
import threading
from pathlib import Path

import anyio
import httpx
import numpy as np

from tt_rad_dino.api import RadDinoOutput

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "cxr_normal.jpeg"
BODY = {"image": base64.b64encode(SAMPLE.read_bytes()).decode()}


class Blocking:
    backend, profile, weights, device_info = "stub", "fast", {}, {}
    info = {"backend": "stub"}

    def __init__(self):
        self.release, self.entered = threading.Event(), threading.Semaphore(0)
        self.calls = 0

    def __call__(self, image, **kw):
        self.calls += 1
        self.entered.release()
        self.release.wait(10)
        return RadDinoOutput(cls=np.ones(768, np.float32), patch=None, probe=None, image={}, backend="stub",
                             profile="fast", timing_ms={"model_call": 1.0})

    def close(self):
        pass


def app_with(model, **module_overrides):
    import tt_rad_dino.server.app as appmod

    appmod = importlib.reload(appmod)
    for k, v in module_overrides.items():
        setattr(appmod, k, v)
    app = appmod.create_app()
    st = app.state.rad_dino
    st.model, st.status = model, "ok"
    return app


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=20)


def test_health_answers_while_predicts_hold_every_worker_thread():
    model = Blocking()
    app = app_with(model, MAX_PENDING=2)

    async def main():
        anyio.to_thread.current_default_thread_limiter().total_tokens = 2
        async with client(app) as c, anyio.create_task_group() as tg:
            for _ in range(2):
                tg.start_soon(functools.partial(c.post, "/predict", json=BODY))
            await anyio.to_thread.run_sync(model.entered.acquire, abandon_on_cancel=True, limiter=anyio.CapacityLimiter(1))
            with anyio.fail_after(3):
                assert (await c.get("/health")).json()["status"] == "ok"
                assert (await c.get("/info")).status_code == 200
            model.release.set()

    anyio.run(main)


def test_predicts_beyond_the_pending_limit_get_503():
    model = Blocking()
    app = app_with(model, MAX_PENDING=1)

    async def main():
        async with client(app) as c, anyio.create_task_group() as tg:
            tg.start_soon(functools.partial(c.post, "/predict", json=BODY))
            await anyio.to_thread.run_sync(model.entered.acquire, abandon_on_cancel=True, limiter=anyio.CapacityLimiter(1))
            with anyio.fail_after(3):
                r = await c.post("/predict", json=BODY)
            assert r.status_code == 503 and "busy" in r.json()["detail"]
            model.release.set()
        assert model.calls == 1

    anyio.run(main)


def test_oversize_body_is_413_before_parsing():
    model = Blocking()
    model.release.set()
    app = app_with(model, MAX_BODY_BYTES=1000)
    big = b'{"image": "' + b"A" * 5000 + b'"}'

    async def chunks():
        for i in range(0, len(big), 512):
            yield big[i : i + 512]

    async def main():
        async with client(app) as c:
            r = await c.post("/predict", content=big, headers={"content-type": "application/json"})
            assert r.status_code == 413, r.text
            r = await c.post("/predict", content=chunks(), headers={"content-type": "application/json"})
            assert r.status_code == 413, r.text
            assert (await c.post("/predict", json=BODY)).status_code == 413, "the sample is over the 1000-byte test cap"

    anyio.run(main)
    assert model.calls == 0
