"""cpu_fp32 `RadDino.from_pretrained` on the shipped samples: matches the stored reference, and `/predict` returns
exactly `model(...).to_dict()` plus the server's decode time."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tt_rad_dino import RadDino

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture(scope="module")
def model():
    with RadDino.from_pretrained(backend="cpu_fp32", warmup=False) as m:
        yield m


@pytest.mark.parametrize("name", ["cxr_normal", "cxr_pneumonia"])
def test_matches_reference(model, name):
    ref = json.loads((SAMPLES / f"{name}.reference.json").read_text())
    out = model(SAMPLES / f"{name}.jpeg", return_patch_tokens=True)
    np.testing.assert_allclose(out.cls, ref["cls"]["values"], atol=1e-4, rtol=0)
    assert abs(out.probe["p_pneumonia"] - ref["probe"]["p_pneumonia"]) < 1e-5
    assert abs(float(np.linalg.norm(out.patch, axis=1).mean()) - ref["patch_tokens"]["mean_norm"]) < 1e-3
    assert out.backend == "cpu_fp32" and out.timing_ms["total"] > 0


def test_inputs_agree(model):
    path = SAMPLES / "cxr_normal.jpeg"
    from PIL import Image

    a = model(path).cls
    b = model(path.read_bytes()).cls
    c = model(np.asarray(Image.open(path))).cls
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)


def test_predict_equals_api():
    import tt_rad_dino.server.app as appmod

    model = RadDino.from_pretrained(backend="cpu_fp32", warmup=False)
    raw = (SAMPLES / "cxr_pneumonia.jpeg").read_bytes()
    direct = model(raw, return_patch_tokens=True).to_dict()
    app = appmod.create_app()
    app.state.rad_dino.model_factory = lambda: model
    with TestClient(app) as c:
        served = c.post("/predict", json={"image": base64.b64encode(raw).decode(), "return_patch_tokens": True}).json()
    for d in (served, direct):
        d.pop("timing_ms")
    assert served == direct


def test_closed_model_refuses():
    m = RadDino.from_pretrained(backend="cpu_fp32", warmup=False)
    m.close()
    with pytest.raises(RuntimeError, match="closed"):
        m(SAMPLES / "cxr_normal.jpeg")


def test_bad_arguments():
    with pytest.raises(ValueError, match="backend"):
        RadDino.from_pretrained(backend="cuda")
    with pytest.raises(ValueError, match="profile"):
        RadDino.from_pretrained(backend="cpu_fp32", profile="turbo")


def test_env_defaults(monkeypatch):
    monkeypatch.setenv("RAD_DINO_BACKEND", "cpu_fp32")
    monkeypatch.setenv("RAD_DINO_PROFILE", "accurate")
    with RadDino.from_pretrained(warmup=False) as m:
        assert (m.backend, m.profile) == ("cpu_fp32", "accurate")
        assert m.info["weights"]["revision"] == RadDino.DEFAULT_REVISION


@pytest.mark.parametrize("sim_env, expected", [("/opt/ttsim/libttsim.so", True), (None, False)])
def test_tt_device_reports_simulator(monkeypatch, tmp_path, sim_env, expected):
    import sys
    import types

    class FakeEncoder:
        def __init__(self, profile, device_id, path):
            self.device = types.SimpleNamespace(compute_with_storage_grid_size=lambda: types.SimpleNamespace(x=12, y=10))
            self.dispatch = "eth"

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "tt_rad_dino.tt.encoder", types.SimpleNamespace(TtEncoder=FakeEncoder))
    if sim_env is None:
        monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    else:
        monkeypatch.setenv("TT_METAL_SIMULATOR", sim_env)
    (tmp_path / "model.safetensors").write_bytes(b"")
    with RadDino.from_pretrained(backend="tt", weights_dir=tmp_path, warmup=False) as m:
        assert m.info["device"]["type"] == "p150"
        assert m.info["device"]["simulator"] is expected


@pytest.mark.parametrize("failing_step", ["grid", "device_info", "init", "warmup"])
def test_failed_from_pretrained_closes_the_device(monkeypatch, tmp_path, failing_step):
    import sys
    import types

    closed = []

    class FakeEncoder:
        def __init__(self, profile, device_id, path):
            def grid():
                if failing_step == "grid":
                    raise RuntimeError("grid query failed")
                return types.SimpleNamespace(x=12, y=10)

            self.device = types.SimpleNamespace(compute_with_storage_grid_size=grid)
            if failing_step != "device_info":
                self.dispatch = "eth"

        def __call__(self, pixels):
            raise RuntimeError("warm-up failed")

        def close(self):
            closed.append(True)

    monkeypatch.setitem(sys.modules, "tt_rad_dino.tt.encoder", types.SimpleNamespace(TtEncoder=FakeEncoder))
    if failing_step == "init":
        def init_fails(self, *a, **k):
            raise RuntimeError("init failed")

        monkeypatch.setattr(RadDino, "__init__", init_fails)
    (tmp_path / "model.safetensors").write_bytes(b"")
    with pytest.raises((RuntimeError, AttributeError), match="failed|dispatch"):
        RadDino.from_pretrained(backend="tt", weights_dir=tmp_path, warmup=True)
    assert closed == [True], "the device opened by from_pretrained must be closed exactly once"


@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_info_precision_names_every_weight_dtype(profile):
    from tt_rad_dino.api import profile_row
    from tt_rad_dino.tt.profiles import PROFILES

    row, p = profile_row(profile), PROFILES[profile]
    assert row["patch_embed_weights"] == p.embed_weight_dtype == "bfloat16"
    assert row["matmul_weights"] == p.weight_dtype
    assert row["matmul_weight_overrides"] == dict(p.weight_dtype_overrides)
