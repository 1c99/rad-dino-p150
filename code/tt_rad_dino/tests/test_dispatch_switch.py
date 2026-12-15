"""TT_DISPATCH_CORE_TYPE selects how the p150 is opened (N-I7), observed through the kwargs a fake ttnn receives."""

from __future__ import annotations

import importlib
import sys
import types
import warnings

import pytest

MARKER = "single_chip_arch_1cq_no_dispatch_s"


@pytest.fixture
def fake_ttnn(monkeypatch, tmp_path):
    opened = []
    dev = types.SimpleNamespace(compute_with_storage_grid_size=lambda: types.SimpleNamespace(x=12, y=10))
    ttnn = types.SimpleNamespace(
        open_device=lambda **kw: opened.append(kw) or dev, close_device=lambda d: None,
        DispatchCoreConfig=lambda t: ("DispatchCoreConfig", t),
        DispatchCoreType=types.SimpleNamespace(ETH="ETH", WORKER="WORKER"), __file__=str(tmp_path / "ttnn" / "x.py"))
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.delitem(sys.modules, "tt_rad_dino.tt.device", raising=False)
    for k in ("TT_DISPATCH_CORE_TYPE", "TT_METAL_SIMULATOR"):
        monkeypatch.delenv(k, raising=False)
    tree = tmp_path / "tt-metal"
    (tree / "tt_metal" / "impl" / "dispatch").mkdir(parents=True)
    (tree / "tt_metal" / "impl" / "dispatch" / "topology.cpp").write_text("// stock tree\n")
    monkeypatch.setenv("TT_METAL_HOME", str(tree))
    return types.SimpleNamespace(opened=opened, tree=tree)


def open_with(env: dict, monkeypatch):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    device = importlib.import_module("tt_rad_dino.tt.device")
    with device.open_p150(0) as _:
        pass


def dispatch_of(kwargs: dict) -> str:
    cfg = kwargs.get("dispatch_core_config")
    return "worker (stock)" if cfg is None else cfg[1]


@pytest.mark.parametrize("value, expected", [("eth", "ETH"), ("ETH", "ETH"), ("worker", "worker (stock)")])
def test_explicit_value_is_honoured(fake_ttnn, monkeypatch, value, expected):
    open_with({"TT_DISPATCH_CORE_TYPE": value}, monkeypatch)
    assert dispatch_of(fake_ttnn.opened[-1]) == expected


def test_simulator_defaults_to_eth(fake_ttnn, monkeypatch):
    open_with({"TT_METAL_SIMULATOR": "/opt/sim/libttsim.so"}, monkeypatch)
    assert dispatch_of(fake_ttnn.opened[-1]) == "ETH"


def test_hardware_default_is_worker_with_a_warning_without_the_eth_patch(fake_ttnn, monkeypatch):
    with pytest.warns(RuntimeWarning, match="ETH-dispatch patch"):
        open_with({}, monkeypatch)
    assert dispatch_of(fake_ttnn.opened[-1]) == "worker (stock)"


def test_hardware_default_is_eth_with_the_eth_patch(fake_ttnn, monkeypatch):
    (fake_ttnn.tree / "tt_metal" / "impl" / "dispatch" / "topology.cpp").write_text(f"// {MARKER}\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        open_with({}, monkeypatch)
    assert dispatch_of(fake_ttnn.opened[-1]) == "ETH"


def test_unknown_value_is_refused(fake_ttnn, monkeypatch):
    with pytest.raises(ValueError, match="TT_DISPATCH_CORE_TYPE"):
        open_with({"TT_DISPATCH_CORE_TYPE": "tensix"}, monkeypatch)
    assert fake_ttnn.opened == []


def test_device_info_reports_the_dispatch_used(fake_ttnn, monkeypatch, tmp_path):
    from tt_rad_dino.api import RadDino

    monkeypatch.setenv("TT_DISPATCH_CORE_TYPE", "worker")
    monkeypatch.delitem(sys.modules, "tt_rad_dino.tt.encoder", raising=False)
    encoder = importlib.import_module("tt_rad_dino.tt.encoder")
    monkeypatch.setattr(encoder, "TtRadDino", lambda device, ref, profile: object())
    monkeypatch.setattr(encoder, "load_reference", lambda path=None: None)
    (tmp_path / "model.safetensors").write_bytes(b"")
    with RadDino.from_pretrained(backend="tt", weights_dir=tmp_path, warmup=False) as m:
        assert m.info["device"]["dispatch"] == "worker"
        assert m.info["device"]["grid"] == "12x10"
