"""Speed-table harness on the host: statistics, trace replay timing, traced encoder, served row, card rows, GPU hook.

Fakes stand in for ttnn, the server process and CUDA; no device, no weights.
"""

from __future__ import annotations

import itertools
import time
import types

import pytest
import torch

from tt_rad_dino import speed
from tt_rad_dino.tt.trace import TracedEncoder


class Clock:
    """perf_counter stand-in: each read advances by the next step (seconds)."""

    def __init__(self, steps):
        self.t, self.steps = 0.0, itertools.cycle(steps)

    def __call__(self):
        self.t += next(self.steps)
        return self.t


# ---- statistics ---------------------------------------------------------------------------------------------------

def test_summarize_reports_n_p50_p90_min_max():
    s = speed.summarize([float(v) for v in range(1, 11)])
    assert s == {"n": 10, "p50_ms": 5.5, "p90_ms": 9.1, "min_ms": 1.0, "max_ms": 10.0, "mean_ms": 5.5}


def test_summarize_refuses_no_samples():
    with pytest.raises(ValueError):
        speed.summarize([])


def test_time_ms_drops_warmup_calls_and_keeps_n():
    calls = []
    ms = speed.time_ms(lambda: calls.append(1), n=3, warmup=2, clock=Clock([0.010, 0.002]))
    assert len(calls) == 5 and ms == pytest.approx([2.0, 2.0, 2.0])


# ---- fake ttnn with a behavioural trace -----------------------------------------------------------------------------

class FakeTensor:
    def __init__(self, value: torch.Tensor, on_device: bool):
        self.value, self.on_device, self.alive = value.clone(), on_device, True


class FakeTtnn:
    """Ops run eagerly; between begin/end_trace_capture they are recorded instead, and execute_trace replays them."""

    bfloat16, TILE_LAYOUT = "bf16", "tile"

    def __init__(self):
        self.log, self.traces, self.recording, self.next_id = [], {}, None, 7

    def _op(self, fn, *inputs):
        out = FakeTensor(torch.zeros(1), True)

        def run():
            out.value = fn(*[t.value for t in inputs])

        if self.recording is not None:
            self.traces[self.recording].append(run)
        else:
            run()
        return out

    def mul(self, t, k):
        return self._op(lambda v: v * k, t)

    def add(self, a, b):
        return self._op(lambda x, y: x + y, a, b)

    def from_torch(self, t, dtype=None, layout=None, device=None):
        self.log.append(("from_torch", device is not None))
        return FakeTensor(t, device is not None)

    def to_torch(self, t):
        assert self.recording is None, "read back inside a capture"
        return t.value.clone()

    def copy_host_to_device_tensor(self, host, dev, cq_id=0):
        assert not host.on_device and dev.on_device and dev.alive
        self.log.append(("h2d", cq_id))
        dev.value = host.value.clone()

    def deallocate(self, t):
        t.alive = False

    def begin_trace_capture(self, device, cq_id=0):
        self.log.append(("begin", cq_id))
        tid, self.next_id = self.next_id, self.next_id + 1
        self.traces[tid], self.recording = [], tid
        return tid

    def end_trace_capture(self, device, tid, cq_id=0):
        self.log.append(("end", cq_id))
        self.recording = None

    def execute_trace(self, device, tid, cq_id=0, blocking=True):
        self.log.append(("execute", cq_id, blocking))
        for run in self.traces[tid]:
            run()

    def synchronize_device(self, device):
        self.log.append(("sync",))

    def release_trace(self, device, tid):
        self.log.append(("release", tid))
        del self.traces[tid]


class FakeModel:
    """encode_cols: out = 2 * cols + 1, through fake ttnn ops, so the trace has to carry the input to the output."""

    def __init__(self, tt):
        self.tt, self.device, self.calls = tt, object(), 0

    def encode_cols(self, cols, blocks=None):
        self.calls += 1
        return self.tt.add(self.tt.mul(cols, 2.0), self.one)


def traced(blocks=None):
    tt = FakeTtnn()
    m = FakeModel(tt)
    m.one = FakeTensor(torch.ones(1), True)
    return tt, m, TracedEncoder(m, blocks=blocks, ttnn_mod=tt)


def test_traced_encoder_replay_follows_each_new_input():
    tt, m, enc = traced()
    a, b = torch.arange(12.0).reshape(1, 3, 4), torch.full((1, 3, 4), -3.0)
    enc.capture(a)
    assert torch.equal(enc.run_cols(a), 2 * a + 1)
    assert torch.equal(enc.run_cols(b), 2 * b + 1)
    assert m.calls == 1, "the graph is built once, at capture; replays do not re-run Python"


def test_traced_encoder_uses_one_command_queue_and_a_persistent_input():
    tt, m, enc = traced()
    x = torch.ones(1, 4)
    enc.capture(x)
    enc.run_cols(x)
    assert {e[1] for e in tt.log if e[0] in ("begin", "end", "execute", "h2d")} == {0}
    assert [e for e in tt.log if e[0] == "from_torch"].count(("from_torch", True)) == 1, "one device input buffer"
    assert enc.input.alive and enc.output.alive


def test_traced_encoder_capture_twice_is_refused_and_close_releases():
    tt, m, enc = traced()
    enc.capture(torch.ones(1, 4))
    with pytest.raises(RuntimeError):
        enc.capture(torch.ones(1, 4))
    tid = enc.trace_id
    enc.close()
    assert ("release", tid) in tt.log and tid not in tt.traces
    enc.close()  # idempotent
    with pytest.raises(RuntimeError):
        enc.run_cols(torch.ones(1, 4))


def test_traced_encoder_releases_a_capture_whose_graph_raised():
    tt, m, enc = traced()

    def boom(cols, blocks=None):
        raise RuntimeError("graph failed")

    m.encode_cols = boom
    with pytest.raises(RuntimeError, match="graph failed"):
        enc.capture(torch.ones(1, 4))
    assert tt.recording is None, "end_trace_capture ran"
    enc.close()
    assert not tt.traces


def test_traced_encoder_passes_block_count_to_the_graph():
    seen = []
    tt, m, enc = traced(blocks=2)
    m.encode_cols = lambda cols, blocks=None: (seen.append(blocks), tt.mul(cols, 1.0))[1]
    enc.capture(torch.ones(1, 4))
    assert seen == [2]


def test_trace_replay_ms_times_execute_plus_synchronize_only():
    tt = FakeTtnn()
    tid = tt.begin_trace_capture(None)
    tt.end_trace_capture(None, tid)
    tt.log.clear()
    ms = speed.trace_replay_ms(tt, None, tid, n=4, warmup=1, clock=Clock([0.001, 0.0005]))
    assert len(ms) == 4 and ms == pytest.approx([0.5] * 4)
    assert tt.log == [("execute", 0, False), ("sync",)] * 5


# ---- rows, table, card rows -----------------------------------------------------------------------------------------

def test_row_status_follows_the_simulator_flag():
    assert speed.row("model_call", [1.0, 2.0], warmup=1, simulator=True)["status"] == "sim"
    assert speed.row("model_call", [1.0, 2.0], warmup=1, simulator=False)["status"] == "measured"


def test_row_refuses_an_unknown_key():
    with pytest.raises(KeyError):
        speed.row("gpu_fastest", [1.0], warmup=0, simulator=False)


def test_table_has_the_three_rows_in_card_order_batch_1_one_cq():
    t = speed.table({"model_call": speed.row("model_call", [3.0], warmup=1, simulator=False)},
                    config={"profile": "fast"})
    assert [r["key"] for r in t["rows"]] == ["device_trace", "model_call", "served_predict"]
    assert t["config"]["batch"] == 1 and t["config"]["warm"] is True and t["config"]["num_command_queues"] == 1
    assert [r["status"] for r in t["rows"]] == ["not_run", "measured", "not_run"]


def test_failed_row_keeps_the_exact_error():
    r = speed.failed("device_trace", RuntimeError("TT_THROW: Not supported for slow dispatch"))
    assert r["status"] == "failed" and r["error"] == "RuntimeError: TT_THROW: Not supported for slow dispatch"


def test_render_shows_measured_numbers_with_p50_p90_and_n():
    t = speed.table({"device_trace": speed.row("device_trace", [10.0, 20.0, 30.0], warmup=2, simulator=False)},
                    config={})
    line = speed.render(t)[2]
    assert "Device trace replay" in line and "**20.0 ms p50**" in line and "28.0 ms p90" in line and "N=3" in line


def test_render_never_prints_a_sim_time_as_a_speed():
    t = speed.table({"model_call": speed.row("model_call", [1303535.9], warmup=1, simulator=True)}, config={})
    text = "\n".join(speed.render(t))
    assert "1303535" not in text and "1,303,535" not in text
    assert text.count(speed.NOT_YET_RUN) == 3


def test_render_of_no_table_is_three_not_yet_run_rows():
    rows = speed.render(None)
    assert rows[:2] == ["| Metric | Performance |", "|---|---:|"] and len(rows) == 5
    assert all(speed.NOT_YET_RUN in r for r in rows[2:])


def test_render_failed_row_says_failed_not_a_number():
    t = speed.table({"device_trace": speed.failed("device_trace", RuntimeError("boom"))}, config={})
    assert "failed on p150" in speed.render(t)[2]


# ---- served POST /predict -------------------------------------------------------------------------------------------

class FakeProc:
    def __init__(self, cmd, env=None, **kw):
        self.cmd, self.env, self.terminated, self.returncode = cmd, env, False, None
        FakeProc.last = self

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def kill(self):
        self.terminated = True


def test_served_starts_uvicorn_on_the_private_port_and_always_stops_it():
    with pytest.raises(RuntimeError, match="not ready"):
        with speed.served(port=20101, env={}, popen=FakeProc, ready=lambda base, wait: {"status": "error", "error": "x"}):
            pass
    assert FakeProc.last.terminated
    with speed.served(port=20101, env={"RAD_DINO_PROFILE": "fast"}, popen=FakeProc,
                      ready=lambda base, wait: {"status": "ok"}) as base:
        assert base == "http://127.0.0.1:20101"
        cmd = FakeProc.last.cmd
        assert cmd[cmd.index("--port") + 1] == "20101" and "tt_rad_dino.server.app:app" in cmd
        assert FakeProc.last.env["RAD_DINO_PROFILE"] == "fast" and FakeProc.last.env["RAD_DINO_WARMUP"] == "1"
    assert FakeProc.last.terminated


def test_served_fails_fast_when_the_server_exits(monkeypatch):
    class DeadProc(FakeProc):
        def __init__(self, cmd, env=None, **kw):
            super().__init__(cmd, env=env, **kw)
            self.returncode = 1

    calls = []
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="exited with 1"):
        with speed.served(port=20101, env={}, wait_s=3600, popen=DeadProc,
                          ready=lambda base, wait: calls.append(wait) or {"status": "unreachable"}):
            pass
    assert len(calls) == 1 and calls[0] <= speed.READY_POLL_S and time.monotonic() - t0 < 5


def test_served_refuses_the_shared_port():
    with pytest.raises(ValueError):
        with speed.served(port=20000, env={}, popen=FakeProc, ready=lambda b, w: {"status": "ok"}):
            pass


def test_served_ms_posts_warmup_plus_n_and_fails_on_a_non_200():
    sent = []

    def post(base, path, body, timeout=0):
        sent.append((base, path))
        return 200, {"cls": [0.0]}

    ms = speed.served_ms("http://h:1", {"image": "x"}, n=3, warmup=2, post=post, clock=Clock([0.004, 0.006]))
    assert sent == [("http://h:1", "/predict")] * 5 and ms == pytest.approx([6.0] * 3)
    with pytest.raises(RuntimeError, match="503"):
        speed.served_ms("http://h:1", {}, n=1, warmup=0, post=lambda *a, **k: (503, {"detail": "busy"}))


# ---- GPU comparison hook --------------------------------------------------------------------------------------------

def fake_torch(cuda: bool):
    synced = []
    cuda_ns = types.SimpleNamespace(is_available=lambda: cuda, synchronize=lambda: synced.append(1),
                                    get_device_name=lambda i=0: "Fake RTX")
    return types.SimpleNamespace(cuda=cuda_ns, synced=synced, inference_mode=torch.inference_mode,
                                 autocast=lambda *a, **k: torch.autocast("cpu", enabled=False),
                                 float32=torch.float32, bfloat16=torch.bfloat16)


def test_compare_gpu_without_cuda_is_skipped_not_a_cpu_row():
    r = speed.compare_gpu(torch.zeros(1, 3, 4, 4), n=2, warmup=1, torch_mod=fake_torch(False),
                          load_model=lambda: pytest.fail("must not load a model without CUDA"))
    assert r["status"] == "skipped" and "CUDA" in r["reason"] and "rows" not in r


def test_compare_gpu_with_cuda_times_the_upstream_model_with_synchronize():
    ft = fake_torch(True)
    calls = []

    class Upstream:
        def to(self, *a, **k):
            return self

        def eval(self):
            return self

        def __call__(self, pixel_values):
            calls.append(tuple(pixel_values.shape))
            return None

    pixels = types.SimpleNamespace(shape=(1, 3, 518, 518), to=lambda *a, **k: pixels)
    r = speed.compare_gpu(pixels, n=3, warmup=1, torch_mod=ft, load_model=Upstream, clock=Clock([0.001, 0.002]))
    assert r["status"] == "measured" and r["device"] == "Fake RTX" and r["model"] == "microsoft/rad-dino (transformers)"
    assert [x["precision"] for x in r["rows"]] == ["fp32", "bf16 autocast"]
    assert all(x["n"] == 3 for x in r["rows"]) and len(calls) == 8 and len(ft.synced) >= 8


# ---- device open: the trace bank ------------------------------------------------------------------------------------

def test_device_open_kwargs_reserve_a_trace_region_only_when_asked(monkeypatch):
    from tt_rad_dino.tt.device import TRACE_REGION_ENV, device_open_kwargs

    monkeypatch.delenv(TRACE_REGION_ENV, raising=False)
    assert "trace_region_size" not in device_open_kwargs(0)
    assert device_open_kwargs(2, 1 << 20) == {"device_id": 2, "l1_small_size": 32768, "trace_region_size": 1 << 20}
    monkeypatch.setenv(TRACE_REGION_ENV, "4096")
    assert device_open_kwargs(0)["trace_region_size"] == 4096
    monkeypatch.setenv(TRACE_REGION_ENV, "-1")
    with pytest.raises(ValueError):
        device_open_kwargs(0)


# ---- bench.py --speed-table orchestration ---------------------------------------------------------------------------

def load_bench():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[2] / "scripts" / "bench.py"
    spec = importlib.util.spec_from_file_location("bench_under_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_speed_table(monkeypatch, tmp_path, *, encode_ok=True, ref_patch=1.0):
    """bench.speed_table with fake ttnn, a fake RadDino whose tokens are 2 * cols + 1 summed, and a fake server."""
    import sys

    import numpy as np

    import tt_rad_dino

    tt, events = FakeTtnn(), []
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    fake_model_mod = types.ModuleType("tt_rad_dino.tt.model")
    fake_model_mod.im2col = lambda px: torch.zeros(1, 1370, 768)
    monkeypatch.setitem(sys.modules, "tt_rad_dino.tt.model", fake_model_mod)

    model = FakeModel(tt)
    model.one = FakeTensor(torch.ones(1), True)
    if not encode_ok:
        def boom(cols, blocks=None):
            raise RuntimeError("TT_THROW: Not supported for slow dispatch")
        model.encode_cols = boom

    class Out:
        cls, patch = np.ones(768, np.float32), np.full((1369, 768), ref_patch, np.float32)

    class FakeRadDino:
        info = {"profile": "fast", "device": {"type": "p150"}, "weights": {"repo": "r"}}
        _encode = types.SimpleNamespace(model=model)

        def __call__(self, raw, return_patch_tokens=False):
            events.append("model_call" if not return_patch_tokens else "reference")
            assert tt.recording is None and not tt.traces, "model() after the trace was captured"
            return Out()

        def __enter__(self):
            events.append("open")
            return self

        def __exit__(self, *e):
            events.append("close")

    monkeypatch.setattr(tt_rad_dino, "RadDino", types.SimpleNamespace(from_pretrained=lambda **k: FakeRadDino()))

    @__import__("contextlib").contextmanager
    def fake_served(port, env, wait_s=0, log=None):
        events.append(("serve", port, env["RAD_DINO_PROFILE"]))
        assert "open" not in events, "server started after this process opened the device (a p150 stays held until exit)"
        yield "http://127.0.0.1:%d" % port

    monkeypatch.setattr(speed, "served", fake_served)
    monkeypatch.setattr(speed, "served_ms", lambda base, body, n, warmup: [5.0] * n)
    monkeypatch.setattr(speed, "compare_gpu", lambda px, n, w: {"status": "skipped", "reason": "no CUDA device"})
    bench = load_bench()
    img = tmp_path / "x.jpeg"
    img.write_bytes(b"jpeg")
    import tt_rad_dino.host.preprocess as pp
    monkeypatch.setattr(pp, "preprocess", lambda raw: np.zeros((3, 518, 518), np.float32))
    a = types.SimpleNamespace(profile="fast", iters=3, warmup=1, image=img, out=None, skip_served=False, port=20101,
                              server_wait=1.0, compare_gpu=True)
    return bench.speed_table(a, b"jpeg", sim=False), events, tt


def test_bench_speed_table_runs_server_then_model_call_then_trace(monkeypatch, tmp_path):
    t, events, tt = run_speed_table(monkeypatch, tmp_path)
    assert events[:4] == [("serve", 20101, "fast"), "open", "model_call", "model_call"]
    assert events.count("model_call") == 4 and events.index("reference") < events.index("close")
    assert [r["status"] for r in t["rows"]] == ["measured"] * 3 and all(r["n"] == 3 for r in t["rows"])
    assert t["trace"] == {"captured": True, "cls_equal": True, "patch_equal": True}
    assert not tt.traces, "trace released"
    assert t["gpu"]["status"] == "skipped" and t["config"]["trace_region_size"] > 0


def test_bench_speed_table_reports_a_traced_patch_that_differs(monkeypatch, tmp_path):
    t, _, _ = run_speed_table(monkeypatch, tmp_path, ref_patch=1.0 + 2 ** -7)
    assert t["trace"]["cls_equal"] is True and t["trace"]["patch_equal"] is False


def test_bench_speed_table_keeps_a_refused_trace_as_a_failed_row(monkeypatch, tmp_path):
    t, events, tt = run_speed_table(monkeypatch, tmp_path, encode_ok=False)
    rows = {r["key"]: r for r in t["rows"]}
    assert rows["device_trace"]["status"] == "failed" and "slow dispatch" in rows["device_trace"]["error"]
    assert rows["model_call"]["status"] == rows["served_predict"]["status"] == "measured"
