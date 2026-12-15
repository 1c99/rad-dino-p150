"""The card's speed table: three warm batch-1 rows, as in the sam3 p150 package, and the optional GPU comparison.

A table is `{"schema", "config", "rows": [row x 3], "gpu"}`; a row is `{key, what, status, warmup, n, p50_ms,
p90_ms, min_ms, max_ms, mean_ms, error}` with status `measured` (a p150), `sim` (ttsim: not a speed), `failed` or
`not_run`. `render` turns a table into the card's markdown rows; only `measured` rows show a time.
`code/scripts/bench.py --speed-table` fills the table; `packaging/speed_table.py` writes the rows into the card.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time

import numpy as np

SCHEMA = "rad-dino-p150/speed-table/1"
ROWS = {
    "device_trace": "Device trace replay: patch embed + 12 blocks + final LayerNorm, input on device "
                    "(`ttnn.execute_trace` + `synchronize_device`)",
    "model_call": "Python `model(jpeg_bytes)` call: decode + preprocess + upload + encoder + readback + probe",
    "served_predict": "Served `POST /predict`, HTTP client wall (base64 JPEG in JSON, CLS + probe out)",
}
NOT_YET_RUN = "runs on p150; not yet run"
PRIVATE_PORT = 20101
READY_POLL_S = 10.0  # served(): /health is polled in slices this long, so a server that died is seen within one
SHARED_PORT = 20000


def summarize(ms: list[float]) -> dict:
    if not ms:
        raise ValueError("no samples")
    a = np.asarray(ms, dtype=float)
    r = lambda v: round(float(v), 3)  # noqa: E731
    return {"n": len(a), "p50_ms": r(np.percentile(a, 50)), "p90_ms": r(np.percentile(a, 90)), "min_ms": r(a.min()),
            "max_ms": r(a.max()), "mean_ms": r(a.mean())}


def time_ms(fn, n: int, warmup: int, clock=time.perf_counter) -> list[float]:
    out = []
    for i in range(warmup + n):
        t0 = clock()
        fn()
        dt = (clock() - t0) * 1e3
        if i >= warmup:
            out.append(dt)
    return out


def trace_replay_ms(ttnn, device, trace_id, n: int, warmup: int, cq_id: int = 0, clock=time.perf_counter) -> list[float]:
    """Device-only time of one replay: non-blocking execute_trace, then wait for the device. No H2D, no readback."""
    def once():
        ttnn.execute_trace(device, trace_id, cq_id=cq_id, blocking=False)
        ttnn.synchronize_device(device)

    return time_ms(once, n, warmup, clock)


def row(key: str, ms: list[float], *, warmup: int, simulator: bool, **extra) -> dict:
    return {"key": key, "what": ROWS[key], "status": "sim" if simulator else "measured", "warmup": warmup,
            **summarize(ms), "error": None, **extra}


def failed(key: str, err: BaseException, **extra) -> dict:
    return {"key": key, "what": ROWS[key], "status": "failed", "error": f"{type(err).__name__}: {err}", **extra}


def not_run(key: str) -> dict:
    return {"key": key, "what": ROWS[key], "status": "not_run", "error": None}


def table(rows: dict, config: dict, gpu: dict | None = None) -> dict:
    unknown = set(rows) - set(ROWS)
    if unknown:
        raise KeyError(f"unknown rows {sorted(unknown)}")
    cfg = {"batch": 1, "warm": True, "num_command_queues": 1, **config}
    return {"schema": SCHEMA, "config": cfg, "rows": [rows.get(k) or not_run(k) for k in ROWS], "gpu": gpu}


def _cell(r: dict) -> str:
    if r["status"] == "measured":
        return f"**{r['p50_ms']:.1f} ms p50** · {r['p90_ms']:.1f} ms p90 · N={r['n']}"
    if r["status"] == "failed":
        return f"failed on p150 (`{r['error'][:120]}`)"
    return NOT_YET_RUN


def render(t: dict | None) -> list[str]:
    """Markdown rows for the card: header, separator, one row per key. None renders three not-yet-run rows."""
    rows = t["rows"] if t else [not_run(k) for k in ROWS]
    lines = ["| Metric | Performance |", "|---|---:|"]
    lines += [f"| {r['what']} | {_cell(r)} |" for r in rows]
    gpu = (t or {}).get("gpu") or {}
    for g in gpu.get("rows", []) if gpu.get("status") == "measured" else []:
        lines.append(f"| Same encoder on {gpu['device']} ({gpu['model']}, {g['precision']}, incl. H2D) | "
                     f"{g['p50_ms']:.1f} ms p50 · {g['p90_ms']:.1f} ms p90 · N={g['n']} |")
    return lines


@contextlib.contextmanager
def served(port: int, env: dict, wait_s: float = 3600.0, popen=subprocess.Popen, ready=None, log=None):
    """uvicorn serving tt_rad_dino.server.app on 127.0.0.1:port with RAD_DINO_WARMUP=1; yields the base URL and always
    stops the server."""
    if port == SHARED_PORT:
        raise ValueError(f"port {SHARED_PORT} is the shared serving port; use a private one such as {PRIVATE_PORT}")
    if ready is None:
        from tt_rad_dino.server.client import wait_ready as ready
    base = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "uvicorn", "--host", "127.0.0.1", "--port", str(port), "--lifespan", "on",
           "tt_rad_dino.server.app:app"]
    proc = popen(cmd, env={**os.environ, **env, "RAD_DINO_WARMUP": "1"}, stdout=log, stderr=subprocess.STDOUT if log else None)
    try:
        deadline = time.monotonic() + wait_s
        while True:
            health = ready(base, min(READY_POLL_S, max(0.0, deadline - time.monotonic())))
            if health.get("status") == "ok":
                break
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode} before it was ready: {health}")
            if health.get("status") == "error" or time.monotonic() >= deadline:
                raise RuntimeError(f"server not ready after {wait_s:.0f} s: {health}")
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def served_ms(base: str, body: dict, n: int, warmup: int, post=None, clock=time.perf_counter) -> list[float]:
    if post is None:
        from tt_rad_dino.server.client import call as post

    def once():
        code, resp = post(base, "/predict", body, timeout=600)
        if code != 200:
            raise RuntimeError(f"POST /predict returned {code}: {str(resp)[:200]}")

    return time_ms(once, n, warmup, clock)


def _load_upstream():
    from transformers import AutoModel

    return AutoModel.from_pretrained("microsoft/rad-dino")


def compare_gpu(pixels, n: int, warmup: int, torch_mod=None, load_model=None, clock=time.perf_counter) -> dict:
    """The upstream HF model on CUDA, fp32 and bf16 autocast, batch 1, host pixels in, H2D included. Without CUDA it
    records `skipped`; it never times a CPU in its place."""
    if torch_mod is None:
        import torch as torch_mod
    if not torch_mod.cuda.is_available():
        return {"status": "skipped", "reason": "no CUDA device (torch.cuda.is_available() is False)"}
    model = (load_model or _load_upstream)().to("cuda").eval()
    rows = []
    for precision, autocast in (("fp32", False), ("bf16 autocast", True)):
        def once():
            with torch_mod.inference_mode(), torch_mod.autocast("cuda", dtype=torch_mod.bfloat16, enabled=autocast):
                model(pixel_values=pixels.to("cuda", non_blocking=False))
            torch_mod.cuda.synchronize()

        rows.append({"precision": precision, **summarize(time_ms(once, n, warmup, clock))})
    return {"status": "measured", "device": torch_mod.cuda.get_device_name(0),
            "model": "microsoft/rad-dino (transformers)", "batch": 1, "warmup": warmup, "rows": rows}
