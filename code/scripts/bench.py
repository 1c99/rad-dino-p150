#!/usr/bin/env python3
"""Stage breakdown of warm `RadDino` calls: pre (decode + resize + normalise), device (encoder), post (probe +
to_dict), e2e; p50 / p99 over --iters calls after --warmup calls.

    python code/scripts/bench.py --host-only                      # host stages only, no device, no weights
    python code/scripts/bench.py --backend tt --profile fast      # needs ttnn and a device
    python code/scripts/bench.py --backend cpu_fp32               # the fp32 CPU reference
    python code/scripts/bench.py --backend tt --speed-table       # the card's three rows, one run (fast dispatch)

--speed-table writes packaging/evidence/p150/speed_table.json (code/tt_rad_dino/speed.py has the schema): (a) device
trace replay (TracedEncoder, CQ 0, execute_trace + synchronize_device), (b) the Python model() call, (c) served POST
/predict on --port (a uvicorn child, warmed, then --iters requests); batch 1, warm, p50 / p90 / N. The traced
output is compared bitwise with the model() call's tokens. --compare-gpu adds the upstream model on CUDA when
torch sees one (`skipped` otherwise; a CPU is never timed in its place).

On the ttsim simulator (TT_METAL_SIMULATOR set) it prints `simulator: timings are not hardware latency` and labels
every row `sim`. Writes --out (JSON) when given.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

SAMPLE = Path(__file__).resolve().parents[1] / "tt_rad_dino" / "samples" / "cxr_normal.jpeg"


def stats(ms: list[float]) -> dict:
    a = np.array(ms)
    return {"n": len(a), "p50_ms": round(float(np.percentile(a, 50)), 3), "p99_ms": round(float(np.percentile(a, 99)), 3),
            "mean_ms": round(float(a.mean()), 3)}


def host_only(iters: int, warmup: int, raw: bytes) -> dict:
    from tt_rad_dino.api import Probe, RadDinoOutput
    from tt_rad_dino.host.preprocess import load_image, preprocess

    probe, rows = Probe.load(), {"pre": [], "post": []}
    cls, patch = np.random.default_rng(0).standard_normal((2, 768)).astype(np.float32)[0], None
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        preprocess(load_image(raw))
        t1 = time.perf_counter()
        out = RadDinoOutput(cls=cls, patch=patch, probe=probe(cls), image={}, backend="host", profile="-")
        out.to_dict()
        t2 = time.perf_counter()
        if i >= warmup:
            rows["pre"].append((t1 - t0) * 1e3)
            rows["post"].append((t2 - t1) * 1e3)
    return {k: stats(v) for k, v in rows.items()}


def full(backend: str, profile: str | None, iters: int, warmup: int, raw: bytes) -> dict:
    from tt_rad_dino import RadDino

    rows = {"pre": [], "device": [], "post": [], "e2e": []}
    with RadDino.from_pretrained(backend=backend, profile=profile, warmup=False) as m:
        for i in range(warmup + iters):
            t0 = time.perf_counter()
            out = m(raw)
            out.to_dict()
            e2e = (time.perf_counter() - t0) * 1e3
            if i >= warmup:
                t = out.timing_ms
                rows["pre"].append(t["preprocess"])
                rows["device"].append(t["model_call"])
                rows["post"].append(e2e - t["preprocess"] - t["model_call"])
                rows["e2e"].append(e2e)
        info = m.info
    return {"stages": {k: stats(v) for k, v in rows.items()}, "info": info}


def speed_table(a, raw: bytes, sim: bool) -> dict:
    import torch

    import ttnn
    from tt_rad_dino import RadDino, speed
    from tt_rad_dino.host.preprocess import preprocess
    from tt_rad_dino.server.client import build_request
    from tt_rad_dino.tt.device import TRACE_REGION_ENV
    from tt_rad_dino.tt.trace import DEFAULT_TRACE_REGION_SIZE, TracedEncoder

    os.environ.setdefault(TRACE_REGION_ENV, str(DEFAULT_TRACE_REGION_SIZE))
    rows, trace = {}, {}
    # The served row runs first: on a p150 this process keeps the device until it exits, even after close_device,
    # so a uvicorn child started later waits on the device forever.
    if not a.skip_served:
        log = a.out.with_name(a.out.stem + ".server.log").open("w") if a.out else None
        env = {"RAD_DINO_BACKEND": "tt", "RAD_DINO_PROFILE": a.profile}
        try:
            with speed.served(a.port, env, wait_s=a.server_wait, log=log) as base:
                ms = speed.served_ms(base, build_request(str(a.image)), a.iters, a.warmup)
                rows["served_predict"] = speed.row("served_predict", ms, warmup=a.warmup, simulator=sim, port=a.port)
        except Exception as e:  # noqa: BLE001
            rows["served_predict"] = speed.failed("served_predict", e, port=a.port)
    with RadDino.from_pretrained(backend="tt", profile=a.profile, warmup=True) as m:
        rows["model_call"] = speed.row("model_call", speed.time_ms(lambda: m(raw), a.iters, a.warmup),
                                       warmup=a.warmup, simulator=sim)
        ref = m(raw, return_patch_tokens=True)
        info = m.info
        model = m._encode.model
        enc = TracedEncoder(model)
        try:
            cols = model.trace_input(torch.from_numpy(preprocess(raw))[None].float())
            enc.capture(cols)
            tok = enc.run_cols(cols)[0].numpy()
            trace = {"captured": True, "cls_equal": bool((tok[0] == ref.cls).all()),
                     "patch_equal": bool((tok[1:] == ref.patch).all())}
            ms = speed.trace_replay_ms(ttnn, model.device, enc.trace_id, a.iters, a.warmup)
            rows["device_trace"] = speed.row("device_trace", ms, warmup=a.warmup, simulator=sim)
        except Exception as e:  # noqa: BLE001 -- a refused trace is a row, the other rows still run
            rows["device_trace"] = speed.failed("device_trace", e)
            trace = {"captured": False, "error": f"{type(e).__name__}: {e}"}
        finally:
            enc.close()
    gpu = None
    if a.compare_gpu:
        gpu = speed.compare_gpu(torch.from_numpy(preprocess(raw))[None].float(), a.iters, a.warmup)
    cfg = {"profile": info["profile"], "patch_embed": getattr(model, "patch_embed", "host"), "image": a.image.name,
           "device": info["device"], "weights": info["weights"],
           "trace_region_size": int(os.environ[TRACE_REGION_ENV]),
           "fast_dispatch": not os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"), "simulator": sim}
    return {**speed.table(rows, cfg, gpu), "trace": trace}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="tt", choices=("tt", "cpu_fp32"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--host-only", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--image", type=Path, default=SAMPLE)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--speed-table", action="store_true", help="the card's three rows (see above); needs --backend tt")
    ap.add_argument("--port", type=int, default=20101, help="--speed-table: private port of the served row")
    ap.add_argument("--server-wait", type=float, default=3600.0)
    ap.add_argument("--skip-served", action="store_true")
    ap.add_argument("--compare-gpu", action="store_true", help="--speed-table: upstream model on CUDA, if present")
    a = ap.parse_args()
    sim = bool(os.environ.get("TT_METAL_SIMULATOR")) and not a.host_only and a.backend == "tt"
    if sim:
        print("simulator: timings are not hardware latency")
    raw = a.image.read_bytes()
    if a.speed_table:
        if a.backend != "tt" or a.host_only:
            ap.error("--speed-table needs --backend tt")
        res = speed_table(a, raw, sim)
        for r in res["rows"]:
            nums = f"p50 {r['p50_ms']:10.3f} ms  p90 {r['p90_ms']:10.3f} ms  n={r['n']}" if "n" in r else r["error"] or ""
            print(f"{r['key']:15s} {r['status']:9s} {nums}")
        print("trace", json.dumps(res["trace"]), "gpu", json.dumps(res["gpu"]))
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(res, indent=1) + "\n")
        return
    res = {"stages": host_only(a.iters, a.warmup, raw)} if a.host_only else full(a.backend, a.profile, a.iters, a.warmup, raw)
    res.update({"mode": "host-only" if a.host_only else a.backend, "label": "sim" if sim else "measured",
                "iters": a.iters, "warmup": a.warmup, "image": a.image.name,
                "host": f"{platform.system()} {platform.machine()}", "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    for k, s in res["stages"].items():
        print(f"{k:7s} p50 {s['p50_ms']:10.3f} ms  p99 {s['p99_ms']:10.3f} ms  n={s['n']}" + ("  (sim)" if sim else ""))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
