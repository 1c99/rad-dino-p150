#!/usr/bin/env python3
"""Smoke test of a running rad-dino-p150 server. Standard library only, Python 3.9+, no numpy.

    python3 code/tt_rad_dino/server/smoke_test.py --url http://127.0.0.1:20000 --wait 600 --expect-backend cpu_fp32
    # a served container package, one serve profile (what code/scripts/container_smoke.sh runs):
    python3 code/tt_rad_dino/server/smoke_test.py --url http://127.0.0.1:20000 --wait 1800 \
        --manifest <out>/rad-dino-p150/tt_kernel_manifest.json --profile fast --expect-backend tt --out smoke.json

Collects every failure and prints one line, `PASS ...` or `FAIL ...`; exit code 0 or 1. Checks:
  * `/health` reports ok within `--wait` seconds; `/info` and `/v1/models` answer;
  * `/info.backend == --expect-backend` and `/info.profile == --profile` (or the manifest's default profile);
  * `POST /predict` of the shipped sample returns 200 with the documented keys;
  * the output agrees with `<sample>.reference.json` within REFERENCE_GATES (the e2e `sample.*` gates); the
    `cpu_fp32` backend must also match the stored CLS within float tolerance;
  * a malformed request returns 400.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

MODEL = "rad-dino-p150"
HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / "samples" / "cxr_normal.jpeg"
# Same thresholds as tests/test_e2e_device.gates.json sample.cls_cosine / sample.p_pneumonia_abs_err.
REFERENCE_GATES = {"min_cls_cosine": 0.999, "max_p_pneumonia_abs_err": 0.05}
CPU_FP32_MAX_ABS = 1e-4
REQUIRED_KEYS = ("model", "backend", "profile", "image", "cls", "cls_norm", "probe", "timing_ms")
TIMING_KEYS = ("decode", "model_call", "total")


def cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def manifest_default_profile(path: Path) -> Optional[str]:
    text = path.read_text()
    if path.suffix == ".json":
        d = json.loads(text)
        return (d.get("container") or d).get("default_profile")  # tt-model nests it under "container"
    m = re.search(r"^default_profile:\s*['\"]?([\w-]+)", text, re.M)
    return m.group(1) if m else None


def compare(body: Dict[str, Any], ref: Dict[str, Any], backend: str) -> tuple:
    got, want = body["cls"], ref["cls"]["values"]
    metrics = {"cls_cosine": cosine(got, want), "cls_max_abs": max(abs(x - y) for x, y in zip(got, want)),
               "p_pneumonia_abs_err": abs(body["probe"]["p_pneumonia"] - ref["probe"]["p_pneumonia"])}
    fails = []
    if len(got) != len(want):
        fails.append(f"cls length {len(got)} != {len(want)}")
    # Pass tests: NaN fails them (a comparison with NaN is False).
    if not metrics["cls_cosine"] >= REFERENCE_GATES["min_cls_cosine"]:
        fails.append(f"cls_cosine {metrics['cls_cosine']:.6f} < {REFERENCE_GATES['min_cls_cosine']}")
    if not metrics["p_pneumonia_abs_err"] <= REFERENCE_GATES["max_p_pneumonia_abs_err"]:
        fails.append(f"p_pneumonia_abs_err {metrics['p_pneumonia_abs_err']:.5f} > {REFERENCE_GATES['max_p_pneumonia_abs_err']}")
    if backend == "cpu_fp32" and not metrics["cls_max_abs"] <= CPU_FP32_MAX_ABS:
        fails.append(f"cpu_fp32 cls_max_abs {metrics['cls_max_abs']:.3g} > {CPU_FP32_MAX_ABS}")
    return metrics, fails


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--reference", type=Path, help="default: <input stem>.reference.json next to the input")
    ap.add_argument("--expect-backend", default="tt", choices=("tt", "cpu_fp32"))
    ap.add_argument("--profile", help="serve profile under test (default: the manifest's default_profile)")
    ap.add_argument("--manifest", type=Path, help="tt_kernel_manifest.json or tt-model.yaml")
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to wait for /health == ok")
    ap.add_argument("--out", type=Path, help="write the result (summary, metrics, /info, /predict body) here")
    a = ap.parse_args(argv)
    base, fails = a.url.rstrip("/"), []

    health = client.wait_ready(base, a.wait)
    if health.get("status") != "ok":
        print(f"FAIL {MODEL}: /health status={health.get('status')!r} after {a.wait:.0f} s (error: {health.get('error')})")
        return 1
    code, info = client.call(base, "/info", timeout=30)
    if code != 200 or not isinstance(info, dict):
        print(f"FAIL {MODEL}: /info HTTP {code}")
        return 1
    code, models = client.call(base, "/v1/models", timeout=30)
    if code != 200 or not (isinstance(models, dict) and models.get("data")):
        fails.append(f"/v1/models HTTP {code}")
    profile = a.profile or (manifest_default_profile(a.manifest) if a.manifest else None)
    if info.get("backend") != a.expect_backend:
        fails.append(f"/info.backend {info.get('backend')!r} != {a.expect_backend!r}")
    if profile and info.get("profile") != profile:
        fails.append(f"/info.profile {info.get('profile')!r} != {profile!r}")

    t0 = time.perf_counter()
    code, body = client.call(base, "/predict", client.build_request(str(a.input)))
    rtt_ms = (time.perf_counter() - t0) * 1e3
    metrics: Dict[str, Any] = {}
    if code != 200 or not isinstance(body, dict):
        fails.append(f"/predict HTTP {code}: {str(body)[:300]}")
        body = body if isinstance(body, dict) else {}
    else:
        fails += [f"missing key {k!r}" for k in REQUIRED_KEYS if k not in body]
        fails += [f"missing timing_ms.{k}" for k in TIMING_KEYS if k not in body.get("timing_ms", {})]
        ref_path = a.reference or a.input.with_name(a.input.stem + ".reference.json")
        if not fails:
            metrics, more = compare(body, json.loads(ref_path.read_text()), a.expect_backend)
            fails += more
    bad_code, bad_body = client.call(base, "/predict", {"image": "not base64 !!"}, timeout=60)
    if bad_code != 400:
        fails.append(f"malformed request: HTTP {bad_code}, expected 400 ({str(bad_body)[:120]})")

    summary = (f"backend={info.get('backend')} profile={info.get('profile')} device={json.dumps(info.get('device'))} "
               f"sample={a.input.name} " + " ".join(f"{k}={v:.6g}" for k, v in metrics.items()))
    line = f"{'FAIL' if fails else 'PASS'} {MODEL}: {summary}" + (f" | {'; '.join(fails)}" if fails else "")
    if a.out:
        a.out.write_text(json.dumps({"result": line, "pass": not fails, "fails": fails, "metrics": metrics,
                                     "reference_gates": REFERENCE_GATES, "rtt_ms": round(rtt_ms, 1), "info": info,
                                     "predict": body}, indent=1) + "\n")
    print(line)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
