"""Per-op profile of one RAD-DINO forward.

  --mode sim  (works now, on ttsim): captures the op graph of one forward with ttnn.graph in NO_DISPATCH mode and
              writes op counts per op type. No kernel runs, so there are no times. Output eval/profile_ops_sim.json.
  --mode hw   (for a real p150; untested here because the sim build has the profiler disabled):
                  python -m tracy -r -p code/scripts/profile_ops.py --mode hw --profile fast --iters 3
              runs warm forwards, then sums "DEVICE KERNEL DURATION [ns]" per "OP CODE" from the newest
              generated/profiler/reports/*/ops_perf_results_*.csv. Output eval/profile_ops_hw_<profile>.json.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def device_graph(model, pixels):
    """The forward without host readbacks, so it can run under NO_DISPATCH capture."""
    import ttnn

    x = model.embed(pixels)
    for i in range(len(model.blocks)):
        y = model.block(i, x)
        ttnn.deallocate(x)
        x = y
    return model.final_norm(x)


def sim_counts(model, pixels) -> dict:
    import ttnn

    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    try:
        device_graph(model, pixels)
    finally:
        graph = ttnn.graph.end_graph_capture()
    top = ttnn.graph.extract_levelized_graph(graph, 1)
    names = [n["name"] for n in top if n.get("name", "").startswith(("ttnn.", "ttnn::"))]
    return {"top_level_ops": len(names), "by_op": dict(collections.Counter(names).most_common())}


def hw_times(csv_dir: Path) -> dict:
    files = sorted(csv_dir.glob("*/ops_perf_results_*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"no ops_perf_results csv under {csv_dir}; run under python -m tracy -r -p")
    by_op: dict[str, list[float]] = collections.defaultdict(list)
    with files[-1].open() as f:
        for row in csv.DictReader(f):
            ns = row.get("DEVICE KERNEL DURATION [ns]")
            if ns:
                by_op[row["OP CODE"]].append(float(ns))
    return {"csv": str(files[-1]), "by_op_us": {k: {"count": len(v), "sum_us": sum(v) / 1e3} for k, v in
                                                 sorted(by_op.items(), key=lambda kv: -sum(kv[1]))},
            "total_us": sum(sum(v) for v in by_op.values()) / 1e3}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("sim", "hw"), default="sim")
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    from tt_rad_dino.reference.rad_dino import load_reference
    from tt_rad_dino.tt.device import open_p150, weights_path
    from tt_rad_dino.tt.model import TtRadDino
    from tt_rad_dino.tt.profiles import PROFILES

    pixels = torch.randn(1, 3, 518, 518, generator=torch.Generator().manual_seed(0))
    with open_p150() as device:
        model = TtRadDino(device, load_reference(path=weights_path()), PROFILES[args.profile])
        if args.mode == "sim":
            out = {"profile": args.profile, "mode": "sim (op counts only, no timing)", **sim_counts(model, pixels)}
            path = ROOT / "eval" / "profile_ops_sim.json"
        else:
            import ttnn

            for _ in range(args.iters):
                ttnn.deallocate(device_graph(model, pixels))
                ttnn.synchronize_device(device)
                ttnn.ReadDeviceProfiler(device)
            out = {"profile": args.profile, "mode": "hw", "iters": args.iters,
                   **hw_times(ROOT / "generated" / "profiler" / "reports")}
            path = ROOT / "eval" / f"profile_ops_hw_{args.profile}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
