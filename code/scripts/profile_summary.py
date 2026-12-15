#!/usr/bin/env python3
"""Op tables from a device-profiler ops CSV (`ops_perf_results_*.csv`, written under `python -m tracy -r -p`) or from
the JSON that code/scripts/profile_ops.py writes (`--mode sim`: op counts, no times; `--mode hw`: per-op times).

    python code/scripts/profile_summary.py generated/profiler/reports/<run>/ops_perf_results_<run>.csv
    python code/scripts/profile_summary.py eval/profile_ops_sim.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path


def from_csv(path: Path) -> dict:
    by_op: dict[str, list[float]] = collections.defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            ns = row.get("DEVICE KERNEL DURATION [ns]")
            if ns:
                by_op[row["OP CODE"]].append(float(ns))
    return {op: {"count": len(v), "sum_us": sum(v) / 1e3} for op, v in by_op.items()}


def from_json(path: Path) -> tuple[dict, str]:
    d = json.loads(path.read_text())
    if "by_op_us" in d:
        return d["by_op_us"], d.get("mode", "hw")
    return {op: {"count": n, "sum_us": None} for op, n in d["by_op"].items()}, d.get("mode", "op counts")


def table(rows: dict) -> list[str]:
    timed = all(v["sum_us"] is not None for v in rows.values())
    total_n = sum(v["count"] for v in rows.values())
    total_us = sum(v["sum_us"] for v in rows.values()) if timed else None
    order = sorted(rows.items(), key=lambda kv: -(kv[1]["sum_us"] if timed else kv[1]["count"]))
    out = ["| op | count | share of ops |" + (" device us | share of time |" if timed else ""),
           "| --- | --- | --- |" + (" --- | --- |" if timed else "")]
    for op, v in order:
        line = f"| `{op}` | {v['count']} | {100 * v['count'] / total_n:.1f} % |"
        if timed:
            line += f" {v['sum_us']:.1f} | {100 * v['sum_us'] / total_us:.1f} % |"
        out.append(line)
    out.append(f"| total | {total_n} | 100 % |" + (f" {total_us:.1f} | 100 % |" if timed else ""))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", type=Path)
    a = ap.parse_args()
    rows, mode = (from_csv(a.input), "device profiler CSV") if a.input.suffix == ".csv" else from_json(a.input)
    print(f"# {a.input.name}: {mode}\n")
    print("\n".join(table(rows)))


if __name__ == "__main__":
    main()
