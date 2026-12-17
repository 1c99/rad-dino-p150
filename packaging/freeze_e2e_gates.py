"""Fill value_at_freeze / frozen_at of code/tt_rad_dino/tests/test_e2e_device.gates.json from committed ttsim runs.

    .venv/bin/python packaging/freeze_e2e_gates.py

Thresholds are never touched (they were committed before any run). Each value is the worse of the two profiles:
  sample.*   packaging/evidence/e2e.sample.<profile>.json   (test_e2e_device.py -k "test_sample and <profile>")
  gate.*     eval/results_tt_<profile>.json                (eval.py --backend tt --splits gate --limit 4)
  heldout.*  eval/results_tt_<profile>_heldout.json        (eval.py --backend tt --splits heldout --limit 4)
eval.py drives the same TtEncoder and host pre-processing as RadDino.from_pretrained. Refuses to freeze if a source
is missing or a value fails its threshold.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from tt_rad_dino._vendor.tt_med_common import gates  # noqa: E402
GATES = ROOT / "code/tt_rad_dino/tests/test_e2e_device.gates.json"
PROFILES = ("fast", "accurate")


def sources(profile: str) -> dict:
    def ev(rel, split):
        entry = json.loads((ROOT / rel).read_text())["splits"][split]
        if entry.get("cached"):
            sys.exit(f"{rel}: the {split} embeddings came from the eval cache; re-run eval.py without it to freeze")
        v = entry["vs_cpu_fp32"]
        return {"cls_cosine": v["cls_cosine"]["min"], "patch_cosine_mean": v["patch_cosine_per_image_mean"]["min"],
                "auroc_abs_delta": abs(v["auroc_delta"])}, rel

    sample_rel = f"packaging/evidence/e2e.sample.{profile}.json"
    return {"sample": (json.loads((ROOT / sample_rel).read_text())["metrics"], sample_rel),
            "gate": ev(f"eval/results_tt_{profile}.json", "gate"),
            "heldout": ev(f"eval/results_tt_{profile}_heldout.json", "heldout")}


def commit_of(rel: str) -> str:
    sha = subprocess.check_output(["git", "log", "-1", "--format=%H %cI", "--", rel], cwd=ROOT, text=True).strip()
    if not sha:
        sys.exit(f"{rel} is not committed")
    return sha


def main() -> None:
    g = json.loads(GATES.read_text())
    src = {p: sources(p) for p in PROFILES}
    bad = []
    for key, gate in g["gates"].items():
        split, metric = key.split(".", 1)
        vals = {p: src[p][split][0][metric] for p in PROFILES}
        worst = gates.worst(vals.values(), gate["direction"])
        files = [src[p][split][1] for p in PROFILES]
        commits = {p: commit_of(f).split() for p, f in zip(PROFILES, files)}
        gate.update({"value_at_freeze": worst, "frozen_at": max(when for _, when in commits.values()),
                     "by_profile": vals, "source": {p: f for p, f in zip(PROFILES, files)},
                     "source_commit": {p: sha for p, (sha, _) in commits.items()}})
        bad += [] if gates.passes(worst, gate["threshold"], gate["direction"]) else [f"{key}={worst} vs {gate['direction']} {gate['threshold']}"]
    if bad:
        sys.exit(f"not frozen, a value fails its threshold: {bad}")
    g["note"] = ("Frozen at the first green run; never loosen. Thresholds set before the first run. value_at_freeze is "
                 "the worse of the two profiles on ttsim (N: sample 1, gate 4, heldout 4). The gate.* and heldout.* "
                 "values come from code/scripts/eval.py --backend tt runs (their 'source' files), not from "
                 "test_e2e_device.py, whose gate and heldout cases have not been run; the sample.* values come from "
                 "its sample cases.")
    GATES.write_text(json.dumps(g, indent=1) + "\n")
    print(json.dumps({k: v["value_at_freeze"] for k, v in g["gates"].items()}, indent=1))


if __name__ == "__main__":
    main()
