"""Images whose bytes appear in more than one eval split, and the fp32 AUROC of each split with them dropped.

    .venv/bin/python code/scripts/split_dupes.py   -> eval/split_dupes.json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import eval as ev

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    splits = ev.load_splits()["splits"]
    probe = json.loads((ROOT / "eval" / "probe_fp32.json").read_text())
    where = defaultdict(list)
    for name, entries in splits.items():
        for e in entries:
            where[e["sha256"]].append((name, e["filename"]))
    dupes = {sha: locs for sha, locs in where.items() if len({n for n, _ in locs}) > 1}
    out = {"cross_split_duplicates": [{"sha256": s, "where": l} for s, l in dupes.items()], "auroc_fp32": {}}
    for name in ("gate", "heldout"):
        recs = ev.records(splits[name])
        cls = np.load(ev.CACHE / "cpu_fp32" / f"{name}_{ev.split_key(recs)}_cls.npy")
        y = np.array([e["label"] for e in splits[name]])
        s = ev.probe_logits(probe, cls)
        keep = np.array([e["sha256"] not in dupes for e in splits[name]])
        out["auroc_fp32"][name] = {"all": float(roc_auc_score(y, s)), "n_all": int(len(y)),
                                   "deduped": float(roc_auc_score(y[keep], s[keep])), "n_deduped": int(keep.sum())}
    (ROOT / "eval" / "split_dupes.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
