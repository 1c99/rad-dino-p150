"""DIAGNOSTIC on the p150a, not a gate and not a score. Run under flock -n ~/.p150.lock.

One port tree (an arena candidate or the base) through the production path, `RadDino.__call__` with the shipped
probe, both profiles, on the 89 diagnosis images of diagset.py. Stores the final CLS, the logit and the final patch
1 - mean cos against the fp32 golden tokens of cpu_diag.py.
usage: python arm_check.py <port_tree> <gold.npy> <out.npz>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

TREE = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(TREE / "code"), str(TREE / "code" / "scripts"), str(Path(__file__).resolve().parent)]
import kermany  # noqa: E402
import tt_rad_dino  # noqa: E402
from diagset import diagnosis_set, load_bytes  # noqa: E402
from tt_rad_dino import RadDino  # noqa: E402

assert Path(tt_rad_dino.__file__).resolve().is_relative_to(TREE), tt_rad_dino.__file__


def cos(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def main():
    gold = np.load(sys.argv[2], mmap_mode="r")
    out = Path(sys.argv[3])
    items = diagnosis_set(TREE, kermany)
    data = [load_bytes(TREE, kermany, it) for it in items]
    res = {}
    for prof in ("fast", "accurate"):
        t0 = time.time()
        cls, logit, patch = [], [], []
        with RadDino.from_pretrained(backend="tt", profile=prof, warmup=False) as m:
            for j, b in enumerate(data):
                o = m(b, return_patch_tokens=True)
                cls.append(np.asarray(o.cls, dtype=np.float32))
                logit.append(o.probe["logit"])
                patch.append(float(1 - cos(np.asarray(o.patch), gold[j, 1:]).mean()))
        res[f"cls_{prof}"], res[f"logit_{prof}"], res[f"patch_{prof}"] = np.stack(cls), np.array(logit), np.array(patch)
        c = 1 - cos(res[f"cls_{prof}"], gold[:, 0])
        print(f"{TREE.name} {prof}: {len(cls)} images {time.time() - t0:.0f}s | CLS 1-cos mean {c.mean():.3e} max {c.max():.3e}"
              f" | patch mean {np.mean(patch):.3e}", flush=True)
    np.savez_compressed(out, **res, items=np.array(json.dumps(items)))
    print("wrote", out)


if __name__ == "__main__":
    main()
