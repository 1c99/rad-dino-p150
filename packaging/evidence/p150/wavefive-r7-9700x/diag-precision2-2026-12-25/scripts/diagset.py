"""The diagnosis image set of arena2 (2026-12-25), fixed by rule; every image here is excluded from any later fresh sample.

DEV16 (Kermany validation), PREREG16 (docs/PREREG_PRECISION_2026-12-25.md, scored once on 2026-12-24), RECORD9 (the
v2 record of 2026-12-15: the shipped sample image + the e2e gate and heldout subsets) and GATEHALF48: the 24
lowest-sha256 images per label of the `gate` half of eval/splits.json (the half that may choose precision), skipping
the 4 e2e gate images. No image of the `heldout` half is added."""
import json
from pathlib import Path


def diagnosis_set(root: Path, kermany) -> list[dict]:
    root = Path(root)
    sub = json.loads((root / "code/tt_rad_dino/tests/e2e_subsets.json").read_text())["splits"]
    pre = json.loads((root / "eval/v2/fresh-2026-12-25/sample.json").read_text())["images"]
    splits = json.loads((root / "eval/splits.json").read_text())["splits"]
    out = [{"set": "RECORD9", "split": "sample", "filename": "cxr_normal.jpeg", "label": 0}]
    lab = lambda x: x if isinstance(x, int) else {"NORMAL": 0, "PNEUMONIA": 1}[x]  # noqa: E731
    out += [{"set": "RECORD9", "split": "test", "filename": r["filename"], "label": lab(r["label"])} for k in ("gate", "heldout") for r in sub[k]]
    out += [{"set": "DEV16", "split": "validation", "filename": r.filename, "label": r.label}
            for r in sorted(kermany.load_split("validation"), key=lambda r: r.sha256)]
    out += [{"set": "PREREG16", "split": "test", "filename": im["filename"], "label": im["label"]} for im in pre]
    used = {r["filename"] for r in sub["gate"]}
    for lab in (0, 1):
        pool = sorted((r for r in splits["gate"] if r["label"] == lab and r["filename"] not in used), key=lambda r: r["sha256"])
        out += [{"set": "GATEHALF48", "split": "test", "filename": r["filename"], "label": lab} for r in pool[:24]]
    names = [o["filename"] for o in out]
    assert len(names) == len(set(names)), "duplicate image in the diagnosis set"
    held = {r["filename"] for r in splits["heldout"]}
    assert not any(o["set"] == "GATEHALF48" and o["filename"] in held for o in out)
    return out


def load_bytes(root: Path, kermany, item: dict) -> bytes:
    if item["split"] == "sample":
        return (Path(root) / "code/tt_rad_dino/samples" / item["filename"]).read_bytes()
    rec = kermany.by_filename(item["split"])[item["filename"]]
    assert rec.label == item["label"], item
    return rec.data
