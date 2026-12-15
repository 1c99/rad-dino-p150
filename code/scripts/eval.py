"""Two-tier RAD-DINO eval: embedding agreement vs the fp32 CPU reference, and a frozen-encoder linear probe.

Splits (eval/splits.json, built once and committed; every image is pinned by sha256):
  probe_train  300 NORMAL + 300 PNEUMONIA from the Kermany train split; fits the probe on cpu_fp32 CLS embeddings.
  gate         ~half of the Kermany test split, by patient; the only split used to choose device precision.
  heldout      the other half, by patient; reported, never used to choose precision.

The probe (eval/probe_fp32.json) is fit once on cpu_fp32 and reused unchanged for every backend, so a backend's
AUROC delta isolates the encoder. Backends come from tt_rad_dino.backends.BACKENDS; the TT path adds one entry.

    python code/scripts/eval.py --backend cpu_fp32                 # gate + heldout, fits the probe
    python code/scripts/eval.py --backend cpu_bf16 --splits gate   # needs the cpu_fp32 cache
    python code/scripts/eval.py --backend tt --profile fast --splits gate --limit 6   # simulator-sized subset

--limit N keeps N images (N/2 per class, lowest sha256 first) and scores them against the same rows of the full-split
cpu_fp32 cache, so a subset never needs its own reference run.
"""

from __future__ import annotations

import argparse
import os
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import kermany  # noqa: E402

import tt_rad_dino  # noqa: E402
from tt_rad_dino.backends import BACKENDS, make_encoder  # noqa: E402
from tt_rad_dino.host.preprocess import batch  # noqa: E402
from tt_rad_dino.reference.rad_dino import WEIGHTS_REPO, WEIGHTS_REVISION  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "eval"
SPLITS = EVAL / "splits.json"
PROBE = EVAL / "probe_fp32.json"
CACHE = Path(os.environ.get("RAD_DINO_DATA", Path.home() / ".cache" / "tt_rad_dino" / "data")) / "cache"
REFERENCE = "cpu_fp32"
PROBE_PER_CLASS = 300
BATCH = 8
SEED = 0
PKG = Path(tt_rad_dino.__file__).resolve().parent
# Every file whose change can change an embedding: the cache key hashes them.
ENCODER_CODE = (PKG / "backends.py", PKG / "host" / "preprocess.py", PKG / "reference" / "rad_dino.py",
                *sorted((PKG / "tt").glob("*.py")))


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def build_splits() -> dict:
    train = kermany.load_split("train")
    probe = []
    for label in (0, 1):
        pool = sorted((r for r in train if r.label == label), key=lambda r: _h(r.filename))
        probe += pool[:PROBE_PER_CLASS]
    test = kermany.load_split("test")
    gate = [r for r in test if int(_h(r.patient), 16) % 2 == 0]
    heldout = [r for r in test if int(_h(r.patient), 16) % 2 == 1]
    entry = lambda r: {"split": r.split, "filename": r.filename, "label": r.label, "sha256": r.sha256}  # noqa: E731
    return {
        "dataset": {"repo": kermany.DATASET_REPO, "revision": kermany.DATASET_REVISION, "license": "CC BY 4.0"},
        "rule": "gate chooses device precision; heldout is never used to choose it; probe_train fits the probe only",
        "assignment": "probe_train: first 300/class of Kermany train by sha256(filename); "
                      "gate/heldout: Kermany test by parity of sha256(patient id)",
        "splits": {"probe_train": [entry(r) for r in probe], "gate": [entry(r) for r in gate],
                   "heldout": [entry(r) for r in heldout]},
    }


def load_splits() -> dict:
    if not SPLITS.exists():
        SPLITS.write_text(json.dumps(build_splits(), indent=0) + "\n")
    return json.loads(SPLITS.read_text())


def records(entries: list[dict]) -> list[kermany.Record]:
    out = []
    for e in entries:
        rec = kermany.by_filename(e["split"])[e["filename"]]
        if rec.sha256 != e["sha256"] or rec.label != e["label"]:
            raise ValueError(f"{e['filename']}: image or label differs from eval/splits.json")
        out.append(rec)
    return out


def split_key(recs: list[kermany.Record]) -> str:
    return _h("\n".join(r.sha256 for r in recs))[:16]


def encoder_digest(tag: str) -> str:
    """Identity of the encoder behind a cache entry: backend tag (with the tt profile), weights pin, encoder code."""
    h = hashlib.sha256(f"{tag}\n{WEIGHTS_REPO}@{WEIGHTS_REVISION}\n".encode())
    for path in ENCODER_CODE:
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def cache_stem(tag: str, name: str, recs: list) -> str:
    return f"{name}_{split_key(recs)}_{encoder_digest(tag)}"


def subset(recs: list[kermany.Record], limit: int | None) -> list[int]:
    """Indices of a class-balanced subset: the limit/2 lowest-sha256 images of each label, in split order."""
    if not limit:
        return list(range(len(recs)))
    keep = set()
    for label in (0, 1):
        idx = sorted((i for i, r in enumerate(recs) if r.label == label), key=lambda i: recs[i].sha256)
        keep.update(idx[: (limit + 1 - label) // 2])
    return sorted(keep)


def reference(name: str, full: list[kermany.Record], idx: list[int]) -> tuple[np.ndarray, np.ndarray | None]:
    """cpu_fp32 CLS and patch tokens for rows `idx` of the full split (patch is None when it was not kept)."""
    stem = CACHE / REFERENCE / cache_stem(REFERENCE, name, full)
    cls_path = Path(f"{stem}_cls.npy")
    if not cls_path.exists():
        raise SystemExit(f"{cls_path} missing: run --backend {REFERENCE} with this code and weights first")
    cls = np.load(cls_path)[idx]
    patch_path = Path(f"{stem}_patch.npy")
    patch = None
    if patch_path.exists():
        patch = np.load(patch_path, mmap_mode="r")
        patch = patch if len(idx) == len(full) else patch[idx]
    return cls, patch


def encode_split(backend: str, encoder, name: str, recs: list[kermany.Record], keep_patch: bool,
                 ref_patch: np.ndarray | None = None) -> dict:
    """CLS embeddings for a split, cached per encoder (`encoder_digest`); patch tokens kept (fp32 memmap) only for
    the reference."""
    out_dir = CACHE / backend
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = cache_stem(backend, name, recs)
    cls_path, patch_path, metrics_path = (out_dir / f"{stem}_{k}.npy" for k in ("cls", "patch", "patchcos"))
    if cls_path.exists() and (not keep_patch or patch_path.exists()) and (ref_patch is None or metrics_path.exists()):
        return {"cls": np.load(cls_path), "patch_cos": np.load(metrics_path) if metrics_path.exists() else None,
                "seconds_per_image": None, "cached": True}
    patch_mm = np.lib.format.open_memmap(patch_path, "w+", np.float32, (len(recs), 1369, 768)) if keep_patch else None
    cls_all, patch_cos = np.zeros((len(recs), 768), np.float32), np.zeros((len(recs), 2), np.float64)
    t0 = time.perf_counter()
    for i in range(0, len(recs), BATCH):
        chunk = recs[i : i + BATCH]
        cls, patch = encoder(batch([r.data for r in chunk]))
        cls_all[i : i + len(chunk)] = cls.numpy()
        if patch_mm is not None:
            patch_mm[i : i + len(chunk)] = patch.numpy()
        if ref_patch is not None:
            cos = torch.nn.functional.cosine_similarity(patch.double(), torch.from_numpy(np.array(ref_patch[i : i + len(chunk)])).double(), dim=-1)
            patch_cos[i : i + len(chunk), 0], patch_cos[i : i + len(chunk), 1] = cos.mean(1).numpy(), cos.min(1).values.numpy()
        print(f"  {backend}/{name}: {i + len(chunk)}/{len(recs)}  {(time.perf_counter() - t0) / (i + len(chunk)):.2f} s/img", flush=True)
    np.save(cls_path, cls_all)
    if patch_mm is not None:
        patch_mm.flush()
    if ref_patch is not None:
        np.save(metrics_path, patch_cos)
    return {"cls": cls_all, "patch_cos": patch_cos if ref_patch is not None else None,
            "seconds_per_image": (time.perf_counter() - t0) / len(recs), "cached": False}


def fit_probe(x: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    clf = LogisticRegressionCV(Cs=np.logspace(-4, 2, 13).tolist(), cv=5, scoring="roc_auc", max_iter=5000,
                               random_state=SEED).fit(scaler.transform(x), y)
    return {"fit_on": f"{REFERENCE} CLS embeddings of probe_train", "C": float(clf.C_[0]),
            "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}


def probe_logits(probe: dict, x: np.ndarray) -> np.ndarray:
    return ((x - np.array(probe["mean"])) / np.array(probe["scale"])) @ np.array(probe["coef"]) + probe["intercept"]


def auroc_with_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 2000) -> dict:
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            boots.append(roc_auc_score(y[idx], s[idx]))
    return {"auroc": float(roc_auc_score(y, s)), "ci95_bootstrap": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n_boot": n_boot, "accuracy_at_p0.5": float(((s > 0) == y).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=sorted(BACKENDS), default=REFERENCE)
    ap.add_argument("--splits", default="gate,heldout")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--profile", default="accurate", help="tt backend precision profile (tt_rad_dino/tt/profiles.py)")
    ap.add_argument("--limit", type=int, default=None, help="class-balanced subset size per split (simulator runs)")
    ap.add_argument("--out", default=None, help="result file name under eval/ (default results_<backend>.json)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)

    splits = load_splits()
    is_tt = args.backend == "tt"
    encoder = make_encoder(args.backend, profile=args.profile) if is_tt else make_encoder(args.backend)
    tag = f"tt_{args.profile}" if is_tt else args.backend
    is_ref = args.backend == REFERENCE
    if is_ref and args.limit:
        raise SystemExit("--limit is for candidate backends; the reference always encodes the full split")
    if is_ref and not PROBE.exists():
        recs = records(splits["splits"]["probe_train"])
        emb = encode_split(args.backend, encoder, "probe_train", recs, keep_patch=False)
        PROBE.write_text(json.dumps(fit_probe(emb["cls"], np.array([r.label for r in recs])), indent=0) + "\n")
    if not PROBE.exists():
        raise SystemExit("eval/probe_fp32.json missing: run --backend cpu_fp32 first")
    probe = json.loads(PROBE.read_text())

    results = {
        "backend": args.backend,
        "weights": {"repo": WEIGHTS_REPO, "revision": WEIGHTS_REVISION},
        "dataset": splits["dataset"],
        "probe": {"file": "eval/probe_fp32.json", "C": probe["C"], "fit_on": probe["fit_on"]},
        "env": {"torch": torch.__version__, "threads": args.threads, "batch": BATCH,
                "host": f"{platform.system()} {platform.machine()} {platform.processor()}"},
        "command": "python code/scripts/eval.py " + " ".join(sys.argv[1:]),
        "profile": args.profile if is_tt else None,
        "limit": args.limit,
        "splits": {},
    }
    for name in args.splits.split(","):
        full = records(splits["splits"][name])
        idx = subset(full, args.limit)
        recs = [full[i] for i in idx]
        y = np.array([r.label for r in recs])
        ref_cls, ref_patch = (None, None) if is_ref else reference(name, full, idx)
        emb = encode_split(tag, encoder, name, recs, keep_patch=is_ref, ref_patch=ref_patch)
        logits = probe_logits(probe, emb["cls"])
        entry = {"n": len(recs), "n_pneumonia": int(y.sum()), "n_normal": int((1 - y).sum()),
                 "seconds_per_image": emb["seconds_per_image"], "cached": emb["cached"],
                 "encoder_digest": encoder_digest(tag), **auroc_with_ci(y, logits)}
        if args.limit:
            entry["images"] = [r.filename for r in recs]
        if not is_ref:
            ref_logits = probe_logits(probe, ref_cls)
            cls_cos = (emb["cls"] * ref_cls).sum(1) / np.linalg.norm(emb["cls"], axis=1) / np.linalg.norm(ref_cls, axis=1)
            ref_auroc = auroc_with_ci(y, ref_logits, n_boot=1)["auroc"]
            p, ref_p = 1 / (1 + np.exp(-logits)), 1 / (1 + np.exp(-ref_logits))
            entry["vs_cpu_fp32"] = {
                "auroc_fp32": ref_auroc,
                "auroc_delta": entry["auroc"] - ref_auroc,
                "cls_cosine": {"mean": float(cls_cos.mean()), "min": float(cls_cos.min())},
                "patch_cosine_per_image_mean": None if emb["patch_cos"] is None else
                    {"mean": float(emb["patch_cos"][:, 0].mean()), "min": float(emb["patch_cos"][:, 0].min())},
                "patch_cosine_per_image_min": None if emb["patch_cos"] is None else
                    {"mean": float(emb["patch_cos"][:, 1].mean()), "min": float(emb["patch_cos"][:, 1].min())},
                "p_pneumonia_abs_delta": {"mean": float(np.abs(p - ref_p).mean()), "max": float(np.abs(p - ref_p).max())},
                "decision_flips_at_p0.5": int(((logits > 0) != (ref_logits > 0)).sum()),
            }
        results["splits"][name] = entry
        print(name, json.dumps(entry))
    out = EVAL / (args.out or f"results_{'fp32_cpu' if is_ref else tag}.json")
    out.write_text(json.dumps(results, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
