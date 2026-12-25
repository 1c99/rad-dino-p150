"""Accuracy check v2 on a second fresh held-out sample, as pre-registered in
packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-fresh2-2026-12-25/PREREG_PRECISION_FRESH2.md.

The frozen v2 rule (`tt_med_common.gates_v2`) and the port's v2 code path (`cleanroom_v2_port`: `RadDino.__call__`, the
shipped probe and its metrics) are used unchanged, through the helpers of v2_fresh.py (the first prereg's runner,
unchanged). This file adds the second sample, its exclusions, the tags and the verdict of the arena2 change.

    python code/scripts/v2_fresh2.py select [--write]           # the sample from the rule (committed files only)
    python code/scripts/v2_fresh2.py refs                       # fp32 + bf16 CPU references, canonical env, clean HEAD
    python code/scripts/v2_fresh2.py device --tree T --tag G    # device outputs of tree T, under ~/.p150.lock
    python code/scripts/v2_fresh2.py score                      # every row, the verdict, results.json
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_fresh as F  # noqa: E402

ROOT = F.ROOT
NAME = "fresh2-2026-12-25"
SAMPLE_JSON = ROOT / "eval" / "v2" / NAME / "sample.json"
MANIFEST = ROOT / "eval" / "v2" / NAME / "reference_manifest.v2.json"
CACHE = ROOT / "eval" / "cache" / f"v2-{NAME}"
EVIDENCE = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / f"prereg-precision-{NAME}"
PREREG = EVIDENCE / "PREREG_PRECISION_FRESH2.md"
FIRST_SAMPLE = ROOT / "eval" / "v2" / "fresh-2026-12-25" / "sample.json"
BASES = {"base0": "de498676a1eacc99ce7ac9a67b2552dadf850375",   # the shipped 0.1.0 profiles
         "base1": "d1e46e7363a78a8930cbce876aed8950db035688"}     # dev main: the 837a10f change (bf16 weights in fast)
TAGS = {"fast_0.1.0": ("base0", "fast"), "fast_base": ("base1", "fast"), "accurate_base": ("base1", "accurate"),
        "fast": ("head", "fast"), "accurate": ("head", "accurate")}
HEAD_TAGS, BASE_OF = ("fast", "accurate"), {"fast": ("fast_base", "fast_0.1.0"), "accurate": ("accurate_base",)}
PROBE_CH = 38  # the probe channel of the diagnosis (coef / scale = +50.3)


def diagnosis_images() -> list[tuple[str, str]]:
    """The 89 images of the arena2 diagnosis (2026-12-25; packaging/evidence/p150/wavefive-r7-9700x/
    diag-precision2-2026-12-25/scripts/diagset.py), rebuilt from committed files: the record (the shipped sample image,
    itself one of the DEV images, and the e2e gate and heldout subsets), the 16 Kermany validation images (DEV), the
    first fresh sample, and the 24 lowest-sha256 images per label of the `gate` half minus the e2e gate images."""
    subsets = json.loads((ROOT / "code" / "tt_rad_dino" / "tests" / "e2e_subsets.json").read_text())["splits"]
    gate = json.loads((ROOT / "eval" / "splits.json").read_text())["splits"]["gate"]
    out = [("RECORD9", "cxr_normal.jpeg")] + [("RECORD9", r["filename"]) for k in ("gate", "heldout") for r in subsets[k]]
    out += [("DEV16", f) for f, _ in F.DEV]
    out += [("PREREG16", im["filename"]) for im in json.loads(FIRST_SAMPLE.read_text())["images"]]
    used = {r["filename"] for r in subsets["gate"]}
    for label in (0, 1):
        pool = sorted((r for r in gate if r["label"] == label and r["filename"] not in used), key=lambda r: r["sha256"])
        out += [("GATEHALF48", r["filename"]) for r in pool[:24]]
    return out


def select() -> dict:
    """The rule of v2_fresh.select with more exclusions: also the first fresh sample and the diagnosis images."""
    splits = json.loads((ROOT / "eval" / "splits.json").read_text())["splits"]
    subsets = json.loads((ROOT / "code" / "tt_rad_dino" / "tests" / "e2e_subsets.json").read_text())["splits"]
    dupes = json.loads((ROOT / "eval" / "split_dupes.json").read_text())["cross_split_duplicates"]
    used = [(r["filename"], f"e2e_subsets {name}") for name, rows in subsets.items() for r in rows]
    used += [(f, "DEV") for f, _ in F.DEV]
    used += [(f, f"cross-split duplicate ({where})") for d in dupes for where, f in d["where"]]
    used += [(im["filename"], "first fresh sample") for im in json.loads(FIRST_SAMPLE.read_text())["images"]]
    used += [(f, f"arena2 diagnosis {s}") for s, f in diagnosis_images()]
    used_names, used_patients = {f for f, _ in used}, {F.patient(f) for f, _ in used}
    pool = [r for r in splits["heldout"] if r["filename"] not in used_names and F.patient(r["filename"]) not in used_patients]
    chosen = {}
    for label in (0, 1):
        taken, seen = [], set()
        for r in sorted((r for r in pool if r["label"] == label), key=lambda r: r["sha256"]):
            if F.patient(r["filename"]) in seen:
                continue
            seen.add(F.patient(r["filename"]))
            taken.append({"filename": r["filename"], "label": label, "sha256": r["sha256"], "patient": F.patient(r["filename"])})
            if len(taken) == F.PER_LABEL:
                break
        chosen[label] = taken
    images = chosen[0] + chosen[1]
    n = F.PER_LABEL
    groups = {f"fresh2_{k}": [2 * k, 2 * k + 1, n + 2 * k, n + 2 * k + 1] for k in range(n // 2)}
    return {"name": NAME, "kermany_split": "test", "pool": "eval/splits.json heldout", "pool_size": len(splits["heldout"]),
            "eligible": len(pool), "excluded": sorted({(why, f) for f, why in used}), "images": images, "groups": groups}


def _doc() -> dict:
    doc = json.loads(SAMPLE_JSON.read_text())
    if {k: doc[k] for k in ("images", "groups")} != {k: v for k, v in select().items() if k in ("images", "groups")}:
        sys.exit("the committed sample file does not match the rule")
    return doc


def cmd_select(args) -> None:
    doc = select()
    if args.write:
        SAMPLE_JSON.parent.mkdir(parents=True, exist_ok=True)
        SAMPLE_JSON.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {SAMPLE_JSON.relative_to(ROOT)}")
    for im in doc["images"]:
        print(im["label"], im["sha256"][:16], im["filename"])
    print(f"pool {doc['pool_size']}, eligible {doc['eligible']}, groups {doc['groups']}")


def cmd_refs(_args) -> None:
    import torch

    port, kermany = F._import_port(ROOT)
    host = port.refmanifest.host_env()
    if host["deviations"]:
        sys.exit(f"not the canonical environment: {host['deviations']}")
    commit = F._clean_head(ROOT)
    doc = _doc()
    s = F._split(port, NAME, F._records(kermany, doc))
    entries = []
    for role, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        t0 = dt.datetime.now()
        outs = port.reference(dtype)(s)
        path = CACHE / f"ref.{role}.safetensors"
        F._save(path, outs)
        entries.append(port.refmanifest.entry(ROOT, path, role=role, sample="all", split=NAME, tensor=F._flat(outs)))
        print(f"{role}: n={len(s.names)} {(dt.datetime.now() - t0).total_seconds():.1f}s "
              f"tensor_sha256={entries[-1]['tensor_sha256'][:16]}", flush=True)
    man = port.refmanifest.build("rad-dino-p150", commit, entries, host)
    man["inputs"] = {NAME: s.describe()}
    man["created"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


def cmd_device(args) -> None:
    tree = Path(args.tree).resolve()
    kind, profile = TAGS[args.tag]
    commit = F._clean_head(tree)
    if kind in BASES and commit != BASES[kind]:
        sys.exit(f"tag {args.tag} needs the tree at {BASES[kind]}, got {commit}")
    if kind == "head" and (tree != ROOT.resolve() or commit != F._clean_head(ROOT)):
        sys.exit(f"tag {args.tag} needs this tree ({ROOT})")
    port, kermany = F._import_port(tree)
    from tt_rad_dino.tt.profiles import PROFILES

    assert Path(sys.modules["tt_rad_dino.tt.profiles"].__file__).resolve().is_relative_to(tree)
    doc = _doc()
    s = F._split(port, NAME, F._records(kermany, doc))
    t0 = dt.datetime.now()
    with port.device(profile) as run:
        outs = run(s)
    path = CACHE / f"device.{args.tag}.safetensors"
    F._save(path, outs)
    meta = {"tag": args.tag, "tree": kind, "commit": commit, "code_tree": F._git(tree, "rev-parse", "HEAD:code"),
            "profile": dataclasses.asdict(PROFILES[profile]), "file_sha256": port.refmanifest.file_sha256(path),
            "tensor_sha256": {k: port.refmanifest.tensor_sha256(v) for k, v in outs.items()},
            "run": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"device {args.tag} ({kind} {commit[:7]}, {profile}): {(dt.datetime.now() - t0).total_seconds():.1f}s "
          f"cls {meta['tensor_sha256']['cls'][:16]}", flush=True)


def verdict(rows: list[dict]) -> dict:
    """The pre-registered verdict (the second pre-registration, section 6)."""
    g = F.port_mod().gates_v2
    by = {(r["tag"], r["split"], r["metric"]): r for r in rows}
    keys = sorted({(s, m) for _, s, m in by})
    bad_ref = [r["key"] for r in rows if r["verdict"] in (g.INCONCLUSIVE, g.NO_DATA)]
    p1 = [by[(t, s, m)]["key"] for t in HEAD_TAGS for s, m in keys if by[(t, s, m)]["verdict"] != g.PASS]
    p2 = [f"{b} -> {t}:{s}.{m}" for t in HEAD_TAGS for b in BASE_OF[t] for s, m in keys
          if by[(b, s, m)]["verdict"] == g.PASS and by[(t, s, m)]["verdict"] == g.FAIL]
    v = g.INCONCLUSIVE if bad_ref else g.FAIL if (p1 or p2) else g.PASS
    per_tag = {t: g.port_verdict([g.Result(r["key"], r["verdict"], r["type"], None, None, None, "")
                                  for r in rows if r["tag"] == t]) for t in TAGS}
    counts = {t: {x: sum(r["verdict"] == x and r["tag"] == t for r in rows) for x in (g.PASS, g.FAIL)} for t in TAGS}
    return {"verdict": v, "P1_head_rows_not_pass": p1, "P2_pass_to_fail": p2, "rows_inconclusive_or_no_data": bad_ref,
            "v2_verdict_per_tag": per_tag, "counts_per_tag": counts}


def mechanism(ref: dict, outs: dict) -> dict:
    """Reported, not part of the verdict: the probe-logit shift that CLS[PROBE_CH] alone causes, per tag and image."""
    p = json.loads((ROOT / "code" / "tt_rad_dino" / "probe" / "pneumonia_probe.json").read_text())
    v = p["coef"][PROBE_CH] / p["scale"][PROBE_CH]
    g = ref["cls"][:, PROBE_CH].double().numpy()
    return {t: [float(x) for x in (o["cls"][:, PROBE_CH].double().numpy() - g) * v] for t, o in outs.items()} | {"v": v}


def cmd_score(_args) -> None:
    from safetensors.torch import load_file

    port = F.port_mod()
    doc = _doc()
    man = json.loads(MANIFEST.read_text())
    problems = port.refmanifest.verify(man, ROOT)
    fp32_ref = port.refmanifest.ref_for(man, ROOT, role="fp32", sample="all", split=NAME)
    bf16_ref = port.refmanifest.ref_for(man, ROOT, role="bf16", sample="all", split=NAME)
    ref, bf16 = load_file(str(CACHE / "ref.fp32.safetensors")), load_file(str(CACHE / "ref.bf16.safetensors"))
    overrides = ({k: v["type"] for k, v in json.loads(F.METRICS_JSON.read_text())["metrics"].items()}
                 if F.METRICS_JSON.is_file() else {})
    metas = {t: json.loads((CACHE / f"device.{t}.json").read_text()) for t in TAGS}
    for t, m in metas.items():
        if port.refmanifest.file_sha256(CACHE / f"device.{t}.safetensors") != m["file_sha256"]:
            sys.exit(f"device.{t}: file changed since the run")
    outs = {t: load_file(str(CACHE / f"device.{t}.safetensors")) for t in TAGS}
    rows = []
    for t in TAGS:
        rows += F._rows(port, doc, outs[t], ref, bf16, fp32_ref, bf16_ref, overrides, t)
    result = {"schema": "rad-dino-p150/v2-fresh2-result/v1", "prereg": PREREG.relative_to(ROOT).as_posix(),
              "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
              "sample": {"path": SAMPLE_JSON.relative_to(ROOT).as_posix(), "sha256": port.refmanifest.file_sha256(SAMPLE_JSON)},
              "port_commit": F._git(ROOT, "rev-parse", "HEAD"), "code_tree": F._git(ROOT, "rev-parse", "HEAD:code"),
              "bases": BASES, "K": port.gates_v2.K, "floors": port.gates_v2.FLOORS, "overrides": overrides,
              "manifest": {"path": MANIFEST.relative_to(ROOT).as_posix(), "sha256": port.refmanifest.file_sha256(MANIFEST),
                           "problems": problems, "port_commit": man["port_commit"]},
              "device_runs": metas, "scored": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
              **verdict(rows), "mechanism_ch38_logit_shift": mechanism(ref, {"bf16_cpu": bf16, **outs}), "rows": rows}
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"verdict {result['verdict']}; v2 per tag {result['v2_verdict_per_tag']}; counts {result['counts_per_tag']}")
    for k in ("P1_head_rows_not_pass", "P2_pass_to_fail", "rows_inconclusive_or_no_data"):
        print(f"  {k}: {result[k]}")
    for r in rows:
        print(f"  {r['verdict']:5s} {r['key']}: {r['reason']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--write", action="store_true")
    s.set_defaults(fn=cmd_select)
    sub.add_parser("refs").set_defaults(fn=cmd_refs)
    d = sub.add_parser("device")
    d.add_argument("--tree", required=True)
    d.add_argument("--tag", required=True, choices=sorted(TAGS))
    d.set_defaults(fn=cmd_device)
    sub.add_parser("score").set_defaults(fn=cmd_score)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
