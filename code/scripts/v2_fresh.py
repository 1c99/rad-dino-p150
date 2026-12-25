"""Accuracy check v2 on a fresh held-out sample, as pre-registered in
packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-2026-12-25/PREREG_PRECISION_2026-12-25.md.

The frozen v2 rule (`tt_med_common.gates_v2`, tt-med docs/GATES_V2_PREREG.md) and the port's own v2 code path
(`cleanroom_v2_port`: `RadDino.__call__`, the shipped probe and its metrics) are used unchanged. This file adds only
the sample, its splits and the pre-registered verdict of the 2026-12-25 change of the `fast` precision.

    python code/scripts/v2_fresh.py select [--write]           # the sample from the rule (Mac or the test PC)
    python code/scripts/v2_fresh.py refs                       # fp32 + bf16 CPU references, canonical env, clean HEAD
    python code/scripts/v2_fresh.py device --tree T --tag G    # device outputs of the port tree T, under ~/.p150.lock
    python code/scripts/v2_fresh.py score                      # every row, the verdict, results.json

Tags: `fast_0.1.0` and `accurate_base` from the base tree (de49867, the shipped profiles), `fast` and `accurate` from
this tree. Tensors go to eval/cache/ (not committed); the manifest and the sample are committed under eval/v2/.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "fresh-2026-12-25"
SAMPLE_JSON = ROOT / "eval" / "v2" / NAME / "sample.json"
MANIFEST = ROOT / "eval" / "v2" / NAME / "reference_manifest.v2.json"
CACHE = ROOT / "eval" / "cache" / f"v2-{NAME}"
EVIDENCE = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / f"prereg-precision-{NAME[6:]}"
PREREG = EVIDENCE / "PREREG_PRECISION_2026-12-25.md"
METRICS_JSON = ROOT / "eval" / "gates_v2.metrics.json"
BASE = "de498676a1eacc99ce7ac9a67b2552dadf850375"   # dev main before the change: the shipped 0.1.0 profiles
PER_LABEL = 8                                         # images per label; 4 splits of 2 NORMAL + 2 PNEUMONIA
TAGS = {"fast_0.1.0": ("base", "fast"), "accurate_base": ("base", "accurate"),
        "fast": ("head", "fast"), "accurate": ("head", "accurate")}
SCORED = ("fast_0.1.0", "fast", "accurate")
GROUP_METRICS = ("cls_cosine", "patch_cosine_mean", "auroc_abs_delta")       # the frozen gate / heldout list
SINGLE_METRICS = ("cls_cosine", "patch_cosine_mean", "p_pneumonia_abs_err")  # the frozen sample list

# DEV: the 16 Kermany validation images the change was chosen on (fail-rad-dino-p150 ROOTCAUSE.md, both arena arms).
# `refs` checks this list against the dataset.
DEV = (
    ("person1951_bacteria_4882.jpeg", "1136fa7a74528c4b6dd55b7318dedefdbc7b523db09928b1ebdf276fef31f08b"),
    ("NORMAL2-IM-1438-0001.jpeg", "19deafbd4cb13b7bca7e9c83466066c0d0c9e1678861519dcb1d0a45a79b0362"),
    ("NORMAL2-IM-1436-0001.jpeg", "1b96b8ba4d279362a396c2864f76eb3f30ba910f63573491ed2203b4e728f5c7"),
    ("NORMAL2-IM-1431-0001.jpeg", "1eab167cd836a153ddeb61a0e59ff21b276fb79b0aab70491605a77ffc52f4ac"),
    ("person1952_bacteria_4883.jpeg", "3fef55b2ba3c51c66ad41122ed4f640c19bb549d850d53fbbe3a4f18d9eb4e82"),
    ("person1949_bacteria_4880.jpeg", "5bde846e4a137b37e568c66a61752b4c5cfe2057b0f4af6bfd3cfab3db1202b8"),
    ("person1946_bacteria_4874.jpeg", "8bbf92ad61e43b7ff8c12eff396594cfbc631e4a1daff80deba3d929f6199cb0"),
    ("person1946_bacteria_4875.jpeg", "905a703da2ca12326f2d88ce9b9823290bad97e98c8179e77393c56f86978caa"),
    ("NORMAL2-IM-1440-0001.jpeg", "91c3cb7e4c579b7f9d7f48780575caacfbc51898841cdc0d0d1a388bbba47203"),
    ("NORMAL2-IM-1427-0001.jpeg", "95fe6dd24fc010ee526e40457ff34ef057d257c71b22ac9fd312094d4d7b2a37"),
    ("person1954_bacteria_4886.jpeg", "9904f0fec6adc349c35452fa9909721b9dfcb02a254c76b9d329f3432151ed39"),
    ("person1947_bacteria_4876.jpeg", "a10dda144959f77c7589b2c874da00d9649e34ee96660b87ef8d720083524154"),
    ("NORMAL2-IM-1437-0001.jpeg", "a73c06abbb473b57c90374424f86f0d7876bdbdb5c3ed8c681e4bd6f09778c38"),
    ("NORMAL2-IM-1430-0001.jpeg", "ba2d0ff79c2758dc75331c3242dfc05b0108df3affc5402b55b6d9b81f44c2a0"),
    ("NORMAL2-IM-1442-0001.jpeg", "d30b85c96b78dabe1ddf05867a687dffe7a9a067cd72485abace2fc959c2a503"),
    ("person1950_bacteria_4881.jpeg", "e1d5161b6a6d82ccbee47fd8dfb1a6d44eded1d7e4f164121dd2a229bdc43f5d"),
)


def patient(filename: str) -> str:
    """The patient key of `kermany.Record.patient`: personN for pneumonia files, the IM-XXXX study id otherwise."""
    m = re.match(r"(person\d+)_", filename) or re.search(r"(IM-\d+)", filename)
    return m.group(1) if m else filename


def select() -> dict:
    """The fresh sample by the pre-registered rule, from committed files only (no image bytes needed)."""
    splits = json.loads((ROOT / "eval" / "splits.json").read_text())["splits"]
    subsets = json.loads((ROOT / "code" / "tt_rad_dino" / "tests" / "e2e_subsets.json").read_text())["splits"]
    dupes = json.loads((ROOT / "eval" / "split_dupes.json").read_text())["cross_split_duplicates"]
    used = [(r["filename"], r["sha256"], f"e2e_subsets {name}") for name, rows in subsets.items() for r in rows]
    used += [(f, s, "DEV") for f, s in DEV]
    used += [(f, d["sha256"], f"cross-split duplicate ({where})") for d in dupes for where, f in d["where"]]
    used_sha = {s for _, s, _ in used}
    used_patients = {patient(f) for f, _, _ in used}
    pool = [r for r in splits["heldout"] if r["sha256"] not in used_sha and patient(r["filename"]) not in used_patients]
    chosen = {}
    for label in (0, 1):
        taken, seen = [], set()
        for r in sorted((r for r in pool if r["label"] == label), key=lambda r: r["sha256"]):
            if patient(r["filename"]) in seen:
                continue
            seen.add(patient(r["filename"]))
            taken.append({"filename": r["filename"], "label": label, "sha256": r["sha256"],
                          "patient": patient(r["filename"])})
            if len(taken) == PER_LABEL:
                break
        chosen[label] = taken
    images = chosen[0] + chosen[1]
    groups = {f"fresh{k}": [2 * k, 2 * k + 1, PER_LABEL + 2 * k, PER_LABEL + 2 * k + 1] for k in range(PER_LABEL // 2)}
    return {"name": NAME, "kermany_split": "test", "pool": "eval/splits.json heldout",
            "pool_size": len(splits["heldout"]), "eligible": len(pool),
            "excluded": sorted({(why, f) for f, _, why in used}), "images": images, "groups": groups}


def _git(tree: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=tree, text=True).strip()


def _clean_head(tree: Path) -> str:
    if _git(tree, "status", "--porcelain", "--untracked-files=no"):
        sys.exit(f"{tree.name}: uncommitted changes; the run records the commit")
    return _git(tree, "rev-parse", "HEAD")


def _import_port(tree: Path):
    """cleanroom_v2_port and kermany of `tree` (its package first on sys.path)."""
    sys.path[:0] = [str(tree / "code"), str(tree / "code" / "scripts")]
    import cleanroom_v2_port as port
    import kermany

    assert Path(port.__file__).resolve().is_relative_to(tree.resolve()), port.__file__
    return port, kermany


def _records(kermany, doc: dict):
    by = kermany.by_filename("test")
    recs = [by[im["filename"]] for im in doc["images"]]
    bad = [r.filename for r, im in zip(recs, doc["images"]) if r.sha256 != im["sha256"] or r.label != im["label"]]
    if bad:
        sys.exit(f"dataset bytes or labels differ from the sample file: {bad}")
    dev = {(r.filename, r.sha256) for r in kermany.load_split("validation")}
    if dev != set(DEV):
        sys.exit("DEV differs from the Kermany validation split")
    return recs


def _split(port, name: str, recs) -> object:
    return port.Split(name, tuple(r.filename for r in recs), tuple(r.data for r in recs), tuple(r.label for r in recs))


def _save(path: Path, outs: dict) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().contiguous() for k, v in outs.items()}, str(path))


def _flat(outs: dict):
    import torch

    return torch.cat([outs[k].detach().float().reshape(-1) for k in sorted(outs)])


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

    port, kermany = _import_port(ROOT)
    host = port.refmanifest.host_env()
    if host["deviations"]:
        sys.exit(f"not the canonical environment: {host['deviations']}")
    commit = _clean_head(ROOT)
    doc = _doc()
    s = _split(port, NAME, _records(kermany, doc))
    entries = []
    for role, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        t0 = dt.datetime.now()
        outs = port.reference(dtype)(s)
        path = CACHE / f"ref.{role}.safetensors"
        _save(path, outs)
        entries.append(port.refmanifest.entry(ROOT, path, role=role, sample="all", split=NAME, tensor=_flat(outs)))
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
    commit = _clean_head(tree)
    if kind == "base" and commit != BASE:
        sys.exit(f"tag {args.tag} needs the base tree at {BASE}, got {commit}")
    if kind == "head" and (tree != ROOT.resolve() or commit != _clean_head(ROOT)):
        sys.exit(f"tag {args.tag} needs this tree ({ROOT})")
    port, kermany = _import_port(tree)
    from tt_rad_dino.tt.profiles import PROFILES

    assert Path(sys.modules["tt_rad_dino.tt.profiles"].__file__).resolve().is_relative_to(tree)
    doc = _doc()
    s = _split(port, NAME, _records(kermany, doc))
    t0 = dt.datetime.now()
    with port.device(profile) as run:
        outs = run(s)
    path = CACHE / f"device.{args.tag}.safetensors"
    _save(path, outs)
    meta = {"tag": args.tag, "tree": kind, "commit": commit, "code_tree": _git(tree, "rev-parse", "HEAD:code"),
            "profile": dataclasses.asdict(PROFILES[profile]),
            "file_sha256": port.refmanifest.file_sha256(path),
            "tensor_sha256": {k: port.refmanifest.tensor_sha256(v) for k, v in outs.items()},
            "run": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"device {args.tag} ({kind} {commit[:7]}, {profile}): {(dt.datetime.now() - t0).total_seconds():.1f}s "
          f"cls {meta['tensor_sha256']['cls'][:16]}", flush=True)


def _rows(port, doc: dict, dev: dict, ref: dict, bf16: dict, fp32_ref, bf16_ref, overrides: dict, tag: str):
    """Every pre-registered row of one tag: the 4-image groups, then every image as a 1-image split."""
    images, names = doc["images"], [im["filename"] for im in doc["images"]]
    splits = [(g, idx, "heldout", GROUP_METRICS) for g, idx in doc["groups"].items()]
    splits += [(f"one:{names[i]}", [i], "sample", SINGLE_METRICS) for i in range(len(images))]
    out = []
    for split, idx, kind, metrics in splits:
        s = port.Split(kind, tuple(names[i] for i in idx), (b"",) * len(idx), tuple(images[i]["label"] for i in idx))
        take = lambda o: {k: v[idx] for k, v in o.items()}  # noqa: E731
        m_dev, m_bf = port.metrics(take(dev), take(ref), s), port.metrics(take(bf16), take(ref), s)
        for metric in metrics:
            row = port.gates_v2.Row(f"{tag}:{split}.{metric}", metric, m_dev[metric], m_bf[metric], fp32_ref, bf16_ref)
            r = port.gates_v2.evaluate(row, overrides)
            out.append({"key": r.key, "tag": tag, "split": split, "images": [names[i] for i in idx], "metric": metric,
                        "type": r.type, "device": row.device, "ref_bf16": row.ref_bf16, "d_device": r.d_device,
                        "e_ref": r.e_ref, "bound": r.bound,
                        "d_over_bound": None if not r.bound or r.d_device is None else r.d_device / r.bound,
                        "verdict": r.verdict, "reason": r.reason})
    return out


def verdict(rows: list[dict], accurate_identical: bool) -> dict:
    """The pre-registered verdict (the first pre-registration, section 5)."""
    g = port_mod().gates_v2
    by = {(r["tag"], r["split"], r["metric"]): r for r in rows}
    keys = sorted({(s, m) for t, s, m in by})
    bad_ref = [r["key"] for r in rows if r["verdict"] in (g.INCONCLUSIVE, g.NO_DATA)]
    cls_new = [by[("fast", s, m)] for s, m in keys if m == "cls_cosine"]
    p1 = [r["key"] for r in cls_new if r["verdict"] != g.PASS]
    p2 = [s + "." + m for s, m in keys
          if by[("fast_0.1.0", s, m)]["verdict"] == g.PASS and by[("fast", s, m)]["verdict"] == g.FAIL]
    power = [by[("fast_0.1.0", s, m)]["key"] for s, m in keys
             if m == "cls_cosine" and by[("fast_0.1.0", s, m)]["verdict"] == g.FAIL]
    if bad_ref:
        v = g.INCONCLUSIVE
    elif p1 or p2 or not accurate_identical:
        v = g.FAIL
    elif not power:
        v = g.INCONCLUSIVE
    else:
        v = g.PASS
    per_tag = {t: g.port_verdict([g.Result(r["key"], r["verdict"], r["type"], None, None, None, "")
                                  for r in rows if r["tag"] == t]) for t in SCORED}
    counts = {t: {x: sum(r["verdict"] == x and r["tag"] == t for r in rows) for x in (g.PASS, g.FAIL)} for t in SCORED}
    return {"verdict": v, "P1_new_fast_cls_rows_not_pass": p1, "P2_pass_to_fail": p2,
            "P3_accurate_bit_identical": accurate_identical, "power_old_fast_cls_fails": power,
            "rows_inconclusive_or_no_data": bad_ref, "v2_verdict_per_tag": per_tag, "counts_per_tag": counts}


_PORT = []


def port_mod():
    if not _PORT:
        _PORT.append(_import_port(ROOT)[0])
    return _PORT[0]


def cmd_score(_args) -> None:
    from safetensors.torch import load_file

    port = port_mod()
    doc = _doc()
    man = json.loads(MANIFEST.read_text())
    problems = port.refmanifest.verify(man, ROOT)
    fp32_ref = port.refmanifest.ref_for(man, ROOT, role="fp32", sample="all", split=NAME)
    bf16_ref = port.refmanifest.ref_for(man, ROOT, role="bf16", sample="all", split=NAME)
    ref, bf16 = load_file(str(CACHE / "ref.fp32.safetensors")), load_file(str(CACHE / "ref.bf16.safetensors"))
    overrides = ({k: v["type"] for k, v in json.loads(METRICS_JSON.read_text())["metrics"].items()}
                 if METRICS_JSON.is_file() else {})
    metas = {t: json.loads((CACHE / f"device.{t}.json").read_text()) for t in TAGS}
    for t, m in metas.items():
        if port.refmanifest.file_sha256(CACHE / f"device.{t}.safetensors") != m["file_sha256"]:
            sys.exit(f"device.{t}: file changed since the run")
    rows = []
    for t in SCORED:
        rows += _rows(port, doc, load_file(str(CACHE / f"device.{t}.safetensors")), ref, bf16, fp32_ref, bf16_ref,
                      overrides, t)
    identical = metas["accurate"]["tensor_sha256"] == metas["accurate_base"]["tensor_sha256"]
    result = {"schema": "rad-dino-p150/v2-fresh-result/v1", "prereg": PREREG.relative_to(ROOT).as_posix(),
              "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
              "sample": {"path": SAMPLE_JSON.relative_to(ROOT).as_posix(),
                         "sha256": port.refmanifest.file_sha256(SAMPLE_JSON)},
              "port_commit": _git(ROOT, "rev-parse", "HEAD"), "code_tree": _git(ROOT, "rev-parse", "HEAD:code"),
              "base_commit": BASE,
              "K": port.gates_v2.K, "floors": port.gates_v2.FLOORS, "overrides": overrides,
              "manifest": {"path": MANIFEST.relative_to(ROOT).as_posix(),
                           "sha256": port.refmanifest.file_sha256(MANIFEST), "problems": problems,
                           "port_commit": man["port_commit"]},
              "device_runs": metas, "scored": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
              **verdict(rows, identical), "rows": rows}
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"verdict {result['verdict']}; v2 per tag {result['v2_verdict_per_tag']}; counts {result['counts_per_tag']}")
    for k in ("P1_new_fast_cls_rows_not_pass", "P2_pass_to_fail", "P3_accurate_bit_identical",
              "power_old_fast_cls_fails", "rows_inconclusive_or_no_data"):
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
