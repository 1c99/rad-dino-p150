"""DIAGNOSTIC, CPU only, cached outputs of the 2026-12-25 prereg (16 images, now used). Not a gate, not a score.

For each image: probe logit of fp32, the signed logit error and the CLS 1-cos of bf16 CPU and every device tag,
the per-channel split of the logit error and of the CLS error energy.
usage: python cache_probe.py <cache_dir> <sample.json> <probe.json> <out.json>
"""
import json
import sys

import numpy as np
from safetensors.numpy import load_file

cache, sample, probe_p, out_p = sys.argv[1:5]
imgs = [im["filename"] for im in json.load(open(sample))["images"]]
pr = json.load(open(probe_p))
v = np.array(pr["coef"]) / np.array(pr["scale"])
fp = load_file(f"{cache}/ref.fp32.safetensors")
tags = {"bf16": load_file(f"{cache}/ref.bf16.safetensors")}
for t in ("fast_0.1.0", "fast", "accurate", "accurate_base"):
    tags[t] = load_file(f"{cache}/device.{t}.safetensors")
sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def cos(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


rep = {"images": imgs, "per_image": [], "summary": {}}
g = fp["cls"].astype(np.float64)
lg = fp["logit"].astype(np.float64)
for i, f in enumerate(imgs):
    row = {"image": f, "logit_fp32": float(lg[i]), "p_fp32": float(sig(lg[i])), "slope": float(sig(lg[i]) * (1 - sig(lg[i])))}
    for t, o in tags.items():
        d = o["cls"][i].astype(np.float64) - g[i]
        dl = float(o["logit"][i] - lg[i])
        row[t] = {"dlogit": dl, "dlogit_from_cls": float(d @ v), "dp": float(sig(o["logit"][i]) - sig(lg[i])),
                  "cls_1mcos": float(1 - cos(o["cls"][i], g[i]))}
    rep["per_image"].append(row)

print(f"{'image':32s} {'p_fp32':>7s} {'slope':>6s} | dlogit: " + " ".join(f"{t:>11s}" for t in tags))
for r in rep["per_image"]:
    print(f"{r['image']:32s} {r['p_fp32']:7.4f} {r['slope']:6.3f} | " + " ".join(f"{r[t]['dlogit']:+11.3e}" for t in tags))
print("\nCLS 1-cos per image")
for r in rep["per_image"]:
    print(f"{r['image']:32s} " + " ".join(f"{r[t]['cls_1mcos']:11.3e}" for t in tags))
for t in tags:
    dl = np.array([r[t]["dlogit"] for r in rep["per_image"]])
    c = np.array([r[t]["cls_1mcos"] for r in rep["per_image"]])
    rep["summary"][t] = {"dlogit_mean": float(dl.mean()), "dlogit_rms": float(np.sqrt((dl**2).mean())),
                         "cls_1mcos_mean": float(c.mean()), "cls_1mcos_max": float(c.max())}
    print(f"{t:14s} dlogit mean {dl.mean():+.3e} rms {np.sqrt((dl**2).mean()):.3e} | CLS 1-cos mean {c.mean():.3e} max {c.max():.3e}")

# error-vector correlations between tags (CLS), averaged over images
print("\nmean cosine between CLS error vectors (dev - fp32), over 16 images")
names = list(tags)
corr = {}
for a in names:
    line = []
    for b in names:
        cs = [cos(tags[a]["cls"][i] - g[i], tags[b]["cls"][i] - g[i]) for i in range(len(imgs))]
        corr[f"{a}|{b}"] = float(np.mean(cs))
        line.append(f"{np.mean(cs):+.3f}")
    print(f"{a:14s} " + " ".join(line))
rep["err_vector_cos"] = corr

# channel split of the two failing rows
focus = {"person124_bacteria_592.jpeg": "logit", "NORMAL2-IM-0352-0001.jpeg": "cls"}
rep["focus"] = {}
for f, kind in focus.items():
    i = imgs.index(f)
    rep["focus"][f] = {}
    print(f"\n== {f} ({kind})")
    for t in names:
        d = tags[t]["cls"][i].astype(np.float64) - g[i]
        if kind == "logit":
            c = d * v
            top = np.argsort(-np.abs(c))[:10]
            tot = c.sum()
            rep["focus"][f][t] = {"dlogit_from_cls": float(tot), "top": [(int(k), float(c[k])) for k in top]}
            print(f"  {t:14s} dlogit {tot:+.3e}  top: " + " ".join(f"{k}:{c[k]:+.2e}" for k in top[:8]))
        else:
            # 1 - cos ~ 0.5 * |d_perp|^2 / |g|^2 ; split energy of the component orthogonal to g
            gi = g[i]
            dp = d - (d @ gi) / (gi @ gi) * gi
            e = dp**2
            top = np.argsort(-e)[:10]
            rep["focus"][f][t] = {"top_energy_share": [(int(k), float(e[k] / e.sum())) for k in top],
                                  "top10_share": float(e[top].sum() / e.sum())}
            print(f"  {t:14s} top10 share {e[top].sum()/e.sum():.3f}: " + " ".join(f"{k}:{e[k]/e.sum():.3f}" for k in top[:8]))
json.dump(rep, open(out_p, "w"), indent=1)
print("wrote", out_p)
