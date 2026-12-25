"""DIAGNOSTIC, CPU only, cached outputs of the 2026-12-25 prereg (16 images, now used). Not a gate, not a score.

How much of each row's error is the cost of returning a bf16 CLS at all: round the fp32 reference CLS to bf16
(round to nearest even, the cast every bf16 output takes) and score it like a device output.
usage: python out_rounding.py <cache_dir> <sample.json> <probe.json> <out.json>
"""
import json
import sys

import numpy as np
import torch
from safetensors.numpy import load_file

cache, sample, probe_p, out_p = sys.argv[1:5]
imgs = [im["filename"] for im in json.load(open(sample))["images"]]
pr = json.load(open(probe_p))
mean, scale, coef, b0 = (np.array(pr[k]) for k in ("mean", "scale", "coef")), None, None, None
mean, scale, coef = (np.array(pr[k], dtype=np.float64) for k in ("mean", "scale", "coef"))
icpt = float(pr["intercept"])
v = coef / scale
fp = load_file(f"{cache}/ref.fp32.safetensors")
tags = {"bf16": load_file(f"{cache}/ref.bf16.safetensors")}
for t in ("fast_0.1.0", "fast", "accurate"):
    tags[t] = load_file(f"{cache}/device.{t}.safetensors")
sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
logit = lambda c: float(((c.astype(np.float64) - mean) / scale) @ coef + icpt)  # noqa: E731


def cos(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))


g = fp["cls"]
rnd = torch.from_numpy(g).to(torch.bfloat16).float().numpy()
rep = {"per_image": []}
print("logit check (probe on fp32 CLS vs cached fp32 logit):", max(abs(logit(g[i]) - float(fp["logit"][i])) for i in range(len(imgs))))
print(f"{'image':30s} {'slope':>6s} | {'dp_round':>9s} {'dlogit_r':>9s} {'1-cos_r':>9s} | dp: " + " ".join(f"{t:>10s}" for t in tags)
      + " | resid dlogit (tag - round): " + " ".join(f"{t:>10s}" for t in tags))
for i, f in enumerate(imgs):
    lf = logit(g[i])
    lr = logit(rnd[i])
    row = {"image": f, "p_fp32": sig(lf), "slope": sig(lf) * (1 - sig(lf)), "dlogit_round": lr - lf,
           "dp_round": abs(sig(lr) - sig(lf)), "cls_1mcos_round": 1 - cos(rnd[i], g[i]), "tags": {}}
    for t, o in tags.items():
        lt = logit(o["cls"][i])
        row["tags"][t] = {"dp": abs(sig(lt) - sig(lf)), "dlogit": lt - lf, "resid_dlogit": lt - lr,
                          "same_bf16_values_as_round": int((o["cls"][i] == rnd[i]).sum())}
    rep["per_image"].append(row)
    print(f"{f:30s} {row['slope']:6.3f} | {row['dp_round']:9.2e} {row['dlogit_round']:+9.2e} {row['cls_1mcos_round']:9.2e} | "
          + " ".join(f"{row['tags'][t]['dp']:10.2e}" for t in tags) + " | "
          + " ".join(f"{row['tags'][t]['resid_dlogit']:+10.2e}" for t in tags))
print("\nchannels with the largest |v * rounding error| on person124_bacteria_592.jpeg")
i = imgs.index("person124_bacteria_592.jpeg")
c = (rnd[i].astype(np.float64) - g[i]) * v
for k in np.argsort(-np.abs(c))[:5]:
    print(f"  ch {k}: fp32 {g[i][k]:+.6f} bf16-rounded {rnd[i][k]:+.6f} v {v[k]:+.4f} -> dlogit {c[k]:+.4e};"
          + " " + " ".join(f"{t}={tags[t]['cls'][i][k]:+.6f}" for t in tags))
print("v[38] rank by |v|:", int((np.abs(v) > abs(v[38])).sum()), "of 768; |v| median", float(np.median(np.abs(v))))
print("fp32 CLS[38] over the 16 images: min %.4f max %.4f" % (g[:, 38].min(), g[:, 38].max()))
for t in tags:
    rd = np.array([r["tags"][t]["resid_dlogit"] for r in rep["per_image"]])
    d = np.array([r["tags"][t]["dlogit"] for r in rep["per_image"]])
    print(f"{t:12s} dlogit rms {np.sqrt((d**2).mean()):.3e} | after removing the output rounding: rms {np.sqrt((rd**2).mean()):.3e} mean {rd.mean():+.3e}")
dr = np.array([r["dlogit_round"] for r in rep["per_image"]])
print(f"output rounding alone: dlogit rms {np.sqrt((dr**2).mean()):.3e} mean {dr.mean():+.3e}")
json.dump(rep, open(out_p, "w"), indent=1)
