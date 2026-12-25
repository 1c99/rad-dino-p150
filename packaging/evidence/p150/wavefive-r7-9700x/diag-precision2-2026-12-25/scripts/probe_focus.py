"""DIAGNOSTIC: the probe row per image, split into the channel-38 part and the rest, per computation.
usage: python probe_focus.py <cpu_diag.npz> <dev_diag.npz> <probe.json> <arm npz>... -- <image>..."""
import json
import sys

import numpy as np

args = sys.argv[1:]
cut = args.index("--")
cpu, dev, pr = np.load(args[0]), np.load(args[1]), json.load(open(args[2]))
arms, focus = args[3:cut], args[cut + 1:]
items = [it["filename"] for it in json.loads(str(cpu["items"]))]
mean, scale, coef = (np.array(pr[k], dtype=np.float64) for k in ("mean", "scale", "coef"))
v = coef / scale
logit = lambda c: ((c.astype(np.float64) - mean) / scale) @ coef + pr["intercept"]  # noqa: E731
sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
g = cpu["cls_fp32"].astype(np.float64)
comps = {"bf16": cpu["cls_bf16"], "mirror_res32_ln32": cpu["cls_mirror_res32_ln32"]}
comps |= {f"dev:{k[7:]}": dev[k][:, -1] for k in dev.files if k.startswith("stages_")}
for a in arms:
    z = np.load(a)
    n = a.rsplit("/", 1)[-1][4:-4]
    comps |= {f"arm {n}:{p}": z[f"cls_{p}"] for p in ("fast", "accurate")}
e_p = np.abs(sig(logit(comps["bf16"])) - sig(logit(g)))
bound = 1.5 * e_p + 2e-3
for f in focus:
    i = items.index(f)
    lf = logit(g[i])
    print(f"\n{f}: p_fp32 {sig(lf):.4f} slope {sig(lf) * (1 - sig(lf)):.3f} bound {bound[i]:.5f} (e_ref {e_p[i]:.5f})")
    for n, c in comps.items():
        d = c[i].astype(np.float64) - g[i]
        dl = float(d @ v)
        d38 = float(d[38] * v[38])
        dp = abs(sig(lf + dl) - sig(lf))
        print(f"  {n:26s} dlogit {dl:+.4f} = ch38 {d38:+.4f} + rest {dl - d38:+.4f} | dp {dp:.5f} d/bound {dp / bound[i]:.2f}")
print("\nsigned dlogit outside ch38, all 89 images: mean / rms")
for n, c in comps.items():
    d = c.astype(np.float64) - g
    rest = d @ v - d[:, 38] * v[38]
    print(f"  {n:26s} mean {rest.mean():+.4f} rms {np.sqrt((rest ** 2).mean()):.4f}")
