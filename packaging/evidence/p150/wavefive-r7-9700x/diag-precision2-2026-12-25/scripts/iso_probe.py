"""DIAGNOSTIC: the probe-logit error each block injects when fed the fp32 golden input (iso arrays of cpu_diag and
dev_diag), seen through the final LayerNorm (fp32 weights) and the probe direction coef / scale, outside channel 38.
usage: python iso_probe.py <cpu_diag.npz> <dev_diag.npz> <probe.json>"""
import json
import sys

import numpy as np

cpu, dev, pr = np.load(sys.argv[1]), np.load(sys.argv[2]), json.load(open(sys.argv[3]))
v = np.array(pr["coef"]) / np.array(pr["scale"])
v[38] = 0.0
lw, lb = cpu["ln_w"].astype(np.float64), cpu["ln_b"].astype(np.float64)


def ln(x):
    x = x.astype(np.float64)
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + 1e-6) * lw + lb


ic, idv = cpu["iso"], dev["iso"]
have = [i for i in range(ic.shape[0]) if not np.isnan(ic[i, 0, 0, 0]) and not np.isnan(idv[i, 0, 0, 0])]
print(f"{len(have)} images; logit error injected per block (mean / rms over images), channel 38 excluded")
print(f"{'block':5s} {'bf16 CPU':>18s} {'device accurate':>18s} {'device fast':>18s}")
tot = np.zeros(3)
for b in range(ic.shape[1]):
    g = ln(ic[have, b, 0])
    cols = [(ln(ic[have, b, 1]) - g) @ v, (ln(idv[have, 0, b]) - g) @ v, (ln(idv[have, 1, b]) - g) @ v]
    tot += [c.mean() for c in cols]
    print(f"{b:5d} " + " ".join(f"{c.mean():+8.4f} / {np.sqrt((c ** 2).mean()):.4f}" for c in cols))
print("sum of block means: " + " ".join(f"{t:+.4f}" for t in tot))
