"""DIAGNOSTIC analysis of cpu_diag.npz + dev_diag.npz (no device, no reference run). Not a gate, not a score.

Per image, per computation: the v2 distances of the three per-image rows (cls_cosine, patch_cosine_mean,
p_pneumonia_abs_err) against fp32, divided by the frozen per-image bound 1.5 * e_ref(bf16 CPU) + floor. Then the
stage-by-stage CLS error of the two failing images, the per-block error injected on golden inputs, and channel 38.
usage: python analyze.py <cpu_diag.npz> <dev_diag.npz> <probe.json> <out.json> [arm_<name>.npz ...]
"""
import json
import sys

import numpy as np

cpu = np.load(sys.argv[1])
dev = np.load(sys.argv[2])
pr = json.load(open(sys.argv[3]))
out_p = sys.argv[4]
items = json.loads(str(cpu["items"]))
meta = json.loads(str(dev["meta"]))
N = len(items)
mean, scale, coef = (np.array(pr[k], dtype=np.float64) for k in ("mean", "scale", "coef"))
icpt = float(pr["intercept"])
K, FL_SIM, FL_ABS = 1.5, 1e-5, 2e-3
lw, lb = cpu["ln_w"].astype(np.float64), cpu["ln_b"].astype(np.float64)
sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
logit = lambda c: ((c.astype(np.float64) - mean) / scale) @ coef + icpt  # noqa: E731


def cos(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def lnview(x):
    x = x.astype(np.float64)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-6) * lw + lb


g_cls = cpu["cls_fp32"].astype(np.float64)
g_logit = logit(g_cls)
comps = {"bf16": (cpu["cls_bf16"], cpu["patch_bf16"])}
for k in ("mirror", "mirror_ln32", "mirror_res32", "mirror_res32_ln32"):
    comps[k] = (cpu[f"cls_{k}"], cpu[f"patch_{k}"])
for k in dev.files:
    if k.startswith("stages_"):
        v = k[len("stages_"):]
        comps[f"dev:{v}"] = (dev[k][:, -1], dev[f"patch_{v}"])
for path in sys.argv[5:]:
    arm = np.load(path)
    assert json.loads(str(arm["items"])) == items
    name = path.rsplit("/", 1)[-1][len("arm_"):-len(".npz")]
    for prof in ("fast", "accurate"):
        comps[f"arm {name}:{prof}"] = (arm[f"cls_{prof}"], arm[f"patch_{prof}"])
d = {}
for name, (cls, patch) in comps.items():
    d[name] = {"cls": np.maximum(0, 1 - cos(cls, g_cls)), "patch": np.maximum(0, np.asarray(patch, dtype=np.float64)),
               "p": np.abs(sig(logit(cls)) - sig(g_logit)), "dlogit": logit(cls) - g_logit}
e = d["bf16"]
bound = {"cls": K * e["cls"] + FL_SIM, "patch": K * e["patch"] + FL_SIM, "p": K * e["p"] + FL_ABS}
sets = sorted({it["set"] for it in items})
rep = {"N": N, "sets": {s: sum(it["set"] == s for it in items) for s in sets}, "per_comp": {}, "repro": meta["repro"],
       "dtypes": meta["dtypes"], "errors": meta["errors"]}
print(f"N={N} {rep['sets']}; device repro: " + "; ".join(
    f"{v} CLS {sum(r['cls_equal'] for r in rr)}/{len(rr)} patch {sum(r['patch_equal'] for r in rr)}/{len(rr)}" for v, rr in meta["repro"].items()))
print(f"device out dtypes {meta['dtypes']} errors {meta['errors']}")
print(f"\n{'computation':26s} | per-image rows d/bound > 1 (of {N}): cls patch p | worst d/bound cls patch p | mean 1-cos CLS | rms dlogit")
for name, m in d.items():
    r = {k: m[k] / bound[k] for k in bound}
    fails = {k: [items[i]["filename"] for i in np.nonzero(r[k] > 1)[0]] for k in r}
    rep["per_comp"][name] = {"n_fail": {k: len(v) for k, v in fails.items()}, "fails": fails,
                             "worst": {k: float(r[k].max()) for k in r}, "worst_image": {k: items[int(r[k].argmax())]["filename"] for k in r},
                             "cls_mean": float(m["cls"].mean()), "dlogit_rms": float(np.sqrt((m["dlogit"] ** 2).mean())),
                             "ratio_cls_median": float(np.median(m["cls"] / e["cls"]))}
    if name == "bf16":
        continue
    print(f"{name:26s} | {len(fails['cls']):3d} {len(fails['patch']):5d} {len(fails['p']):3d} | {r['cls'].max():5.2f} {r['patch'].max():5.2f} {r['p'].max():5.2f}"
          f" | {m['cls'].mean():.3e} (median ratio to bf16 {np.median(m['cls'] / e['cls']):.2f}) | {np.sqrt((m['dlogit']**2).mean()):.3e}")
for name in d:
    f = rep["per_comp"][name]["fails"]
    if any(f.values()) and name != "bf16":
        print(f"  {name}: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in f.items() if v))

# stage by stage on the two failing images and on the mean of all images
stages = list(cpu["stages"])
st = {"fp32": cpu["stages_fp32"], "bf16": cpu["stages_bf16"], "mirror": cpu["stages_mirror"], "mirror_res32": cpu["stages_mirror_res32"]}
for k in dev.files:
    if k.startswith("stages_") and "ln32" not in k:
        st[f"dev:{k[7:]}"] = dev[k]
lv_g = lnview(st["fp32"])
rep["stagewise"] = {}
names = [n for n in st if n != "fp32"]
for label, idx in (("NORMAL2-IM-0352-0001.jpeg", [i for i, it in enumerate(items) if it["filename"] == "NORMAL2-IM-0352-0001.jpeg"]),
                   ("person124_bacteria_592.jpeg", [i for i, it in enumerate(items) if it["filename"] == "person124_bacteria_592.jpeg"]),
                   ("mean over all", list(range(N)))):
    print(f"\nCLS 1-cos per stage, residual seen through the final LN (fp32 weights) -- {label}")
    print(f"{'stage':12s} " + " ".join(f"{n:>17s}" for n in names))
    tab = {}
    for si, s in enumerate(stages):
        vals = []
        for n in names:
            x = st[n][idx, si] if s != "final_norm" else st[n][idx, si]
            if s == "final_norm":
                v = np.mean(1 - cos(x, st["fp32"][idx, si]))
            else:
                v = np.mean(1 - cos(lnview(x), lv_g[idx, si]))
            vals.append(float(v))
        tab[s] = dict(zip(names, vals))
        print(f"{s:12s} " + " ".join(f"{v:17.3e}" for v in vals))
    rep["stagewise"][label] = tab

# per-block injected error on golden inputs (LN view), device shipped vs bf16 CPU
iso_c, iso_d = cpu["iso"], dev["iso"]
have = [i for i in range(N) if not np.isnan(iso_c[i, 0, 0, 0]) and not np.isnan(iso_d[i, 0, 0, 0])]
print(f"\nCLS error injected by each block fed the fp32 golden input, LN view, 1-cos (mean over {len(have)} images; then 0352)")
print(f"{'block':6s} {'bf16 CPU':>10s} {'accurate':>10s} {'fast':>10s} | {'0352 bf16':>10s} {'0352 acc':>10s}")
j52 = [i for i, it in enumerate(items) if it["filename"] == "NORMAL2-IM-0352-0001.jpeg"][0]
rep["iso"] = {}
for b in range(iso_c.shape[1]):
    gl = lnview(iso_c[have, b, 0])
    vb = 1 - cos(lnview(iso_c[have, b, 1]), gl)
    va = 1 - cos(lnview(iso_d[have, 0, b]), gl)
    vf = 1 - cos(lnview(iso_d[have, 1, b]), gl)
    g52 = lnview(iso_c[j52, b, 0])
    b52, a52 = 1 - cos(lnview(iso_c[j52, b, 1]), g52), 1 - cos(lnview(iso_d[j52, 0, b]), g52)
    rep["iso"][f"block{b:02d}"] = {"bf16": float(vb.mean()), "accurate": float(va.mean()), "fast": float(vf.mean()),
                                   "0352_bf16": float(b52), "0352_accurate": float(a52)}
    print(f"{b:6d} {vb.mean():10.3e} {va.mean():10.3e} {vf.mean():10.3e} | {b52:10.3e} {a52:10.3e}")

# channel 38
c38 = {n: comps[n][0][:, 38] for n in comps}
v38 = coef[38] / scale[38]
print(f"\nchannel 38: probe coef/scale {v38:+.2f} (median |coef/scale| {np.median(np.abs(coef / scale)):.3f}); fp32 CLS[38] range "
      f"{g_cls[:, 38].min():.5f}..{g_cls[:, 38].max():.5f}")
for n in ("bf16", "dev:accurate", "dev:fast", "dev:accurate+ln32", "dev:accurate+res32", "dev:accurate+res32+ln32", "mirror_ln32"):
    if n in c38:
        sh = (c38[n] - g_cls[:, 38]) * v38
        print(f"  {n:26s} logit shift from ch38: mean {sh.mean():+.4f} min {sh.min():+.4f} max {sh.max():+.4f}; distinct values "
              f"{len(np.unique(c38[n]))}")
shared = np.abs(sig(g_logit + (c38["bf16"] - g_cls[:, 38]) * v38) - sig(g_logit))
over = [(items[i]["filename"], float(shared[i]), float(bound["p"][i])) for i in np.nonzero(shared > bound["p"])[0]]
print(f"images where the bf16 ch38 shift alone exceeds the p bound: {len(over)} of {N}: {over}")
rep["ch38"] = {"v38": float(v38), "shared_only_over_bound": over}
json.dump(rep, open(out_p, "w"), indent=1)
print("wrote", out_p)
