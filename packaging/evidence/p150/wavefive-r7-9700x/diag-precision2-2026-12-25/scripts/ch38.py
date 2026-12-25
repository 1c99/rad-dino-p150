"""DIAGNOSTIC, CPU only. Which bf16 step moves CLS channel 38 (the probe's largest |coef/scale|) by one bf16 step?
The final LayerNorm is recomputed with each of its three inputs (residual, weight / bias, output) in bf16 or fp32.
usage: python ch38.py <port_root> <image filename> [<image filename> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))
import kermany  # noqa: E402
from tt_rad_dino.api import RadDino, prepare  # noqa: E402
from tt_rad_dino.reference.rad_dino import LN_EPS, load_reference  # noqa: E402

torch.set_num_threads(8)
path, _ = RadDino.resolve_weights()
ref = load_reference(torch.float32, path)
ref_bf = load_reference(torch.bfloat16, path)
pr = json.loads((ROOT / "code/tt_rad_dino/probe/pneumonia_probe.json").read_text())
v = np.array(pr["coef"]) / np.array(pr["scale"])
w, b = ref.norm.weight.detach().float(), ref.norm.bias.detach().float()
bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
C = 38
print(f"final LN ch{C}: weight fp32 {w[C]:.6f} bf16 {bf(w)[C]:.6f} | bias fp32 {b[C]:.6f} bf16 {bf(b)[C]:.6f}"
      f" | probe mean {pr['mean'][C]:.6f} scale {pr['scale'][C]:.3e} coef {pr['coef'][C]:+.4f} v {v[C]:+.3f}")
print(f"probe scale: ch{C} rank from smallest {int((np.array(pr['scale']) < pr['scale'][C]).sum())}; median {np.median(pr['scale']):.3e}")
by = {**kermany.by_filename("test"), **kermany.by_filename("validation")}
with torch.inference_mode():
    for f in sys.argv[2:]:
        px = prepare(by[f].data).pixels
        s32 = ref(px, capture=True).stages
        s16 = ref_bf(px.to(torch.bfloat16), capture=True).stages
        x32, x16 = s32["block11"][0, 0], s16["block11"][0, 0].float()
        ln = lambda x, ww, bb: F.layer_norm(x, (768,), ww, bb, LN_EPS)  # noqa: E731
        xhat32 = ln(x32, None, None)
        rows = {
            "fp32 golden": s32["final_norm"][0, 0][C],
            "bf16 ref output": s16["final_norm"][0, 0].float()[C],
            "fp32 x, fp32 params, fp32 out": ln(x32, w, b)[C],
            "fp32 x, fp32 params, bf16 out": bf(ln(x32, w, b))[C],
            "fp32 x, bf16 params, fp32 out": ln(x32, bf(w), bf(b))[C],
            "fp32 x, bf16 params, bf16 out": bf(ln(x32, bf(w), bf(b)))[C],
            "bf16 x(ref), fp32 params, fp32 out": ln(x16, w, b)[C],
            "bf16 x(ref), bf16 params, fp32 out": ln(x16, bf(w), bf(b))[C],
        }
        print(f"\n{f}: block11 CLS ch{C} fp32 {x32[C]:+.5f} bf16 {x16[C]:+.5f}; xhat fp32 {xhat32[C]:+.5f}")
        for k, val in rows.items():
            dl = (float(val) - float(rows['fp32 golden'])) * v[C]
            print(f"  {k:36s} {float(val):+.6f}  -> ch{C} logit shift {dl:+.4f}")
