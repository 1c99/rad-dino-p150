"""Per-stage PCC of a candidate encoder against the fp32 goldens, in two modes, plus negative controls.

  chained   the candidate runs end to end; error accumulates as it will on device.
  isolated  each block is fed the fp32 golden input of that block (what a per-block TT unit test does).

Candidates: cpu_bf16 (the precision-risk signal), and three negative controls that a gate must reject:
  tanh_gelu   fp32 with GELU tanh approximation (a plausible ttnn.gelu variant mix-up)
  pad_leak    fp32 with 6 unmasked zero pad tokens appended (1370 -> 1376 without the SDPA key mask)
  wrong_image another golden sample's stages (wiring / buffer mix-up)

Writes eval/stage_pcc.json. Gates (STAGE_GATES) are the porting-plan targets; the script reports pass/fail.

    python code/scripts/stage_pcc.py
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from tt_rad_dino._vendor.tt_med_common.metrics import pcc
from tt_rad_dino.reference import rad_dino
from tt_rad_dino.reference.rad_dino import NUM_LAYERS, load_reference

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval" / "stage_pcc.json"
PAD = 6


def gate(stage: str) -> float | None:
    if stage in ("patch_embed", "embeddings"):
        return 0.9999
    if stage.endswith((".attn", ".mlp")):
        return None
    return 0.999


def run_chained(model, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
    with torch.inference_mode():
        return {k: v.float() for k, v in model(pixels, capture=True).stages.items()}


def run_isolated(model, golden: dict[str, torch.Tensor], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        out.update({k: v.float() for k, v in model(golden["input"].to(dtype), capture=True).stages.items()
                    if k in ("patch_embed", "embeddings")})
        prev = "embeddings"
        for i, block in enumerate(model.blocks):
            stages: dict[str, torch.Tensor] = {}
            block(golden[prev].to(dtype), f"block{i:02d}", stages)
            out.update({k: v.float() for k, v in stages.items()})
            prev = f"block{i:02d}"
        out["final_norm"] = model.norm(golden[prev].to(dtype)).float()
    return out


def run_pad_leak(model, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
    with torch.inference_mode():
        base = model(pixels, capture=True).stages
        x = torch.cat([base["embeddings"], torch.zeros(1, PAD, base["embeddings"].shape[-1])], dim=1)
        out = {"patch_embed": base["patch_embed"], "embeddings": base["embeddings"]}
        for i, block in enumerate(model.blocks):
            stages: dict[str, torch.Tensor] = {}
            x = block(x, f"block{i:02d}", stages)
            out.update({k: v[:, :-PAD] for k, v in stages.items()})
        out["final_norm"] = model.norm(x)[:, :-PAD]
    return out


def score(golden: dict[str, torch.Tensor], cand: dict[str, torch.Tensor]) -> dict[str, float]:
    return {k: pcc(golden[k], cand[k]) for k in golden if k != "input" and k in cand}


def main() -> None:
    torch.set_num_threads(12)
    from tt_rad_dino.goldens import MANIFEST, tensor_dir

    manifest = json.loads(MANIFEST.read_text())
    goldens = {s["name"]: load_file(str(tensor_dir() / s["file"])) for s in manifest["samples"]}
    names = list(goldens)
    fp32, bf16 = load_reference(torch.float32), load_reference(torch.bfloat16)
    exact_gelu = F.gelu

    results: dict[str, dict[str, dict[str, float]]] = {}
    for idx, (name, g) in enumerate(goldens.items()):
        print("sample", name, flush=True)
        cands = {
            "cpu_bf16.chained": lambda: run_chained(bf16, g["input"].bfloat16()),
            "cpu_bf16.isolated": lambda: run_isolated(bf16, g, torch.bfloat16),
            "control.tanh_gelu": None,
            "control.pad_leak": lambda: run_pad_leak(fp32, g["input"]),
            "control.wrong_image": lambda: goldens[names[(idx + 1) % len(names)]],
        }
        for cand_name, fn in cands.items():
            if cand_name == "control.tanh_gelu":
                with mock.patch.object(rad_dino.F, "gelu", lambda x: exact_gelu(x, approximate="tanh")):
                    stages = run_chained(fp32, g["input"])
            else:
                stages = fn()
            results.setdefault(cand_name, {})[name] = score(g, stages)

    order = ["patch_embed", "embeddings"] + [f"block{i:02d}{s}" for i in range(NUM_LAYERS) for s in (".attn", ".mlp", "")] + ["final_norm"]
    summary = {}
    for cand_name, per_sample in results.items():
        rows = {}
        for stage in order:
            vals = [per_sample[s][stage] for s in per_sample if stage in per_sample[s]]
            g = gate(stage)
            rows[stage] = {"min": min(vals), "mean": sum(vals) / len(vals), "gate": g,
                           "pass": None if g is None else min(vals) >= g}
        gated = [r for r in rows.values() if r["gate"] is not None]
        summary[cand_name] = {"stages": rows, "all_gates_pass": all(r["pass"] for r in gated),
                              "worst_gated": min(gated, key=lambda r: r["min"] - r["gate"])}
        worst = min((s for s in rows if rows[s]["gate"] is not None), key=lambda s: rows[s]["min"])
        print(f"{cand_name:22s} all_gates_pass={summary[cand_name]['all_gates_pass']}  "
              f"block05={rows['block05']['min']:.6f} block11={rows['block11']['min']:.6f} "
              f"final_norm={rows['final_norm']['min']:.6f}  worst={worst} {rows[worst]['min']:.6f}")
    OUT.write_text(json.dumps({"goldens": "code/tt_rad_dino/tests/goldens/manifest.json", "samples": names,
                               "pcc": "Pearson on flattened tensors, float64", "results": summary}, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
