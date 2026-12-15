"""Per-stage device-vs-golden metrics: the one code path behind tests/test_pcc_device.py.

A case is (profile, sample, mode). Modes:
  chained    the device runs end to end from pixels; every stage is read back.
  isolated   each block gets the fp32 golden input of that block (localises a bad block).
  perturbed  NEGATIVE CONTROL: chained, with 5 % relative Gaussian noise on every matmul weight. Must fail the gates.
Results land in eval/sim/<profile>.<sample>.<mode>.json so the tables can be rebuilt without the simulator.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from tt_rad_dino.gates import passes
from tt_rad_dino.host.postprocess import cosine, pcc
from tt_rad_dino.reference.rad_dino import NUM_LAYERS

ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path(os.environ.get("RAD_DINO_STAGE_OUT", ROOT / "eval" / "sim"))
GATES = ROOT / "code" / "tt_rad_dino" / "tests" / "test_pcc_device.gates.json"
PERTURB = 0.05
STAGES = ["embeddings"] + [f"block{i:02d}{s}" for i in range(NUM_LAYERS) for s in (".attn", ".mlp", "")] + ["final_norm"]


def stage_metrics(golden: torch.Tensor, actual: torch.Tensor) -> dict:
    if golden.shape != actual.shape:
        raise ValueError(f"shape {tuple(actual.shape)} != golden {tuple(golden.shape)}")
    g, a = golden.double(), actual.double()
    err = a - g
    return {"pcc": pcc(g, a), "nrmse": float(err.pow(2).mean().sqrt() / g.std()), "max_abs": float(err.abs().max()),
            "golden_absmax": float(g.abs().max())}


def task_metrics(golden_final: torch.Tensor, final: torch.Tensor) -> dict:
    cls_cos = float(cosine(final[:, 0], golden_final[:, 0]).min())
    patch = cosine(final[:, 1:], golden_final[:, 1:])
    return {"cls_cosine": cls_cos, "patch_cosine_mean": float(patch.mean()), "patch_cosine_min": float(patch.min())}


def stage_gate(gates: dict, stage: str) -> dict | None:
    """Gate of one stage: embeddings, every block output, final_norm. Branches (.attn / .mlp) are reported only."""
    if stage.endswith((".attn", ".mlp")):
        return None
    return gates["embeddings" if stage == "embeddings" else "final_norm" if stage == "final_norm" else "block"]


def failures(result: dict, gates_all: dict) -> list[str]:
    gates = gates_all["stage_gates"][result["profile"]]
    out = []
    for stage, m in result["stages"].items():
        g = stage_gate(gates, stage)
        if g and not (passes(m["pcc"], g["pcc"], "min") and passes(m["nrmse"], g["nrmse"], "max")):
            out.append(f"{stage}: pcc {m['pcc']:.6f} (gate {g['pcc']}), nrmse {m['nrmse']:.5f} (gate {g['nrmse']})")
    if "task" in result:
        t, tg = result["task"], gates_all["task_gates"]
        if not passes(t["cls_cosine"], tg["cls_cosine_min"], "min"):
            out.append(f"cls_cosine {t['cls_cosine']:.6f} < {tg['cls_cosine_min']}")
        if not passes(t["patch_cosine_mean"], tg["patch_cosine_mean_min"], "min"):
            out.append(f"patch_cosine_mean {t['patch_cosine_mean']:.6f} < {tg['patch_cosine_mean_min']}")
    return out


def load_golden(sample: str) -> dict[str, torch.Tensor]:
    from tt_rad_dino import goldens

    return goldens.load(sample)


def run_case(device, ref, profile_name: str, sample: str, mode: str) -> dict:
    from tt_rad_dino.tt.model import TtRadDino, to_host
    from tt_rad_dino.tt.profiles import PROFILES

    g = load_golden(sample)
    t0 = time.perf_counter()
    model = TtRadDino(device, ref, PROFILES[profile_name], perturb=PERTURB if mode == "perturbed" else 0.0)
    upload_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    if mode in ("chained", "perturbed"):
        stages = model.forward(g["input"], capture=True)
    elif mode == "isolated":
        x = model.embed(g["input"])
        stages = {"embeddings": to_host(x)}
        for i in range(NUM_LAYERS):
            xi = model.upload_tokens(g["embeddings" if i == 0 else f"block{i - 1:02d}"])
            y = model.block(i, xi, stages)
            stages[f"block{i:02d}"] = to_host(y)
            print(f"  {profile_name}/{sample}/isolated block{i:02d} pcc {pcc(g[f'block{i:02d}'], stages[f'block{i:02d}']):.6f}", flush=True)
        stages["final_norm"] = to_host(model.final_norm(model.upload_tokens(g[f"block{NUM_LAYERS - 1:02d}"])))
    else:
        raise ValueError(mode)
    device_s = time.perf_counter() - t0
    result = {"profile": profile_name, "sample": sample, "mode": mode,
              "stages": {k: stage_metrics(g[k], stages[k]) for k in STAGES if k in stages},
              "task": task_metrics(g["final_norm"], stages["final_norm"]),
              "sim_wall_s": {"weights_upload": round(upload_s, 1), "forward_with_readbacks": round(device_s, 1)},
              "note": "sim wall times on ttsim, not hardware latency"}
    if mode != "isolated":
        try:
            from models.common.utility_functions import comp_pcc

            result["comp_pcc_final_norm"] = float(comp_pcc(g["final_norm"], stages["final_norm"], 0.0)[1])
        except ImportError:
            pass
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{profile_name}.{sample}.{mode}.json").write_text(json.dumps(result, indent=1) + "\n")
    torch.save(stages["final_norm"], RESULTS / f"{profile_name}.{sample}.{mode}.final_norm.pt")
    return result


def run_poison(device, ref, profile_name: str, sample: str) -> dict:
    """Block 0 on the golden input: clean, then with the 6 tile-pad rows of qkv set to 30 and to NaN.
    30 in K gives logits ~1e2, so an unmasked pad key would dominate its softmax row: the 1370 real rows must not
    change at all. NaN is the positive control that the poison reaches SDPA (masked logits still see NaN)."""
    from tt_rad_dino.tt.model import TtRadDino, to_host
    from tt_rad_dino.tt.profiles import PROFILES

    g = load_golden(sample)
    model = TtRadDino(device, ref, PROFILES[profile_name])
    clean = to_host(model.block(0, model.upload_tokens(g["embeddings"])))
    result = {"profile": profile_name, "sample": sample, "mode": "poison", "rows": clean.shape[1],
              "pcc_clean_vs_golden": pcc(g["block00"], clean)}
    for name, value in (("finite_30", 30.0), ("nan", float("nan"))):
        model.poison_pad = value
        out = to_host(model.block(0, model.upload_tokens(g["embeddings"])))
        result[name] = {"max_abs_diff_real_rows": float((clean - out).abs().nan_to_num(float("inf")).max()),
                        "nan_count": int(out.isnan().sum())}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{profile_name}.{sample}.poison.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
