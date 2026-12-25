"""DIAGNOSTIC, CPU only (canonical env), not a gate and not a score. Per diagnosis image (diagset.py): the CLS row of
every stage of ref_fp32 and ref_bf16, and of a mirror of the device graph on the CPU (LayerScale folded, bf16
weights, bf16 matmul inputs, fp32 inside each op) with the residual stream in bf16 (as shipped) or fp32, and the final
LayerNorm with bf16 or fp32 weight / bias and output. Final patch 1 - mean cos for each. For the ISO images, the CLS
row each bf16 reference block returns when fed the fp32 golden input.
The fp32 golden final tokens of every image go to <out>.gold.npy (for the device job's patch metric).
usage: python cpu_diag.py <port_root> <out.npz> [iso_images]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kermany  # noqa: E402
from diagset import diagnosis_set, load_bytes  # noqa: E402
from tt_rad_dino.api import Probe, RadDino, prepare  # noqa: E402
from tt_rad_dino.reference.rad_dino import LN_EPS, NUM_HEADS, NUM_LAYERS, load_reference  # noqa: E402
from tt_rad_dino.tt.weights import block_tensors, embed_tables, im2col  # noqa: E402

torch.set_num_threads(8)
assert torch.backends.cpu.get_cpu_capability() == "AVX2"
STAGES = ["embeddings"] + [f"block{i:02d}" for i in range(NUM_LAYERS)] + ["final_norm"]
bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
same = lambda t: t  # noqa: E731


def mirror(blocks, embed_w, table, pixels, res32: bool, finals: dict):
    """CPU mirror of TtRadDino.forward. res32: the residual (embeddings, x + branch) is kept fp32, as
    ViTSpec(residual="float32"); LN outputs, branch outputs and matmul inputs are bf16 either way.
    Returns the CLS row of every stage before the final norm, and {final name: full final tokens}."""
    r = same if res32 else bf
    x = r(im2col(pixels)[0] @ embed_w)
    x = r(x + table)
    rows = [x[0]]
    for p in blocks:
        h = bf(F.layer_norm(x, (768,), p["norm1_w"], p["norm1_b"], LN_EPS))
        qkv = bf(h @ p["qkv_w"] + p["qkv_b"])
        n, d = qkv.shape[0], qkv.shape[1] // 3
        q, k, v = (t.reshape(n, NUM_HEADS, d // NUM_HEADS).transpose(0, 1) for t in qkv.split(d, dim=-1))
        att = torch.softmax((q @ k.transpose(-1, -2)) * (d // NUM_HEADS) ** -0.5, dim=-1)
        ctx = bf((att @ v).transpose(0, 1).reshape(n, d))
        x = r(x + bf(ctx @ p["proj_w"] + p["proj_b"]))
        h = bf(F.layer_norm(x, (768,), p["norm2_w"], p["norm2_b"], LN_EPS))
        h1 = bf(F.gelu(bf(h @ p["fc1_w"] + p["fc1_b"])))
        x = r(x + bf(h1 @ p["fc2_w"] + p["fc2_b"]))
        rows.append(x[0])
    out = {}
    for name, (w, b, rnd) in finals.items():
        y = F.layer_norm(x, (768,), w, b, LN_EPS)
        out[name] = bf(y) if rnd else y
    return torch.stack(rows), out


def cos(a, b):
    a, b = a.double(), b.double()
    return (a * b).sum(-1) / a.norm(dim=-1) / b.norm(dim=-1)


def main():
    out = Path(sys.argv[2])
    iso_n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    items = diagnosis_set(ROOT, kermany)
    path, _ = RadDino.resolve_weights()
    ref = load_reference(torch.float32, path)
    ref_bf = load_reference(torch.bfloat16, path)
    probe = Probe.load()
    blocks = [{k: bf(v) for k, v in block_tensors(b).items()} for b in ref.blocks]
    ew, tab = embed_tables(ref)
    nw, nb = ref.norm.weight.detach().float(), ref.norm.bias.detach().float()
    # (residual fp32?, table dtype, {final: (w, b, round output to bf16)}); the shipped graph is "mirror"
    configs = {
        "mirror": (False, bf(tab), {"mirror": (bf(nw), bf(nb), True), "mirror_ln32": (nw, nb, False)}),
        "mirror_res32": (True, tab, {"mirror_res32": (bf(nw), bf(nb), False), "mirror_res32_ln32": (nw, nb, False)}),
    }
    iso_set = {i for i, it in enumerate(items) if it["filename"] in ("NORMAL2-IM-0352-0001.jpeg", "person124_bacteria_592.jpeg")}
    iso_set |= set(range(iso_n))
    stage_rows = {k: [] for k in ("fp32", "bf16", "mirror", "mirror_res32")}
    final_cls = {k: [] for k in ("fp32", "bf16", "mirror", "mirror_ln32", "mirror_res32", "mirror_res32_ln32")}
    patch = {k: [] for k in final_cls if k != "fp32"}
    iso = np.full((len(items), NUM_LAYERS, 2, 768), np.nan, dtype=np.float32)  # [img, block, (gold, bf16 iso), ch]
    gold = np.lib.format.open_memmap(str(out) + ".gold.npy", mode="w+", dtype=np.float32, shape=(len(items), 1370, 768))
    t0 = time.time()
    with torch.inference_mode():
        for j, it in enumerate(items):
            px = prepare(load_bytes(ROOT, kermany, it)).pixels
            s32 = ref(px, capture=True).stages
            s16 = ref_bf(px.to(torch.bfloat16), capture=True).stages
            g = s32["final_norm"][0]
            gold[j] = g.numpy()
            stage_rows["fp32"].append(torch.stack([s32[s][0, 0] for s in STAGES]))
            stage_rows["bf16"].append(torch.stack([s16[s][0, 0].float() for s in STAGES]))
            final_cls["fp32"].append(g[0])
            final_cls["bf16"].append(s16["final_norm"][0, 0].float())
            patch["bf16"].append(float(1 - cos(s16["final_norm"][0, 1:].float(), g[1:]).mean()))
            for cname, (res32, table, finals) in configs.items():
                rows, fins = mirror(blocks, bf(ew), table, px, res32, finals)
                stage_rows[cname].append(torch.cat([rows, fins[cname][:1]]))
                for fname, y in fins.items():
                    final_cls[fname].append(y[0])
                    patch[fname].append(float(1 - cos(y[1:], g[1:]).mean()))
            if j in iso_set:
                for i in range(NUM_LAYERS):
                    xin = s32["embeddings" if i == 0 else f"block{i - 1:02d}"]
                    y = ref_bf.blocks[i](xin.to(torch.bfloat16), f"block{i:02d}", None)
                    iso[j, i, 0] = s32[f"block{i:02d}"][0, 0].numpy()
                    iso[j, i, 1] = y[0, 0].float().numpy()
            if j % 10 == 0:
                print(f"{j + 1}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    arr = {f"stages_{k}": torch.stack(v).numpy() for k, v in stage_rows.items()}
    arr |= {f"cls_{k}": torch.stack(v).numpy() for k, v in final_cls.items()}
    arr |= {f"logit_{k}": np.array([probe(c.numpy())["logit"] for c in v]) for k, v in final_cls.items()}
    arr |= {f"patch_{k}": np.array(v) for k, v in patch.items()}
    gold.flush()
    np.savez_compressed(out, **arr, ln_w=nw.numpy(), ln_b=nb.numpy(), iso=iso, stages=np.array(STAGES), items=np.array(json.dumps(items)))
    print("wrote", out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
