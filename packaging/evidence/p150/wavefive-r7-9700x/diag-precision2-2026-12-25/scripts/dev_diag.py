"""DIAGNOSTIC on the p150a, not a gate and not a score. Run under flock -n ~/.p150.lock.

Per diagnosis image (diagset.py) and device variant: the CLS row of every stage (chained), the final patch 1 - mean
cos against the fp32 golden of cpu_diag.py. Variants: the fix branch's `accurate` and `fast`, each also with
(a) the final LayerNorm on an fp32 copy of the residual with fp32 weight / bias (fp32 output), (b) the residual
stream in fp32 (ViTSpec residual="float32", fp32 position table; the final LN then returns fp32 with bf16 weight /
bias), (c) both. For the ISO images, the CLS row each shipped device block returns when fed the fp32 golden input. A
reproduction check compares the shipped variants' final outputs with the cached outputs of the 2026-12-24 scored run.
usage: python dev_diag.py <port_root> <out.npz> <gold.npy> <cache_dir_of_scored_run> [iso_images]
"""
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kermany  # noqa: E402
import ttnn  # noqa: E402
from diagset import diagnosis_set, load_bytes  # noqa: E402
from tt_rad_dino._vendor.tt_med_common.vit import ViTBlock, to_host  # noqa: E402
from tt_rad_dino.api import RadDino, prepare  # noqa: E402
from tt_rad_dino.reference.rad_dino import NUM_LAYERS, load_reference  # noqa: E402
from tt_rad_dino.tt.device import open_p150, resolve_dispatch  # noqa: E402
from tt_rad_dino.tt.model import SPEC, TtRadDino  # noqa: E402
from tt_rad_dino.tt.profiles import PROFILES  # noqa: E402
from tt_rad_dino.tt.weights import embed_tables  # noqa: E402

torch.set_num_threads(8)
STAGES = ["embeddings"] + [f"block{i:02d}" for i in range(NUM_LAYERS)] + ["final_norm"]
# name: (profile, residual fp32, final LN fp32 weight / bias)
VARIANTS = {f"{p}{tag}": (p, r, ln) for p in ("accurate", "fast")
            for tag, r, ln in (("", False, False), ("+ln32", False, True), ("+res32", True, False), ("+res32+ln32", True, True))}


def cos(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def build(device, ref, prof: str, res32: bool):
    m = TtRadDino(device, ref, PROFILES[prof])
    if res32:
        m.vit = ViTBlock(device, dataclasses.replace(SPEC, residual="float32"), PROFILES[prof])
        ttnn.deallocate(m.embed_table)
        _, table = embed_tables(ref)
        m.embed_table = ttnn.from_torch(table[None].float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    return m


def forward(m, px, ln32, w32, b32):
    x = m.embed(px)
    rows = [to_host(x)[0, 0]]
    for i in range(NUM_LAYERS):
        y = m.block(i, x)
        ttnn.deallocate(x)
        x = y
        rows.append(to_host(x)[0, 0])
    if ln32:
        x32 = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
        y = ttnn.layer_norm(x32, weight=w32, bias=b32, epsilon=m.vit.spec.ln_eps, compute_kernel_config=m.vit.ln)
        if x32 is not x:
            ttnn.deallocate(x32)
    else:
        y = m.final_norm(x)
    ttnn.deallocate(x)
    dt = str(y.dtype)
    fin = to_host(y)[0]
    ttnn.deallocate(y)
    rows.append(fin[0])
    return torch.stack(rows).numpy(), fin.numpy(), dt


def main():
    out, gold_p, cache = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    iso_n = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    items = diagnosis_set(ROOT, kermany)
    gold = np.load(gold_p, mmap_mode="r")
    assert gold.shape[0] == len(items)
    path, _ = RadDino.resolve_weights()
    ref = load_reference(torch.float32, path)
    pxs = [prepare(load_bytes(ROOT, kermany, it)).pixels for it in items]
    iso_set = sorted({i for i, it in enumerate(items) if it["filename"] in ("NORMAL2-IM-0352-0001.jpeg", "person124_bacteria_592.jpeg")}
                     | set(range(iso_n)))
    from safetensors.numpy import load_file
    pre = [it["filename"] for it in items if it["set"] == "PREREG16"]
    cached = {t: load_file(str(cache / f"device.{t}.safetensors")) for t in ("fast", "accurate")}
    res, meta = {}, {"items": items, "iso": iso_set, "dtypes": {}, "repro": {}, "time_s": {}, "errors": {}}
    with open_p150(0, resolve_dispatch()) as device:
        w32 = ttnn.from_torch(ref.norm.weight.detach().float()[None], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        b32 = ttnn.from_torch(ref.norm.bias.detach().float()[None], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        models = {}
        for vname, (prof, res32, ln32) in VARIANTS.items():
            t0 = time.time()
            try:
                m = models.setdefault((prof, res32), build(device, ref, prof, res32))
                rows, patch1m = [], []
                for j, px in enumerate(pxs):
                    r, fin, dt = forward(m, px, ln32, w32, b32)
                    rows.append(r)
                    patch1m.append(float(1 - cos(fin[1:], gold[j, 1:]).mean()))
                    if vname == prof and items[j]["filename"] in pre:
                        k = pre.index(items[j]["filename"])
                        meta["repro"].setdefault(vname, []).append(
                            {"image": items[j]["filename"], "cls_equal": bool(np.array_equal(cached[prof]["cls"][k], fin[0])),
                             "patch_equal": bool(np.array_equal(cached[prof]["patch"][k], fin[1:]))})
            except Exception as ex:  # noqa: BLE001
                meta["errors"][vname] = repr(ex)
                print(f"{vname}: FAILED {ex!r}", flush=True)
                continue
            meta["dtypes"][vname] = dt
            res[f"stages_{vname}"] = np.stack(rows).astype(np.float32)
            res[f"patch_{vname}"] = np.array(patch1m)
            meta["time_s"][vname] = round(time.time() - t0, 1)
            c = 1 - cos(res[f"stages_{vname}"][:, -1], gold[:, 0])
            print(f"{vname:22s} {len(rows)} images {time.time() - t0:.0f}s out {dt} | CLS 1-cos mean {c.mean():.3e} max {c.max():.3e}"
                  f" | patch mean {np.mean(patch1m):.3e}", flush=True)
        iso = np.full((len(items), 2, NUM_LAYERS, 768), np.nan, dtype=np.float32)  # [img, (accurate, fast), block, ch]
        with torch.inference_mode():
            for j in iso_set:
                st = ref(pxs[j], capture=True).stages
                for pi, p in enumerate(("accurate", "fast")):
                    m = models[(p, False)]
                    for i in range(NUM_LAYERS):
                        xi = m.upload_tokens(st["embeddings" if i == 0 else f"block{i - 1:02d}"])
                        y = m.block(i, xi)
                        ttnn.deallocate(xi)
                        iso[j, pi, i] = to_host(y)[0, 0].numpy()
                        ttnn.deallocate(y)
        print("iso done", flush=True)
    for vname, rr in meta["repro"].items():
        print(f"repro {vname}: {sum(r['cls_equal'] for r in rr)}/{len(rr)} CLS equal, {sum(r['patch_equal'] for r in rr)}/{len(rr)} patch equal")
    np.savez_compressed(out, **res, iso=iso, stages=np.array(STAGES), meta=np.array(json.dumps(meta)))
    print("wrote", out)


if __name__ == "__main__":
    main()
