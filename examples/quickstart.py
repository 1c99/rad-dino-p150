#!/usr/bin/env python3
"""Quickstart: the model card's Python snippet on the shipped sample.

    pip install -e .                       # once, from the repo root; the tt backend also needs ttnn (tt-metal)
    python examples/quickstart.py [image] [--backend tt|cpu_fp32] [--profile fast|accurate] [--out-dir examples/output]

Writes <out-dir>/quickstart.json, the same JSON as POST /predict without the server's decode time. The default input
is the shipped sample code/tt_rad_dino/samples/cxr_normal.jpeg (Kermany, CC BY 4.0), found relative to this file;
an input given on the command line is relative to the current directory. `--backend cpu_fp32` runs the fp32 CPU
reference on any machine. `--no-warmup` skips the warm-up call that from_pretrained makes on the sample.
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("image", nargs="?", default=str(REPO / "code" / "tt_rad_dino" / "samples" / "cxr_normal.jpeg"))
ap.add_argument("--backend", default=None, help="tt (default, or RAD_DINO_BACKEND) or cpu_fp32")
ap.add_argument("--profile", default=None, help="fast (default, or RAD_DINO_PROFILE) or accurate")
ap.add_argument("--device-id", type=int, default=0)
ap.add_argument("--no-warmup", action="store_true")
ap.add_argument("--out-dir", default=str(REPO / "examples" / "output"))
args = ap.parse_args()
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

# --- the model card snippet --------------------------------------------------------------------------------------
from tt_rad_dino import RadDino

with RadDino.from_pretrained(device_id=args.device_id, backend=args.backend, profile=args.profile,
                             warmup=False if args.no_warmup else None) as model:   # weights, device, warm-up
    out = model(args.image)                  # path, file bytes, PIL image or uint8 array
    info = model.info
print(out.to_dict()["cls"][:4], out.probe)
# ------------------------------------------------------------------------------------------------------------------

(out_dir / "quickstart.json").write_text(json.dumps({**out.to_dict(), "info": info}, indent=1) + "\n")
print(f"backend={out.backend} profile={out.profile} cls_norm={out.to_dict()['cls_norm']:.4f} "
      f"p_pneumonia={out.probe['p_pneumonia']:.4f} -> {out_dir / 'quickstart.json'}")
