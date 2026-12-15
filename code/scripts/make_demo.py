#!/usr/bin/env python3
"""Render media/ from the shipped samples through the Python API, and write media/ATTRIBUTION.md.

    python code/scripts/make_demo.py --backend cpu_fp32            # any machine
    python code/scripts/make_demo.py --backend tt --profile fast   # needs ttnn and a device

Each image shows the 518 x 518 crop the encoder sees, the first three principal components of its 37 x 37 patch
tokens as RGB, and the cosine similarity of every patch token to the CLS embedding. Pillow and numpy only.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "code" / "tt_rad_dino" / "samples"
MEDIA = REPO / "media"
NAMES = ("cxr_normal", "cxr_pneumonia")
SAMPLE_SRC = {"cxr_normal": "Kermany pediatric chest X-ray, validation split, `NORMAL2-IM-1437-0001.jpeg`",
              "cxr_pneumonia": "Kermany pediatric chest X-ray, validation split, `person1946_bacteria_4874.jpeg`"}


def crop_view(pixels: np.ndarray) -> Image.Image:
    from tt_rad_dino.host.preprocess import MEAN, STD

    rgb = np.clip((pixels.transpose(1, 2, 0) * STD + MEAN) * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb)


def pca_view(patch: np.ndarray, size: int) -> Image.Image:
    x = patch - patch.mean(0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    p = x @ vt[:3].T
    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
    p = np.clip((p - lo) / (hi - lo), 0, 1)
    return Image.fromarray((p.reshape(37, 37, 3) * 255).astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST)


def sim_view(cls: np.ndarray, patch: np.ndarray, size: int) -> Image.Image:
    s = patch @ cls / np.linalg.norm(patch, axis=1) / np.linalg.norm(cls)
    s = np.clip((s - s.min()) / (s.max() - s.min()), 0, 1).reshape(37, 37)
    heat = np.stack([s, 0.25 + 0.5 * s * (1 - s) * 4 * 0.5, 1 - s], -1)
    return Image.fromarray((heat * 255).astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST)


def render(name: str, model, label: str) -> tuple[Path, Image.Image]:
    from tt_rad_dino.host.preprocess import preprocess

    path = SAMPLES / f"{name}.jpeg"
    out = model(path, return_patch_tokens=True)
    size, pad, foot = 518, 8, 64
    canvas = Image.new("RGB", (3 * size + 4 * pad, size + 2 * pad + foot), "white")
    for i, im in enumerate((crop_view(preprocess(path)), pca_view(out.patch, size), sim_view(out.cls, out.patch, size))):
        canvas.paste(im, (pad + i * (size + pad), pad))
    d = ImageDraw.Draw(canvas)
    y = size + 2 * pad
    d.text((pad, y), f"RAD-DINO ({label}), {path.name}: input crop 518 x 518 | patch-token PCA (3 components as RGB) | "
                     f"patch-token cosine to CLS (blue low, red high)", fill="black")
    d.text((pad, y + 18), f"pneumonia probe p = {out.probe['p_pneumonia']:.3f} (a linear probe on the CLS embedding; "
                          f"research use only, not for diagnosis)", fill="black")
    d.text((pad, y + 36), "Image: Kermany et al. 2018, CC BY 4.0, doi:10.17632/rscbjbr9sj.2", fill="black")
    dest = MEDIA / f"rad_dino_{name}_{model.backend}{'_' + model.profile if model.backend == 'tt' else ''}.png"
    canvas.save(dest, optimize=True)
    return dest, canvas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="cpu_fp32", choices=("tt", "cpu_fp32"))
    ap.add_argument("--profile", default=None)
    a = ap.parse_args()
    from tt_rad_dino import RadDino

    MEDIA.mkdir(exist_ok=True)
    sim = a.backend == "tt" and bool(os.environ.get("TT_METAL_SIMULATOR"))
    with RadDino.from_pretrained(backend=a.backend, profile=a.profile, warmup=False) as m:
        label = "fp32 CPU reference" if a.backend == "cpu_fp32" else f"tt backend, {m.profile} profile" + (", ttsim" if sim else "")
        rows = []
        for name in NAMES:
            dest, im = render(name, m, label)
            rows.append(f"| `{dest.name}` | {SAMPLE_SRC[name]} (the shipped sample `code/tt_rad_dino/samples/{name}.jpeg`) "
                        f"| CC BY 4.0 | resized and centre-cropped to 518 x 518 as the encoder sees it; patch-token PCA and "
                        f"CLS-similarity maps of this package's output added beside it | {dest.stat().st_size // 1024} kB, "
                        f"{im.width}x{im.height} | {a.backend}, {'profile ' + m.profile if a.backend == 'tt' else 'no profile'}, "
                        f"{'ttsim simulator' if sim else 'no simulator'} |")
    (MEDIA / "ATTRIBUTION.md").write_text(f"""# media/: sources and licences

Renders of this package's output on the shipped samples, written by `code/scripts/make_demo.py --backend {a.backend}` on {time.strftime('%Y-%m-%d', time.gmtime())}. No raw dataset file other than the two shipped samples is used.

| file | source | licence | changes | size | backend, profile, simulator |
|---|---|---|---|---|---|
""" + "\n".join(rows) + """

Image source: Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018), "Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification", Mendeley Data, V2, doi:[10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via the Hugging Face mirror `hf-vision/chest-xray-pneumonia@c1a67c18df1a52ec332ffc00418f4eaa61a9f2bc`. The renders are released under CC BY 4.0 with the same attribution.

Research use only. These images are not for diagnosis.
""")
    print("wrote", ", ".join(r.split("`")[1] for r in rows))


if __name__ == "__main__":
    main()
