"""sha256 of CLS + patch tokens + probe logit of one tree on the 32 Kermany test images of the two pre-registered fresh
samples (already used), both profiles. An identity check between two trees, not a score. usage: image_hashes.py <tree> <out>"""
import hashlib, json, sys
from pathlib import Path

TREE, OUT, DEV = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3]).resolve()
sys.path[:0] = [str(TREE / "code"), str(TREE / "code" / "scripts")]
import kermany  # noqa: E402
import numpy as np  # noqa: E402
import tt_rad_dino  # noqa: E402
from tt_rad_dino import RadDino  # noqa: E402

assert Path(tt_rad_dino.__file__).resolve().is_relative_to(TREE)
images = [im for d in ("fresh-2026-12-25", "fresh2-2026-12-25")
          for im in json.loads((DEV / "eval" / "v2" / d / "sample.json").read_text())["images"]]
by = kermany.by_filename("test")
recs = [by[im["filename"]] for im in images]
assert len(recs) == 32 and all(r.sha256 == im["sha256"] for r, im in zip(recs, images))
out = {}
for profile in ("fast", "accurate"):
    with RadDino.from_pretrained(backend="tt", profile=profile, warmup=False) as m:
        for r in recs:
            o = m(r.data, return_patch_tokens=True)
            h = hashlib.sha256()
            for a in (o.cls, o.patch, np.float64(o.probe["logit"])):
                h.update(np.ascontiguousarray(a).tobytes())
            out[f"{profile}/{r.filename}"] = h.hexdigest()
OUT.write_text(json.dumps(out, indent=1) + "\n")
print(len(out), "hashes", OUT.name)
