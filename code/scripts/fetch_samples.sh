#!/usr/bin/env bash
# Download the Kermany chest X-ray test split (CC BY 4.0, 78 MB parquet) that the e2e gate and held-out cases of
# tests/test_e2e_device.py and code/scripts/eval.py read. It is public but too large to ship, so it is fetched at the
# pinned dataset revision and sha256-checked into ${RAD_DINO_DATA:-$HOME/.cache/tt_rad_dino/data}/kermany/data,
# the directory code/scripts/kermany.py reads. The shipped samples in code/tt_rad_dino/samples need no download.
set -euo pipefail
DEST="${RAD_DINO_DATA:-$HOME/.cache/tt_rad_dino/data}/kermany/data"
REPO="https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/resolve/c1a67c18df1a52ec332ffc00418f4eaa61a9f2bc"
mkdir -p "$DEST"

sha256() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

fetch() {  # fetch <path in the dataset repo> <sha256>
  local rel="$1" sum="$2" name
  name="$(basename "$rel")"
  if [ -f "$DEST/$name" ] && [ "$(sha256 "$DEST/$name")" = "$sum" ]; then
    echo "ok      $name"; return
  fi
  curl -fL --retry 3 -o "$DEST/$name.part" "$REPO/$rel"
  [ "$(sha256 "$DEST/$name.part")" = "$sum" ] || { echo "sha256 mismatch: $name" >&2; rm -f "$DEST/$name.part"; exit 1; }
  mv "$DEST/$name.part" "$DEST/$name"; echo "fetched $name"
}

fetch data/test-00000-of-00001.parquet 56c173b527abda58ca851a3ecfc094174b5ac9a0181204bcab4f66e999c65cfc

echo "samples in $DEST"
