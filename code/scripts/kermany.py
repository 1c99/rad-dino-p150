"""Kermany pediatric chest X-ray (CC BY 4.0) from a pinned Hugging Face parquet mirror.

Source: Kermany, Zhang, Goldbaum (2018), Mendeley Data V2, doi:10.17632/rscbjbr9sj.2, mirrored as
hf-vision/chest-xray-pneumonia. Label 0 = NORMAL, 1 = PNEUMONIA. Images are read in place from the parquet
shards in the local data dir; nothing is re-encoded."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATASET_REPO = "hf-vision/chest-xray-pneumonia"
DATASET_REVISION = "c1a67c18df1a52ec332ffc00418f4eaa61a9f2bc"
DATA_DIR = Path(os.environ.get("RAD_DINO_DATA", Path.home() / ".cache" / "tt_rad_dino" / "data")) / "kermany"
SHARDS = {
    "train": [f"data/train-0000{i}-of-00007.parquet" for i in range(7)],
    "validation": ["data/validation-00000-of-00001.parquet"],
    "test": ["data/test-00000-of-00001.parquet"],
}
LABELS = ("NORMAL", "PNEUMONIA")


@dataclass(frozen=True)
class Record:
    split: str
    filename: str
    label: int
    data: bytes

    @property
    def patient(self) -> str:
        """Patient key: 'personN' for pneumonia files, the IM-XXXX study id for normal files."""
        m = re.match(r"(person\d+)_", self.filename) or re.search(r"(IM-\d+)", self.filename)
        return m.group(1) if m else self.filename

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


def shard_path(rel: str) -> Path:
    local = DATA_DIR / rel
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET_REPO, rel, repo_type="dataset", revision=DATASET_REVISION, local_dir=DATA_DIR))


@lru_cache(maxsize=None)
def load_split(split: str) -> tuple[Record, ...]:
    import pyarrow.parquet as pq

    out = []
    for rel in SHARDS[split]:
        for row in pq.read_table(shard_path(rel)).to_pylist():
            out.append(Record(split, row["image"]["path"], int(row["label"]), row["image"]["bytes"]))
    return tuple(out)


def by_filename(split: str) -> dict[str, Record]:
    return {r.filename: r for r in load_split(split)}
