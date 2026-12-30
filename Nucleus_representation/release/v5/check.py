"""Check a downloaded FISH2 V5 release using only NumPy and the standard library."""
import csv
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def check():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Check {name} and run git lfs pull if the NPZ is a pointer")
    with (ROOT / "nuclei.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    bodies = {int(r["body_id"]) for r in rows}
    if len(bodies) != len(rows):
        raise ValueError("Non-unique body IDs")
    with np.load(ROOT / "embeddings.npz", allow_pickle=False) as a:
        ids = a["ids"]
        if ids.dtype != np.int64 or ids.ndim != 1 or len(np.unique(ids)) != len(ids):
            raise ValueError("Invalid embedding IDs")
        for key, width in [("Image", 192), ("Point", 384), ("Pair", 64)]:
            x = a[key]
            if x.dtype != np.float32 or x.shape != (len(ids), width) or not np.isfinite(x).all():
                raise ValueError(f"Invalid {key} matrix")
    indexed = {}
    for r in rows:
        if r["status"] not in ("ok", "empty") or r["keep_clean"] not in ("True", "False"):
            raise ValueError("Unknown status")
        if r["keep_clean"] == "True":
            if r["status"] != "ok":
                raise ValueError("An empty segmentation cannot have an embedding")
            indexed[int(r["body_id"])] = int(r["embedding_row"])
        elif r["embedding_row"] != "":
            raise ValueError("Unexpected embedding index on a filtered row")
    if indexed != {int(b): i for i, b in enumerate(ids)}:
        raise ValueError("Manifest and embedding order do not agree")
    print(f"Verified {len(rows)} records and {len(ids)} embeddings")


if __name__ == "__main__":
    check()
