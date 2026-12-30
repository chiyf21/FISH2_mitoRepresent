"""Sample fixed-scale surfaces from V5 cropped masks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion


def surface(body, masks):
    with np.load(masks / f"{body % 100:02d}" / f"{body}.npz") as f:
        mask = f["mask"][:, 2::4, 2::4].astype(bool)
    xyz = np.argwhere(mask & ~binary_erosion(mask))[:, ::-1]
    if len(xyz) < 2048:
        raise ValueError(f"Too few surface voxels for {body}")
    rng = np.random.default_rng(20261113 + int(body))
    idx = rng.choice(len(xyz), 2048, replace=False)
    return (xyz[idx] * [32, 32, 30]).astype(np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("masks", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    frame = pd.read_csv(args.manifest, dtype={"body_id": "int64", "keep_clean": "boolean"})
    ids = frame.loc[frame.keep_clean, "body_id"].sort_values().to_numpy()
    if not len(ids) or len(ids) != len(np.unique(ids)):
        raise ValueError("Expected nonempty, unique QC-passing IDs")
    args.folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        points = list(pool.map(partial(surface, masks=args.masks), ids))
    with (args.folder / "points.npz").open("xb") as f:
        np.savez_compressed(f, ids=ids, xyz=points)
