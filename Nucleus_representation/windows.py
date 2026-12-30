"""Extract V5 surface windows from per-nucleus, native ZYX EM arrays."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

SEED = 20261113
# Bit flags per slice. 0 means observed and usable.
OUTSIDE, BLACK, WHITE, TEAR = 1, 2, 4, 8


def groups(xyz, body):
    centers = np.empty(64, np.int32)
    next_idx = np.random.default_rng([SEED, body]).integers(len(xyz))
    nearest = np.full(len(xyz), np.inf)
    for g in range(64):
        centers[g] = next_idx
        d = np.square(xyz - xyz[next_idx]).sum(1)
        nearest = np.minimum(nearest, d)
        next_idx = nearest.argmax()
    d = cdist(xyz[centers], xyz, 'sqeuclidean')
    knn = d.argsort(axis=1, kind='stable')[:, :32].astype(np.int32)
    return centers, knn, d.argmin(0)


class Nucleus:
    def __init__(self, body, xyz, folder, masks, excluded_z):
        self.excluded_z = list(excluded_z)
        self.body, self.xyz = body, xyz
        self.path = folder / f'{body}.npz'
        with np.load(masks / f'{body % 100:02d}' / self.path.name) as m:
            offset = m['crop_offset_zyx']
            self.origin = m['roi_origin_zyx']
            self.shape = m['roi_shape_zyx']
            interp = m['interpolated_z'].astype(bool)
        # surface.py stores grid XYZ in nm, from mask[:, 2::4, 2::4].
        crop = np.rint(xyz[:, ::-1] / [30, 8, 8]).astype(np.int32) + [0, 2, 2]
        roi = crop + offset
        self.pos = roi + self.origin
        self.centers, self.knn, owner = groups(xyz, body)
        eligible = (~interp[crop[:, 0]] & (roi[:, 1:] >= 32).all(1)
                    & (roi[:, 1:] + 32 <= self.shape[1:]).all(1))
        self.candidates = [near[(owner[near] == g) & eligible[near]]
                           for g, near in enumerate(self.knn)]
        self.selected = [[] for _ in self.knn]
        self.windows = {}

    def extract(self, volume):
        if volume.dtype != np.uint8 or tuple(self.shape) != volume.shape:
            raise ValueError("Expected uint8 EM matching roi_shape_zyx")
        for g, candidates in enumerate(self.candidates):
            chosen = self.selected[g]
            while candidates.size and len(chosen) < 4:
                j = 0 if not chosen else cdist(
                    self.xyz[candidates], self.xyz[chosen], 'sqeuclidean').min(1).argmax()
                idx = candidates[j]
                candidates = np.delete(candidates, j)
                z, y, x = self.pos[idx] - self.origin
                z0 = z - 2
                lo, hi = max(0, z0), min(z + 3, self.shape[0])
                raw = np.zeros((5, 64, 64), np.uint8)
                reason = np.full(5, OUTSIDE, np.uint8)
                sl = slice(lo - z0, hi - z0)
                tile = volume[lo:hi, y-32:y+32, x-32:x+32]
                raw[sl] = tile
                reason[sl] = ((tile <= 1).mean((1, 2)) > .05) * BLACK
                reason[sl] |= (((tile >= 254).mean((1, 2)) > .05) * WHITE).astype(np.uint8)
                global_z = self.origin[0] + z0 + np.arange(5)
                reason[np.isin(global_z, self.excluded_z)] |= TEAR
                if not reason[2]:
                    chosen.append(idx)
                    self.windows[idx] = raw, reason
        if not self.windows:
            raise ValueError(f"No usable EM for {self.body}")
        self.save()

    def save(self):
        pairs = [(g, i) for g, chosen in enumerate(self.selected) for i in chosen]
        idx = np.asarray([i for _, i in pairs], dtype=np.int32)
        images = np.asarray([self.windows[i][0] for i in idx], dtype=np.uint8)
        reason = np.asarray([self.windows[i][1] for i in idx], dtype=np.uint8).reshape(-1, 5)
        tmp = self.path.with_suffix('.partial.npz')
        np.savez(tmp, body_id=self.body, center_idx=self.centers, knn_idx=self.knn,
                 point_idx=idx, group_id=np.asarray([g for g, _ in pairs], dtype=np.uint8),
                 global_zyx=self.pos[idx].astype(np.int32), em=images.reshape(-1, 5, 64, 64),
                 valid_z=reason == 0, reason=reason)
        tmp.replace(self.path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("masks", type=Path)
    parser.add_argument("points", type=Path)
    parser.add_argument("em", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--exclude", type=Path, help="CSV with body_id,global_z")
    args = parser.parse_args()
    exclude = {}
    if args.exclude:
        with args.exclude.open() as f:
            for row in csv.DictReader(f):
                exclude.setdefault(int(row["body_id"]), []).append(int(row["global_z"]))
    args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.points) as points:
        for body, xyz in zip(points["ids"], points["xyz"], strict=True):
            body = int(body)
            n = Nucleus(body, xyz, args.out, args.masks, exclude.get(body, []))
            volume = np.load(args.em / f"{body}.npy", mmap_mode="r")
            n.extract(volume)


if __name__ == "__main__":
    main()
