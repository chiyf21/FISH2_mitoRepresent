"""Read out Image and optional Pair features from one nucleus at a time."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from em_mae import LocalMAE
from train_em import covariance, read_windows

WEIGHTS = Path(__file__).parent / "weights"


def load(module, name, device):
    state = torch.load(WEIGHTS / name, map_location="cpu", weights_only=True)
    module.load_state_dict(state, strict=True)
    return module.to(device).eval()


def load_heads(device):
    return load(nn.ModuleList([nn.Linear(d, 64, bias=False) for d in (384, 192)]),
                "pair.pt", device)


@torch.inference_mode()
def encode(model, folder, body, batch_size=32):
    """Preserve valid Z slots and weight populated surface groups equally."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = next(model.parameters()).device
    raw, valid, group, _, _ = read_windows(folder, [body])
    totals = torch.zeros(64, 192, device=device)
    depth = valid.sum(1)
    for d in np.unique(depth):
        idx = np.flatnonzero(depth == d)
        for start in range(0, len(idx), batch_size):
            ix = idx[start:start + batch_size]
            slots = np.nonzero(valid[ix])[1].reshape(len(ix), -1)
            planes = raw[ix[:, None], slots]
            features = model(torch.as_tensor(planes, device=device),
                             torch.as_tensor(slots, device=device))
            totals.index_add_(0, torch.as_tensor(group[ix], device=device), features)
    counts = torch.as_tensor(np.bincount(group, minlength=64), device=device)
    means = totals / counts[:, None].clamp_min(1)
    return means[counts > 0].mean(0), means, counts


@torch.inference_mode()
def pair_features(heads, point, image, counts):
    """Inputs have shapes (N,64,384), (N,64,192) and (N,64)."""
    if (counts.ndim != 2 or counts.shape[1] != 64 or point.shape != (*counts.shape, 384)
            or image.shape != (*counts.shape, 192)):
        raise ValueError("Expected 64 aligned groups per nucleus")
    valid = counts > 0
    p = heads[0](F.layer_norm(point, (384,)))
    e = heads[1](F.layer_norm(image, (192,)))
    pair = covariance(p, e, valid)
    pair[valid.sum(1) < 2] = torch.nan
    return pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path, help="Directory of <body_id>.npz files from windows.py")
    parser.add_argument("body", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--point-groups", type=Path, help="Aligned local Point features (.npz)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    model = load(LocalMAE(), "local_mae.pt", args.device)
    image, groups, counts = encode(model, args.windows, args.body, args.batch_size)
    result = dict(ids=np.array([args.body]), Image=image[None].cpu().numpy(),
                  windows_per_group=counts[None].cpu().numpy())
    if args.point_groups:
        with np.load(args.point_groups, allow_pickle=False) as src:
            if int(src["body_id"].item()) != args.body:
                raise ValueError("Point features belong to another nucleus")
            point = torch.as_tensor(src["point_groups"], dtype=torch.float32, device=args.device)
        if not torch.isfinite(point).all() or (counts > 0).sum() < 2:
            raise ValueError("Pair requires finite point features and at least two populated groups")
        heads = load_heads(args.device)
        pair = pair_features(heads, point[None], groups[None], counts[None])
        result["Pair"] = pair.cpu().numpy()
    with args.output.open("xb") as out:
        np.savez_compressed(out, **result)


if __name__ == "__main__":
    main()
