"""Single-GPU fixed-scale Point-MAE. Run from the repository root."""
import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "fusion50"
sys.path.insert(0, str(ROOT / "shared"))
import point_mae_adapter as adapter

SEED = 20261113


def build_model():
    cfg = SimpleNamespace(num_group=64, group_size=32, mask_ratio=.7,
                          trans_dim=384, encoder_dims=384, depth=12, heads=6,
                          decoder_depth=4, decoder_heads=6, drop_path=.1)
    return adapter.build_model(ROOT / "vendor/point_mae", cfg, torch.device("cuda"))


@torch.no_grad()
def extract(model, points):
    model.eval()
    with torch.random.fork_rng():
        torch.manual_seed(SEED)
        vectors = []
        for _ in range(4):
            batches = []
            for x in points.split(128):
                tokens, _ = model.MAE_encoder(*model.group_divider(x), noaug=True)
                batches.append(tokens.float().mean(1))
            vectors.append(torch.cat(batches))
    return torch.stack(vectors).mean(0).cpu().numpy()


def train(folder, epochs):
    adapter.seed_all(SEED)
    torch.set_num_threads(3)
    if (folder / "mae.pt").exists() or (folder / "mae.npz").exists():
        raise FileExistsError("Choose a new points directory for each training run")
    model = build_model()
    with np.load(folder / "points.npz") as data:
        ids = data["ids"]
        points = torch.tensor(data["xyz"], device="cuda", dtype=torch.float32)
    if points.shape != (len(ids), 2048, 3) or len(ids) != len(np.unique(ids)):
        raise ValueError("Expected one 2048 x 3 point array per unique nucleus")
    points -= points.mean(1, keepdim=True)
    points /= 10000.
    steps = math.ceil(len(points) / 128)
    opt = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.05, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, .0005, epochs=epochs, steps_per_epoch=steps, pct_start=.1, cycle_momentum=False)
    model.train()
    for epoch in range(epochs):
        losses = []
        for idx in torch.randperm(len(points), device="cuda").split(128):
            opt.zero_grad(set_to_none=True)
            rotations = Rotation.random(len(idx)).as_matrix()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = points[idx] @ torch.as_tensor(rotations, device="cuda", dtype=points.dtype)
                loss = model(x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            losses.append(loss.detach())
        print("mae", epoch + 1, float(torch.stack(losses).mean()), flush=True)
    z = extract(model, points)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite Point embeddings")
    torch.save(model.MAE_encoder.state_dict(), folder / "mae.pt")
    np.savez(folder / "mae.npz", ids=ids, z=z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive")
    train(args.folder, args.epochs)
