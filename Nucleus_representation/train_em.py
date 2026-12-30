"""Fit the local EM MAE and the two paired projections."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from em_mae import (ROOT, SEED, fit_mae, image_groups, optimizer,
                    read_windows, update)



@torch.no_grad()
def point_groups(xyz, centers, knn, point_dir):
    sys.path.insert(0, str(ROOT / 'shared'))
    import point_mae_adapter as adapter
    adapter.install_optional_extension_stubs()
    sys.path.insert(0, str(ROOT / 'vendor/point_mae'))
    from models.Point_MAE import Encoder

    state = torch.load(point_dir / 'mae.pt', weights_only=True, map_location='cpu')
    model = Encoder(384)
    model.load_state_dict({k.removeprefix('encoder.'): v for k, v in state.items()
                           if k.startswith('encoder.')})
    model.cuda().eval()
    features = []
    for i in range(0, len(xyz), 128):
        sl = slice(i, i + 128)
        rows = np.arange(len(xyz[sl]))
        c = xyz[sl][rows[:, None], centers[sl]]
        pts = xyz[sl][rows[:, None, None], knn[sl]]
        offsets = (pts - c[:, :, None]) / 10000.
        features.append(model(torch.from_numpy(offsets).cuda()))
    return torch.cat(features)


def group_features(folder, out, ids, xyz, point_dir, epochs):
    path = out / 'group_features.pt'
    if path.exists():
        return torch.load(path, weights_only=True, map_location='cuda')
    raw, valid, group, centers, knn = read_windows(folder, ids)
    model = fit_mae(raw, valid, out, epochs)
    print('reading local features', flush=True)
    image, counts = image_groups(model, raw, valid, group, len(ids))
    point = point_groups(xyz, centers, knn, point_dir)
    torch.save((point, image, counts), out / 'groups.tmp')
    (out / 'groups.tmp').replace(path)
    return point, image, counts


def view_masks(valid):
    rank = torch.rand(valid.shape, device=valid.device).masked_fill(~valid, 2.).argsort(1).argsort(1)
    first = rank < valid.sum(1, keepdim=True) // 2
    return first, valid & ~first


def covariance(p, e, valid):
    w = valid.unsqueeze(-1)
    n = w.sum(1, keepdim=True)
    p = p - (p*w).sum(1, keepdim=True) / n.clamp_min(1)
    e = e - (e*w).sum(1, keepdim=True) / n.clamp_min(1)
    return (p*e*w).sum(1) / (n[:, 0] - 1).clamp_min(1)


def regularizers(x):
    x = x - x.mean(0)
    cov = x.T @ x / (len(x)-1)
    var = F.relu(1 - (cov.diag() + 1e-4).sqrt()).mean()
    off = (cov - cov.diag().diag()).square().sum() / x.size(1)
    return var, off


def fit_pair(point, image, valid, out, epochs):
    torch.manual_seed(SEED)
    p = F.layer_norm(point, (384,))
    e = F.layer_norm(image, (192,))
    heads = nn.ModuleList([nn.Linear(384, 64, bias=False),
                           nn.Linear(192, 64, bias=False)]).cuda()
    eligible = (valid.sum(1) >= 4).nonzero().flatten()
    if len(eligible) < 2:
        raise ValueError("Pair training needs two nuclei with at least four valid groups each")
    print('pair training nuclei', len(eligible), flush=True)
    steps = len(eligible)//128 + int(len(eligible) % 128 > 1)
    opt, sched = optimizer(heads, steps, epochs, min(5, epochs-1), 1e-4)
    path = out / 'pair.pt'
    start = 1
    if path.exists():
        state = torch.load(path, weights_only=True, map_location='cpu')
        heads.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['schedule'])
        start = state['epoch'] + 1
    for epoch in range(start, epochs+1):
        torch.manual_seed(SEED + epoch)
        order = eligible[torch.randperm(len(eligible), device=p.device)]
        total = torch.zeros((), device=p.device)
        for j in range(steps):
            idx = order[j*128:None if j == steps-1 else (j+1)*128]
            a, b = heads[0](p[idx]), heads[1](e[idx])
            x, y = [covariance(a, b, mask) for mask in view_masks(valid[idx])]
            vx, cx = regularizers(x)
            vy, cy = regularizers(y)
            loss = 25*F.mse_loss(x, y) + 12.5*(vx + vy) + cx + cy
            update(loss, heads, opt, sched)
            total += loss.detach() * len(idx)
        print('pair', epoch, 'mean loss', (total / len(eligible)).item(), flush=True)
        torch.save(dict(epoch=epoch, model=heads.state_dict(), opt=opt.state_dict(),
                        schedule=sched.state_dict(), seed=SEED), out / 'pair.tmp')
        (out / 'pair.tmp').replace(path)
    with torch.no_grad():
        return covariance(heads[0](p), heads[1](e), valid)


def run(point_dir, folder, out, epochs, pair_epochs):
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    with np.load(point_dir / 'points.npz') as data:
        ids, xyz = data['ids'], data['xyz']
    with np.load(point_dir / 'mae.npz') as saved:
        rows = {b: i for i, b in enumerate(saved['ids'])}
        if len(rows) != len(ids) or len(rows) != len(saved['ids']) or set(rows) != set(ids):
            raise ValueError("Point and surface IDs must match one to one")
        point = saved['z'][[rows[b] for b in ids]]
    if point.shape != (len(ids), 384) or not np.isfinite(point).all():
        raise ValueError("Expected a finite 384D Point feature per nucleus")
    # Reject accidental checkpoint reuse across input sets or schedules.
    windows = hashlib.sha256()
    for body in ids:
        stat = (folder / f"{body}.npz").stat()
        windows.update(f"{body},{stat.st_size},{stat.st_mtime_ns}\n".encode())
    key = dict(points=hashlib.sha256(xyz.tobytes() + ids.tobytes()).hexdigest(),
               embeddings=hashlib.sha256(point.tobytes()).hexdigest(),
               weights=hashlib.sha256((point_dir / 'mae.pt').read_bytes()).hexdigest(),
               windows=windows.hexdigest(), epochs=epochs, pair_epochs=pair_epochs)
    config = out / 'inputs.json'
    if config.exists():
        if json.loads(config.read_text()) != key:
            raise ValueError("Different training inputs or schedule, use a fresh output directory")
    elif any(out.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    else:
        config.write_text(json.dumps(key, indent=2))
    p, e, counts = group_features(folder, out, ids, xyz, point_dir, epochs)
    valid = counts > 0
    n = valid.sum(1)
    image = (e * valid[:, :, None]).sum(1) / n[:, None].clamp_min(1)
    image[n == 0] = torch.nan
    pair = fit_pair(p, e, valid, out, pair_epochs)
    pair[n < 2] = torch.nan
    image, pair, n = image.cpu().numpy(), pair.cpu().numpy(), n.cpu().numpy()
    overall = np.concatenate((point, image, pair), axis=1)
    np.savez(out / 'representations.tmp.npz', ids=ids, Point=point, Image=image,
             Pair=pair, Overall=overall, windows_per_group=counts.cpu().numpy(),
             groups=n, has_image=n >= 1, has_overall=n >= 2, pair_train=n >= 4)
    (out / 'representations.tmp.npz').replace(out / 'representations.npz')
    print('exported', len(ids), 'rows, complete', int((n >= 2).sum()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('point_dir', type=Path)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--pair-epochs', type=int, default=60)
    parser.add_argument('windows', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.pair_epochs) < 1:
        parser.error("Epochs must be positive")
    run(args.point_dir, args.windows, args.out, args.epochs, args.pair_epochs)
