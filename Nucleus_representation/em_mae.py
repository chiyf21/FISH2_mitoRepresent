"""Local V5 window MAE. Batches share depth, not necessarily the same Z slots."""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1] / 'fusion50'
sys.path.insert(0, str(ROOT / 'image/mae3d/util'))
from pos_embed import get_3d_sincos_pos_embed

SEED = 20261113


def transformer(width, heads, depth):
    return nn.Sequential(*[
        nn.TransformerEncoderLayer(width, heads, 4*width, dropout=0.,
                                   activation='gelu', batch_first=True, norm_first=True)
        for _ in range(depth)
    ], nn.LayerNorm(width))


def position(width):
    grid = get_3d_sincos_pos_embed(width, (5, 8, 8))
    return torch.from_numpy(grid).float().reshape(5, 64, width)


class LocalMAE(nn.Module):
    def __init__(self):
        super().__init__()
        # One 1x8x8 token per patch. Missing planes are removed before embedding.
        self.embed = nn.Linear(64, 192)
        self.register_buffer('enc_pos', position(192))
        self.encoder = transformer(192, 6, 6)
        self.down = nn.Linear(192, 96)
        self.mask = nn.Parameter(torch.randn(1, 1, 1, 96) * .02)
        self.register_buffer('dec_pos', position(96))
        self.decoder = transformer(96, 3, 2)
        self.out = nn.Linear(96, 64)

    def forward(self, raw, slots):
        b, depth = slots.shape
        x = raw.float()
        if self.training:
            # A shared XY transform per window, applied to all its planes.
            for dim in (-1, -2):
                flip = torch.rand(b, 1, 1, 1, device=x.device) < .5
                x = torch.where(flip, x.flip(dim), x)
            swap = torch.rand(b, 1, 1, 1, device=x.device) < .5
            x = torch.where(swap, x.transpose(-2, -1), x)
        std, mean = torch.std_mean(x, dim=(1, 2, 3), correction=0, keepdim=True)
        x = (x - mean) / std.clamp_min(1.)
        target = x.reshape(b, depth, 8, 8, 8, 8).transpose(3, 4).reshape(b, depth, 64, 64)
        tokens = self.embed(target) + self.enc_pos[slots]
        if not self.training:
            encoded = self.encoder(tokens.flatten(1, 2)).reshape(b, depth, 8, 8, 192)
            return encoded[:, :, 2:6, 2:6].float().mean((1, 2, 3))

        # Same 32 visible XY positions in each observed plane.
        order = torch.rand(b, 64, device=x.device).argsort(1)
        batch = torch.arange(b, device=x.device)[:, None, None]
        planes = torch.arange(depth, device=x.device)[None, :, None]
        keep = order[:, None, :32]
        hide = order[:, None, 32:]
        visible = tokens[batch, planes, keep].flatten(1, 2)
        latent = self.down(self.encoder(visible)).reshape(b, depth, 32, 96)
        masked = torch.cat([latent, self.mask.expand(b, depth, 32, -1)], 2)
        decoded = masked + self.dec_pos[slots[:, :, None], order[:, None, :]]
        decoded = self.decoder(decoded.flatten(1, 2)).reshape(b, depth, 64, 96)
        pred = self.out(decoded[:, :, 32:]).float()
        return (pred - target[batch, planes, hide]).square().mean()


def read_windows(folder, ids):
    # One pass over per-nucleus archives. Keep uint8 in host memory (~42 GiB).
    raw = np.empty((len(ids)*256, 5, 64, 64), np.uint8)
    valid = np.empty(raw.shape[:2], bool)
    group = np.empty(len(raw), np.int64)
    centers = np.empty((len(ids), 64), np.int32)
    knn = np.empty((len(ids), 64, 32), np.int32)
    n = 0
    for i, body in enumerate(ids):
        with np.load(folder / f'{body}.npz') as a:
            if int(a['body_id'].item()) != body:
                raise ValueError("Mismatched window archive ID")
            centers[i], knn[i] = a['center_idx'], a['knn_idx']
            g = a['group_id'].astype(np.int64)
            if (not len(g) or g.min() < 0 or g.max() >= 64 or np.bincount(g).max() > 4
                    or a['valid_z'].shape != (len(g), 5) or not a['valid_z'][:, 2].all()):
                raise ValueError(f"Invalid window groups or central planes for {body}")
            sl = slice(n, n + len(g))
            raw[sl], valid[sl], group[sl] = a['em'], a['valid_z'], 64*i + g
            n += len(g)
    print('nuclei', len(ids), 'windows', n, flush=True)
    return raw[:n], valid[:n], group[:n], centers, knn


def buckets(valid):
    depths = valid.sum(1)
    return [np.flatnonzero(depths == d) for d in range(1, 6)]


def batches(by_depth, epoch):
    rng = np.random.default_rng([SEED, epoch])
    result = []
    for indices in by_depth:
        idx = rng.permutation(indices) if epoch else indices
        result.extend(idx[i:i+512] for i in range(0, len(idx), 512))
    if epoch:
        rng.shuffle(result)
    return result


def load_batch(raw, valid, idx):
    slots = np.nonzero(valid[idx])[1].reshape(len(idx), -1)
    planes = raw[idx[:, None], slots]
    return torch.from_numpy(planes).cuda(), torch.from_numpy(slots).cuda()


def optimizer(model, steps, epochs, warmup, decay):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .95),
                            weight_decay=decay, fused=True)

    def scale(i):
        if i < steps*warmup:
            return (i+1) / (steps*warmup)
        progress = (i+1-steps*warmup) / (steps*(epochs-warmup))
        return (1 + 299*(1 + math.cos(math.pi*progress))/2) / 300

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, scale)


def update(loss, model, opt, scheduler):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    scheduler.step()


def fit_mae(raw, valid, out, epochs):
    by_depth = buckets(valid)
    model = LocalMAE().cuda()
    steps = sum(math.ceil(len(x)/512) for x in by_depth)
    opt, sched = optimizer(model, steps, epochs, min(3, epochs-1), .05)
    start = 1
    path = out / 'local_mae.pt'
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['schedule'])
        start = state['epoch'] + 1
    for epoch in range(start, epochs+1):
        torch.manual_seed(SEED + epoch)
        total = torch.zeros((), device='cuda')
        for j, idx in enumerate(batches(by_depth, epoch), 1):
            x, z = load_batch(raw, valid, idx)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(x, z)
            update(loss, model, opt, sched)
            total += loss.detach() * len(idx)
            if j % 500 == 0:
                print('mae', epoch, j, '/', steps, 'batch loss', loss.item(), flush=True)
        print('mae', epoch, 'mean loss', (total/len(raw)).item(), flush=True)
        torch.save(dict(epoch=epoch, model=model.state_dict(), opt=opt.state_dict(),
                        schedule=sched.state_dict(), seed=SEED), out / 'local_mae.tmp')
        (out / 'local_mae.tmp').replace(path)
    return model.eval()


@torch.no_grad()
def image_groups(model, raw, valid, group, n):
    sums = torch.zeros((n*64, 192), device='cuda')
    for idx in batches(buckets(valid), 0):
        x, z = load_batch(raw, valid, idx)
        feats = model(x, z)
        sums.index_add_(0, torch.from_numpy(group[idx]).cuda(), feats)
    counts = torch.from_numpy(np.bincount(group, minlength=n*64)).cuda()
    means = sums / counts[:, None].clamp_min(1)
    return means.reshape(n, 64, 192), counts.reshape(n, 64)
