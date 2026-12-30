# V5 nuclear embedding weights

Use [inference.py](../inference.py) for new EM windows. For analyses of the existing cohort, the [released arrays](../release/v5/README.md) already contain the Image, Point and Pair features.

| File | Module | Readout |
| --- | --- | --- |
| [local_mae.pt](local_mae.pt) | LocalMAE, epoch 30 | 192D Image from local EM windows |
| [pair.pt](pair.pt) | Two bias-free linear projections, epoch 60 | 64D Pair from aligned 384D local Point and 192D local Image groups |

Both files are strict PyTorch state dictionaries stored in Git LFS. They contain model parameters and buffers only. They do not support resuming optimizer state. The original Point-MAE checkpoint is not included. The Point training code is available, but retraining changes the coordinate system. Do not substitute a newly trained point encoder into these frozen Pair projections.

## Extract Image

From the repository root, follow [the workflow](../README.md) through surface and window extraction. Use the same body ID when sampling points and windows. No trained Point-MAE is required to read out Image from these windows.

```bash
git lfs pull --include="Nucleus_representation/weights/*.pt"
(cd Nucleus_representation/weights && sha256sum -c SHA256SUMS)
python -m pip install -r Nucleus_representation/requirements-train.txt
python Nucleus_representation/inference.py "$WINDOWS" "$BODY_ID" image.npz --device cpu
```

Set `WINDOWS` to the directory containing `<body_id>.npz` from [windows.py](../windows.py) and `BODY_ID` to an integer. The model reads surface-centered windows, excludes unusable planes, averages the central 4 x 4 patch tokens across valid planes, then averages windows within each group and nonempty groups equally. The output contains `ids` (1,), `Image` (1,192) and `windows_per_group` (1,64). Choose a new output file on each run. Use `--device cuda` for a GPU or reduce `--batch-size` for limited memory.

## Extract Pair when local Point features are available

```bash
python Nucleus_representation/inference.py "$WINDOWS" "$BODY_ID" paired.npz --point-groups points_local.npz
```

Supply a NumPy archive with scalar `body_id` and `point_groups` of shape (64,384) in the same group order as the window archive. These are the local features from the original Point encoder before layer normalization. A pooled Point vector cannot replace them. The script checks ID and dimensions. The caller must ensure group alignment. The two projections act on layer-normalized groups. Their channel-wise sample cross-covariance over at least two populated groups gives `Pair` (1,64).
