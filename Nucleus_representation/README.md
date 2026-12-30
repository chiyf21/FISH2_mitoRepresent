# FISH2 | Nuclear representations

Learn one vector per segmented nucleus from its physical surface and local electron microscopy (EM) windows. This directory contains the V5 representation workflow. It starts from QC-reviewed nuclear masks or frozen embeddings. See the [V5 inference weights and extraction guide](weights/README.md) for the local EM MAE and Pair projections. The Point-MAE checkpoint, private storage adapters, cell-type annotations and benchmark scores are external. The companion [segmentation repository](https://github.com/chiyf21/FISH2_mitoSeg) hosts the nucleus segmentation workflow.

**[Download the V5 nucleus roster and frozen embeddings](release/v5/README.md)** for the body ID lookup, QC flags, NumPy arrays and integrity checks.

| Stage | Entry point | Product |
| --- | --- | --- |
| Sample mask surfaces | [surface.py](surface.py) | Fixed physical XYZ points |
| Train Point-MAE | [train_point.py](train_point.py) | Point encoder and 384D readout |
| Collect membrane windows | [windows.py](windows.py) | Per-nucleus EM and valid-plane masks |
| Train local MAE and paired projections | [train_em.py](train_em.py), [em_mae.py](em_mae.py) | Image, Point, Pair and Overall |
| Extract with frozen weights | [inference.py](inference.py) | Image and optional Pair from aligned local groups |
| Probe cell types | [evaluate.py](evaluate.py) | Pooled out-of-fold metrics and predictions |
| Probe geometry | [geometry.py](geometry.py) | Cross-validated Ridge predictions summarized by R-squared |

## Start with frozen features

Run from the repository root in a clean Python environment (tested with Python 3.12). Set `DATA` to a directory containing the input files below and `RUN` to a fresh output directory outside the checkout. Keep both private. The code uses the repository's existing [Point-MAE adapter](../fusion50/shared/point_mae_adapter.py) and [position embedding helper](../fusion50/image/mae3d/util/pos_embed.py) for training. The CPU probes can be used independently.

```bash
F=Nucleus_representation
python -m pip install -r "$F/requirements.txt"
python -m unittest discover -s "$F" -v
mkdir -p "$RUN"
git rev-parse HEAD > "$RUN/revision.txt"
python -m pip freeze > "$RUN/environment.txt"

M="$DATA/clean_manifest.csv"
A="$DATA/representations.npz"
python "$F/evaluate.py" "$M" "$A" "$RUN/classification"
python "$F/geometry.py" "$M" "$A" "$RUN/geometry.csv"
```

- Manifest columns are integer `body_id`, boolean `keep_clean`, `cell_type` (empty for untyped), and positive `nuc_volume_um3`. Spatial validation additionally uses `centroid_global_xyz` with semicolon-separated X, Y, Z voxel coordinates. Retain untyped nuclei in the manifest.
- The archive must contain unique integer `ids`, `Image` (N x 192), `Point` (N x 384) and optionally `Pair` (N x 64). Rows follow archive ID order. The set of IDs must exactly match the clean cohort. Nonfinite values fail validation. If a modality is missing, prepare one explicit common cohort before comparing methods.
- Pass `--handcrafted features.csv` to either probe for the optional 22D baseline. Supply one row per nucleus, with `body_id` and 22 numeric shape features only. Use the same units and definitions across runs. No label, fold number or identity field may enter the feature columns.
- `summary.csv` reports macro-F1, accuracy and balanced accuracy as fractions, pooled across the held-out predictions. Each task and classifier also writes an OOF CSV containing IDs, truth, fold and predictions. Keep these files with the run settings and data version locally.

### Classification protocols

```bash
python "$F/evaluate.py" "$M" "$A" "$RUN/probes" --tasks six ten min20 --methods lr rf
python "$F/evaluate.py" "$M" "$A" "$RUN/spatial" --tasks six --block-um 40
python "$F/evaluate.py" "$M" "$A" "$RUN/replay" --tasks six \
  --replay "$RUN/classification/six_lr_oof.csv"
```

| Task | Inclusion rule after QC |
| --- | --- |
| six | GC, CON, VMN, PC, MON1, MON2 |
| ten | six plus GClc, HNd, MONts1 and MONts2 |
| min20 | Every nonempty type with at least 20 nuclei in this snapshot |

The probe shares five stratified folds across feature sets. LR uses training-fold standardization and class-balanced logistic regression with 3,000 maximum iterations. RF uses 300 trees, minimum leaf size 2 and balanced subsampling. The seed is 20261113. The optional spatial split holds whole cubes together, using the physical voxel spacing below. Check rare-class coverage in each training fold. Adjacent cubes can still share nearby cells.

Record the exact label snapshot, array order and library versions. For comparisons between exports use `--replay` with a single task and a prior CSV containing `body_id,truth,fold` (0 to 4). The loader checks ID sets and labels before reusing the split. Splits generated from a seed alone may differ across environments.

The geometry probe uses all clean nuclei, including untyped ones. A standardized Ridge regression (alpha 1) maps Image to volume, five Point PC scores and optional shape features. One full-cohort PCA defines the descriptive target axes. Five shuffled KFold splits produce out-of-fold predictions. Both MAEs are pretrained without labels on the full cohort. These are transductive probes within one dataset. Generalization to a new specimen requires a separate held-out experiment.

## Train from masks and EM

Install a matching CUDA PyTorch and torchvision build with BF16 support. The tested training stack uses PyTorch 2.6, timm 1.0, NumPy 2.2 and SciPy 1.16. Use one GPU. The current trainer stages all uint8 windows in host RAM (up to 5 MiB per nucleus plus overhead). Budget additional space for checkpoints, group features and optimizer state.

```bash
python -m pip install -r "$F/requirements-train.txt"
python "$F/surface.py" "$DATA/masks" "$M" "$RUN/point" --workers 4
python "$F/train_point.py" "$RUN/point"
python "$F/windows.py" "$DATA/masks" "$RUN/point/points.npz" "$DATA/em" "$RUN/windows"
python "$F/train_em.py" "$RUN/point" "$RUN/windows" "$RUN/features"
python "$F/evaluate.py" "$M" "$RUN/features/representations.npz" "$RUN/trained_probe"
```

### Input contract

1. Each `masks/{body_id % 100:02d}/{body_id}.npz` contains a cropped binary `mask` in ZYX, integer `crop_offset_zyx` within its ROI, global `roi_origin_zyx`, `roi_shape_zyx`, and a boolean `interpolated_z` vector indexed by cropped mask depth. Spacing is 8, 8, 30 nm in XYZ order.
2. Supply `em/{body_id}.npy` as a uint8 ZYX array matching the **full ROI**. Arrays are memory-mapped. For known section defects pass `--exclude` to windows.py with a two-column CSV (`body_id,global_z`), one global section per row. This portable reader replaces the original block cache.
3. Existing V5 windows can skip extraction if generated from exactly the same surface points. Per-body NPZs contain scalar `body_id`, `center_idx` (64), `knn_idx` (64 x 32), `group_id` (W), `em` (W x 5 x 64 x 64), and `valid_z` (W x 5). Preserve point order. Extraction also records point indices, global coordinates and exclusion flags.
4. Use a fresh output directory per experiment. Point training saves `mae.pt` and `mae.npz` alongside `points.npz`. EM training resumes epoch checkpoints on rerun. Keep input files immutable. Resume checks include point and encoder hashes, window file sizes and timestamps, and epoch counts. For a short integration check use `--epochs 1` on both trainers and `--pair-epochs 1` on the EM trainer, in separate scratch directories.

### Model and readout

- **Point** samples 2,048 distinct boundary voxels after taking every fourth XY voxel starting at index 2. Sampling uses seed 20261113 plus body ID. Centering and division by 10,000 nm preserve relative size. Each view uses a random 3D rotation, 64 FPS neighborhoods of 32 points and 70% masking. The 12-layer encoder and 4-layer decoder train for 60 epochs with AdamW, batch size 128 and OneCycle peak LR 0.0005. Average visible group tokens on the complete input over four FPS draws. This implementation omits initialization of an unused NNA head, so RNG consumption can differ from historical training.
- **Image** uses deterministic surface FPS and nearest-center assignment within each 32-point neighborhood, with up to four windows per group. Exclude interpolated centers, XY boundary violations and invalid central planes. Other missing Z planes are omitted with their original position indices retained. More than 5% near-black or near-white pixels invalidates a plane. Each window spans both sides of the nuclear envelope, so the embedding may capture peripheral chromatin, membrane and cytoplasm.
- Normalize each window across valid pixels and apply common XY flips and transposes across depth. The local MAE uses 1 x 8 x 8 patches and a shared half-mask across planes, six 192D encoder layers and two 96D decoder layers. Train for 30 epochs with AdamW, batch size up to 512 and peak LR 0.0003. Read out the central 4 x 4 tokens across valid planes, average windows per group, then average populated groups equally.
- **Pair** uses local Point encoder features and Image group means. Train two 64D linear projections for 60 epochs to agree on elementwise cross-covariances in disjoint group subsets, with variance and covariance regularization. Training requires at least two nuclei with four or more populated groups. A Pair readout needs at least two populated groups.
- **PointImage** concatenates Point and Image (576D). **Overall** also includes Pair (640D). `ImageVolume` adds only measured volume to Image. These feature sets are evaluated separately.
