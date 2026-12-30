# FISH2 V5 nuclear embeddings

This snapshot links segmented neuronal nuclei to their frozen features by integer `body_id`. IDs refer to this FISH2 reconstruction snapshot and can change after proofreading. Always join on IDs within the same reconstruction version.

| File | Contents |
| --- | --- |
| [nuclei.csv](nuclei.csv) | One record per attempted neuron, including exclusions |
| [embeddings.npz](embeddings.npz) | Losslessly compressed NumPy arrays, stored with Git LFS |
| [SHA256SUMS](SHA256SUMS) | Checksums for the two downloads |
| [check.py](check.py) | Offline checks for integrity, ID alignment, data types, shapes and finite values |

## Coverage

Of 9,256 attempted neurons, 9,255 returned a nonempty mask (`status=ok`) and one returned an empty mask (`status=empty`). Of the nonempty masks, 710 did not pass QC. The 8,545 retained neurons have `keep_clean=True` and a zero-based `embedding_row`. The other rows have a blank index. Nonempty status alone does not establish segmentation quality.

The CSV is a lookup table. It omits cell-type labels, physical coordinates and volumes. To run the [supervised probes](../../README.md), join your own annotations and measurements by body ID and supply the full manifest described there. The files do not contain raw EM, masks, model weights or classifier scores.

## Download and verify

Open the two files above on GitHub and choose **Download raw file**, or pull the NPZ from the checked-out branch with Git LFS. A small text pointer is not the matrix. The NPZ is about 20 MB.

```bash
git lfs pull --include="Nucleus_representation/release/v5/embeddings.npz"
cd Nucleus_representation/release/v5
python check.py
```

## Read with NumPy

```python
import numpy as np

with np.load("embeddings.npz", allow_pickle=False) as a:
    ids = a["ids"]        # int64, (8545,)
    image = a["Image"]    # float32, (8545, 192), local EM
    point = a["Point"]    # float32, (8545, 384), surface geometry
    pair = a["Pair"]      # float32, (8545, 64), cross-covariance

row_for = {int(body): i for i, body in enumerate(ids)}
point_image = np.concatenate([point, image], axis=1)
overall = np.concatenate([point, image, pair], axis=1)
```

All three matrices share the same row order. The two concatenations recover the 576D PointImage and 640D Overall features without duplicating any values on disk. The exported values retain the original float32 precision. Image windows can include both nuclear and cytoplasmic material. These features were learned without labels on the full QC cohort.
