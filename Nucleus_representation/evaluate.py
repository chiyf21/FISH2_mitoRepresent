"""Evaluate frozen nuclear representations on common neuron-level folds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 20261113
SIX = ["GC", "CON", "VMN", "PC", "MON1", "MON2"]
TEN = SIX + ["GClc", "HNd", "MONts1", "MONts2"]


def load(manifest, archive, handcrafted=None):
    df = pd.read_csv(manifest, keep_default_na=False,
                     dtype={"body_id": "int64", "keep_clean": "boolean"})
    df = df.loc[df.keep_clean].set_index("body_id", verify_integrity=True)
    with np.load(archive, allow_pickle=False) as a:
        ids = a["ids"]
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
            raise ValueError("Expected unique integer ids")
        if set(df.index) != set(ids):
            raise ValueError("Manifest QC cohort differs from the embedding cohort")
        df = df.loc[ids].copy()
        features = {"Volume": df[["nuc_volume_um3"]].to_numpy(dtype=float)}
        for key, width in [("Image", 192), ("Point", 384), ("Pair", 64)]:
            if key == "Pair" and key not in a:
                continue
            features[key] = a[key].astype(float)
            if features[key].shape != (len(df), width):
                raise ValueError(f"Wrong shape for {key}")
    if (features["Volume"] <= 0).any():
        raise ValueError("Volume must be positive")
    features["PointImage"] = np.column_stack([features["Point"], features["Image"]])
    features["ImageVolume"] = np.column_stack([features["Image"], features["Volume"]])
    if "Pair" in features:
        features["Overall"] = np.column_stack([features["PointImage"], features["Pair"]])
    if handcrafted:
        extra = pd.read_csv(handcrafted).set_index("body_id", verify_integrity=True)
        if len(extra.columns) != 22 or not df.index.isin(extra.index).all():
            raise ValueError("Expected body_id and exactly 22 numeric features per clean nucleus")
        features["22D"] = extra.loc[df.index].to_numpy(dtype=float)
        features["Image22D"] = np.column_stack([features["Image"], features["22D"]])
    for key, x in features.items():
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite values in {key}")
    df.cell_type = df.cell_type.astype(str).str.strip()
    return df, features


def cohort(labels, task):
    counts = labels[labels != ""].value_counts()
    classes = {"six": SIX, "ten": TEN, "min20": counts[counts >= 20].index}[task]
    if len(classes) < 2 or (counts.reindex(classes, fill_value=0) < 5).any():
        raise ValueError(f"Insufficient coverage for {task}")
    return labels.isin(classes).to_numpy()


def folds(df, block_um):
    y = df.cell_type.to_numpy()
    if block_um:
        xyz = df.centroid_global_xyz.str.split(";", expand=True).to_numpy(float)
        if xyz.shape != (len(df), 3) or not np.isfinite(xyz).all() or block_um <= 0:
            raise ValueError("Expected finite X;Y;Z voxel coordinates and positive block size")
        blocks = np.floor(xyz * [.008, .008, .03] / block_um)
        groups = np.unique(blocks, axis=0, return_inverse=True)[1].ravel()
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        splits = cv.split(df, y, groups)
    else:
        splits = StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y)
    fold = np.full(len(df), -1)
    for i, (train, test) in enumerate(splits):
        if not len(test) or len(np.unique(y[train])) < 2:
            raise ValueError("Degenerate fold, check spatial coverage")
        fold[test] = i
    if (fold < 0).any():
        raise ValueError("Incomplete folds")
    return fold


def replay_folds(path, frame):
    saved = pd.read_csv(path, keep_default_na=False).set_index("body_id", verify_integrity=True)
    if set(saved.index) != set(frame.index):
        raise ValueError("Saved folds and task cohort differ")
    saved = saved.loc[frame.index]
    if not saved.truth.equals(frame.cell_type) or set(saved.fold) != set(range(5)):
        raise ValueError("Saved labels or folds differ")
    return saved.fold.to_numpy()


def predict(x, y, fold, method):
    pred = np.empty_like(y)
    for i in range(5):
        test = fold == i
        if method == "lr":
            clf = make_pipeline(StandardScaler(), LogisticRegression(
                class_weight="balanced", max_iter=3000, random_state=SEED+i))
        else:
            clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                         class_weight="balanced_subsample",
                                         random_state=SEED+i, n_jobs=4)
        clf.fit(x[~test], y[~test])
        pred[test] = clf.predict(x[test])
    return pred


def evaluate(args):
    df, features = load(args.manifest, args.archive, args.handcrafted)
    args.out.mkdir(parents=True, exist_ok=False)
    settings = dict(seed=SEED, replay=bool(args.replay), sklearn=sklearn.__version__, numpy=np.__version__,
                    tasks=args.tasks, methods=args.methods, block_um=args.block_um)
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
    summary = []
    for task in args.tasks:
        use = cohort(df.cell_type, task)
        frame = df.loc[use]
        y = frame.cell_type.to_numpy()
        if args.replay:
            fold = replay_folds(args.replay, frame)
        else:
            fold = folds(frame, args.block_um)
        for method in args.methods:
            oof = pd.DataFrame(dict(body_id=frame.index, truth=y, fold=fold))
            for key, x in features.items():
                p = predict(x[use], y, fold, method)
                oof[key] = p
                summary.append(dict(task=task, n=len(y), classes=len(set(y)),
                                    method=method, features=key,
                                    macro_f1=f1_score(y, p, average="macro"),
                                    accuracy=accuracy_score(y, p),
                                    balanced_accuracy=balanced_accuracy_score(y, p)))
            oof.to_csv(args.out / f"{task}_{method}_oof.csv", index=False)
            pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
            print(task, method, len(y), "done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--handcrafted", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=["six", "ten", "min20"],
                        default=["six", "ten", "min20"])
    parser.add_argument("--methods", nargs="+", choices=["lr", "rf"], default=["lr"])
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--replay", type=Path, help="Reuse body_id, truth, fold from one task")
    split.add_argument("--block-um", type=float, help="Group folds by physical cubes")
    with threadpool_limits(limits=1):
        args = parser.parse_args()
        if args.replay and len(args.tasks) != 1:
            parser.error("Choose one --tasks name when replaying folds")
        evaluate(args)
