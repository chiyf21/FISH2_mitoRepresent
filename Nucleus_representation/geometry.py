"""Cross-validated prediction of physical geometry from frozen Image features."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate import SEED, load


def geometry(features):
    # A common, unsupervised coordinate basis defines comparable target columns.
    pcs = PCA(n_components=5, svd_solver="full").fit_transform(features["Point"])
    targets = np.column_stack([features["Volume"], pcs])
    names = ["Volume"] + [f"Point_PC{i}" for i in range(1, 6)]
    if "22D" in features:
        targets = np.column_stack([targets, features["22D"]])
        names += [f"Shape_{i}" for i in range(1, 23)]
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.))
    cv = KFold(5, shuffle=True, random_state=SEED)
    pred = cross_val_predict(model, features["Image"], targets, cv=cv)
    return pd.DataFrame({"target": names, "r2": r2_score(targets, pred, multioutput="raw_values")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--handcrafted", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        _, features = load(args.manifest, args.archive, args.handcrafted)
        result = geometry(features)
        if args.handcrafted:
            result.loc[6:, "target"] = pd.read_csv(args.handcrafted, nrows=0).columns.drop("body_id")
        result.to_csv(args.out, mode="x", index=False)
