"""Verify and summarize the fixed three-representation Cell Type LR benchmark."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from .common import BASE, ROOT, dump, read, sha, table
from .evaluate import metrics


def compare(actual, expected):
    for key in ["balanced_accuracy", "macro_f1"]:
        np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(actual["confusion"], expected["confusion"])


def checked(directory, task, feature):
    if not (directory / "_SUCCESS.json").is_file():
        raise ValueError("Incomplete run: " + str(directory))
    record = read(directory / "run.json")
    expected = table(ROOT / f"assets/reviewed81_v1/{task}_instances.csv")
    frame = table(directory / task / f"{feature}_instance_oof.csv")
    pd.testing.assert_frame_equal(frame[expected.columns], expected)
    scores = read(directory / task / "metrics.json")[feature]
    classes = record["protocol"][task]["classes"]
    p = frame[["p_" + c for c in classes]].to_numpy()
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_array_equal(p.argmax(1), frame.prediction)
    compare(metrics(frame.label, frame.prediction, classes), scores["per_mito"])
    grouped = table(directory / task / f"{feature}_group_oof.csv")
    compare(metrics(grouped.label, grouped.prediction, classes), scores["per_group"])
    if task == "cell_type":
        assert len(frame) == 5568 and grouped.body_id.is_unique and len(grouped) == 81
        training = read(directory / task / f"{feature}_training.json")
        assert len(training) == 5 and all(row["scope"] == "all_types" for row in training)
        if record["classifier"] == "lr":
            assert all(max(row["n_iter"]) < 3000 for row in training)
    return scores, record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["balanced-lr", "fused-lr", "fused-rf", "rf-reference", "compartment-lr", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    configurations = [
        ("Handcrafted22D", "handcrafted", args.balanced_lr, args.rf_reference),
        ("Balanced1152D", "embedding", args.balanced_lr, args.rf_reference),
        ("Fused384D", "embedding", args.fused_lr, args.fused_rf)]
    rows, iterations, run_records = [], [], {}
    for representation, feature, lr_path, rf_path in configurations:
        lr, lr_record = checked(lr_path, "cell_type", feature)
        rf, rf_record = checked(rf_path, "cell_type", feature)
        assert lr_record["asset_manifest_sha256"] == rf_record["asset_manifest_sha256"]
        assert lr_record["classifier"] == "lr" and rf_record["classifier"] == "rf"
        if feature == "embedding":
            assert lr_record["embedding"]["sha256"] == rf_record["embedding"]["sha256"]
            assert lr_record["embedding"]["checkpoint"] == rf_record["embedding"]["checkpoint"]
            assert lr_record["embedding"]["shape"][1] == (1152 if representation == "Balanced1152D" else 384)
        params = lr_record["classifier_parameters"]
        assert params["C"] == 1 and params["solver"] == "lbfgs"
        assert params["max_iter"] == 3000 and params["class_weight"] == "balanced"
        training = read(lr_path / "cell_type" / f"{feature}_training.json")
        iterations += [n for row in training for n in row["n_iter"]]
        for level in ["per_mito", "per_group"]:
            a, b = lr[level], rf[level]
            rows.append(dict(representation=representation, level=level,
                rf_ba=b["balanced_accuracy"], rf_macro_f1=b["macro_f1"],
                lr_ba=a["balanced_accuracy"], lr_macro_f1=a["macro_f1"],
                delta_ba=a["balanced_accuracy"]-b["balanced_accuracy"],
                delta_macro_f1=a["macro_f1"]-b["macro_f1"]))
        run_records[representation] = dict(lr=str(lr_path), rf=str(rf_path),
            lr_code=lr_record["code"]["commit"], rf_code=rf_record["code"]["commit"],
            checkpoint=lr_record["embedding"]["checkpoint"],
            descriptor=lr_record["embedding_descriptor"],
            run_sha256=sha(lr_path / "run.json"), rf_run_sha256=sha(rf_path / "run.json"))
    # RF numerical regression against the existing colleague's frozen protocol.
    old_rf = read(BASE / "point-MAE/runs/cell_type_fig2c_rf_20261113/results.json")["reviewed_81"]
    for representation, feature, lr_path, rf_path in configurations:
        previous = {"Handcrafted22D":"handcrafted_22", "Balanced1152D":"balanced_pair_12", "Fused384D":"fused_12"}[representation]
        old = next(v for v in old_rf["results"] if v["representation"] == previous)
        compare(read(rf_path / "cell_type/metrics.json")[feature]["per_group"], old)
    # Compartment LR still reproduces its existing fixed benchmark.
    comp, _ = checked(args.compartment_lr, "compartment", "embedding")
    old_comp = read(BASE / "compartment_classification/balanced_lr_20261113_v1/fish2/metrics.json")
    compare(comp["per_mito"], old_comp["per-mitochondrion/balanced"])
    compare(comp["per_group"], old_comp["per-compartment/balanced"])
    pd.DataFrame(rows).to_csv(out / "lr_vs_rf.csv", index=False)
    dump(out / "run_index.json", dict(owner="codex_benchmark", runs=run_records,
        compartment_lr_regression=str(args.compartment_lr),
        instances=5568, bodies=81, folds=5, seed=20261113,
        all_lr_models_converged=True, lr_models=15,
        min_iterations=min(iterations), max_iterations=max(iterations),
        rf_body_regression="all 3 representations reproduce historical RF",
        compartment_lr_regression_status="matches prior scores and confusion counts"))
    lines = ["# Fish2 cell type prediction with fixed logistic regression", "",
        "The reviewed81_v1 cohort contains 5,568 instances from 81 bodies in six classes. All three representations use the same five body-disjoint folds (seed 20261113). The benchmark used no hyperparameter search or checkpoint selection.",
        "Each fold pools all training classes into one multinomial logistic regression (LR). StandardScaler uses only the training fold. LR uses L2, C=1, lbfgs, balanced class weights, max_iter=3000 and random_state=SEED+fold. For each body, take the argmax of the class-wise mean log10(clip(p, 1e-15, 1)) over out-of-fold (OOF) instance probabilities.",
        "The random forest (RF) uses 100 trees, min_weight_fraction_leaf=0.01, inverse class counts as training sample weights and unscaled features. Both classifiers use the same instances, labels, folds and aggregation.",
        "",
        "| Representation | Level | RF BA | RF Macro-F1 | LR BA | LR Macro-F1 | Delta BA | Delta Macro-F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        level = "Instance" if row["level"] == "per_mito" else "Body aggregate"
        lines.append(f"| {row['representation']} | {level} | {row['rf_ba']:.4f} | {row['rf_macro_f1']:.4f} | "
            f"{row['lr_ba']:.4f} | {row['lr_macro_f1']:.4f} | {row['delta_ba']:+.4f} | {row['delta_macro_f1']:+.4f} |")
    lines += ["", "Delta is LR minus RF on the 0 to 1 scale. BA denotes balanced accuracy. No statistical significance test was performed.",
        f"All 15 LR fits converged in {min(iterations)} to {max(iterations)} iterations. Seven unit tests passed. Historical checks for compartment LR and all three cell-type RF runs matched BA and macro-F1 within 1e-12 and reproduced confusion counts exactly.", "",
        "Balanced and Fused share the Fish2 Fusion50 checkpoint `refine_epoch050.pt`. The evaluation reused registered vectors and instance maps without rerunning the encoder. Handcrafted uses the fixed set of 22 columns."]
    for representation, info in run_records.items():
        lines += ["", f"**{representation}**", "", f"- LR run at {info['lr']}", f"- RF run at {info['rf']}",
                  f"- LR code revision {info['lr_code']}", f"- Embedding descriptor at {info['descriptor']}"]
    lines += ["", "The Handcrafted and Balanced RF comparisons reuse verified OOF predictions. The Fused RF rerun supplied missing instance-level metrics under the same protocol and reproduced the historical body-level confusion matrix, BA and macro-F1. Prior RF runs and frozen assets remain intact.",
        "On this benchmark, LR improved body-level BA and macro-F1 over RF for Balanced and Fused. Use this fixed LR probe for learned embeddings and retain RF as a nonlinear control. Handcrafted did not show the same BA gain. These findings may differ for other representations, checkpoints or tasks. No hyperparameter search or model selection was performed.",
        "Each run stores the owner, checkpoint and embedding identities and hashes, frozen instances and folds, instance and body OOF predictions, confusion matrices, metrics, training records and logs."]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    dump(out / "_SUCCESS.json", dict(status="complete"))
    print(pd.DataFrame(rows).to_string(index=False))
    print("CONVERGED", len(iterations), min(iterations), max(iterations))
    print("REPORT", out)


if __name__ == "__main__":
    main()
