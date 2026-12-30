# Historical validation

The original validation used existing Fusion50 epoch050 Balanced1152 and Handcrafted22 features on server 113. It required no GPU extraction or encoder training.

- Five initial tests covered shuffled ID mapping, missing or mismatched bodies, duplicate IDs, metadata features, conflicting types within a body, isolated concurrent outputs and planning a checkpoint export without executing it.
- `inspect` confirmed 5,059 compartment instances and 5,568 cell-type instances across 81 bodies in each task.
- The RF runner reproduced both historical tasks. The LR runner reproduced the compartment task.
- Balanced accuracy (BA) and macro-F1 matched within an absolute tolerance of 1e-12. Confusion matrix counts matched exactly.

| Protocol and aggregation | Handcrafted BA / Macro-F1 | Balanced BA / Macro-F1 |
|---|---|---|
| Compartment RF, 161 oracle groups | 0.869676 / 0.869545 | 0.882176 / 0.881915 |
| Compartment LR, 161 oracle groups | 0.863426 / 0.863349 | 0.913194 / 0.913013 |
| Cell type RF, 81 bodies | 0.531566 / 0.515942 | 0.659091 / 0.619045 |

The classification code for this validation was at commit `9b35e2b`. The subsequent documentation, record and exporter preflight changes left fitting, splits and aggregation unchanged. The logs and out-of-fold (OOF) predictions are under the shared task directory.

- RF used `runs/20261114T122756Z_codex_validation_historical_rf_e8448c2f/`.
- LR used `runs/20261114T122755Z_codex_validation_historical_lr_985b534f/`.

The checkpoint bridge was tested only in planning mode. A GPU export requires the model's original exporter and a separate smoke test. The example JSON does not establish architecture compatibility.

## Additional cell-type LR validation on 2026-11-14

Seven tests passed after the pooled six-class LR runner was added. These included checks of the scaler's training rows and rejection of training split by true cell type. All 15 LR fits across Handcrafted22, Balanced1152 and Fused384 converged in 129 to 1,109 iterations.

A compartment LR rerun reproduced the original Balanced results. A Fused cell-type RF rerun reproduced historical body-level results. Checks of frozen instances, folds and recomputed metrics passed for all three representations under RF and LR. The [cell-type benchmark](CELL_TYPE_LR_BENCHMARK_20261114.md) lists the run directories and RF sources.
