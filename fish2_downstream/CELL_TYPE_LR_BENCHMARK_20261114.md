# Fish2 cell type prediction with fixed logistic regression

The reviewed81_v1 cohort contains 5,568 instances from 81 bodies in six classes. All three representations use the same five body-disjoint folds (seed 20261113). The benchmark used no hyperparameter search or checkpoint selection.

Each fold pools all training classes into one multinomial logistic regression (LR). StandardScaler uses only the training fold. LR uses L2, C=1, lbfgs, balanced class weights, max_iter=3000 and random_state=SEED+fold. For each body, take the argmax of the class-wise mean log10(clip(p, 1e-15, 1)) over out-of-fold (OOF) instance probabilities.

The random forest (RF) uses 100 trees, min_weight_fraction_leaf=0.01, inverse class counts as training sample weights and unscaled features. Both classifiers use the same instances, labels, folds and aggregation.

| Representation | Level | RF BA | RF Macro-F1 | LR BA | LR Macro-F1 | Delta BA | Delta Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Handcrafted22D | Instance | 0.2519 | 0.2337 | 0.2554 | 0.2221 | +0.0035 | -0.0116 |
| Handcrafted22D | Body aggregate | 0.5316 | 0.5159 | 0.5253 | 0.5270 | -0.0063 | +0.0111 |
| Balanced1152D | Instance | 0.3235 | 0.3027 | 0.3876 | 0.3817 | +0.0641 | +0.0790 |
| Balanced1152D | Body aggregate | 0.6591 | 0.6190 | 0.7285 | 0.6798 | +0.0694 | +0.0607 |
| Fused384D | Instance | 0.3119 | 0.2970 | 0.3180 | 0.3006 | +0.0061 | +0.0036 |
| Fused384D | Body aggregate | 0.6111 | 0.5814 | 0.6957 | 0.6785 | +0.0846 | +0.0971 |

Delta is LR minus RF on the 0 to 1 scale. BA denotes balanced accuracy. No statistical significance test was performed.

All 15 LR fits converged in 129 to 1109 iterations. Seven unit tests passed. Historical checks for compartment LR and all three cell-type RF runs matched BA and macro-F1 within 1e-12 and reproduced confusion counts exactly.

Balanced and Fused share the Fish2 Fusion50 checkpoint `refine_epoch050.pt`. The evaluation reused registered vectors and instance maps without rerunning the encoder. Handcrafted uses the fixed set of 22 columns.

Run and descriptor paths below are relative to the shared task directory.

**Handcrafted22D**

- LR run at runs/20261114T124740Z_codex_benchmark_celltype_epoch050_balanced_lr_c3a955b5
- RF run at runs/20261114T122756Z_codex_validation_historical_rf_e8448c2f
- LR code revision 383e5d5e3e7f1f84d67a00aca169f70ff3dfee9a
- Embedding descriptor at assets/reviewed81_v1/canonical_balanced1152.json

**Balanced1152D**

- LR run at runs/20261114T124740Z_codex_benchmark_celltype_epoch050_balanced_lr_c3a955b5
- RF run at runs/20261114T122756Z_codex_validation_historical_rf_e8448c2f
- LR code revision 383e5d5e3e7f1f84d67a00aca169f70ff3dfee9a
- Embedding descriptor at assets/reviewed81_v1/canonical_balanced1152.json

**Fused384D**

- LR run at runs/20261114T124741Z_codex_benchmark_celltype_epoch050_fused_lr_e3485d15
- RF run at runs/20261114T124752Z_codex_validation_celltype_epoch050_fused_rf_reference_df4c087b
- LR code revision 383e5d5e3e7f1f84d67a00aca169f70ff3dfee9a
- Embedding descriptor at assets/reviewed81_v1/canonical_fused384.json

Each run stores the owner, checkpoint and embedding identities and hashes, frozen instances and folds, instance and body OOF predictions, confusion matrices, metrics, training records and logs.

The Handcrafted and Balanced RF comparisons reuse verified OOF predictions. The Fused RF rerun supplied missing instance-level metrics under the same protocol and reproduced the historical body-level confusion matrix, BA and macro-F1. Prior RF runs and frozen assets remain intact.

At the body level, LR improved BA and macro-F1 over RF by 0.0694 and 0.0607 for Balanced and by 0.0846 and 0.0971 for Fused. Use this fixed LR probe for learned embeddings and retain RF as a nonlinear control. Handcrafted did not show the same BA gain. These findings may differ for other representations, checkpoints or tasks. No hyperparameter search or model selection was performed.

Both learned representations use the same checkpoint under the shared EM root at `point-MAE/runs/mito_newmae_vicreg_reg02_cls005_20261105_01/checkpoints/refine_epoch050.pt`.
