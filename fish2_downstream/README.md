# Fish2 downstream evaluation

Use this entry point to check provenance, register embeddings and evaluate two previously run tasks with their original splits. The shared runner points to a committed worktree so users can run the same protocol without switching the main checkout. Store operational data, models and results outside the repository.

**Logistic regression (LR) is the preferred linear probe for learned embeddings. Random forests (RF) provide the historical nonlinear comparison.** The examples select `--classifier lr` explicitly.

The shared task directory is the `ROOT` defined in [common.py](common.py) on the evaluation host. It contains the following entries.

- `run.py` links to the entry point in the Git worktree.
- `README.md` and [AGENTS.md](AGENTS.md) document the protocol and contributor instructions.
- `assets/reviewed81_v1/` holds the frozen instances, labels, five folds, 22D baseline and epoch050 reference vectors.
- `runs/` isolates each run by owner, name, timestamp and random suffix.
- `exports/` holds checkpoint export plans, logs and output descriptors.

## Protocols

| Setting | compartment | cell_type |
|---|---|---|
| Cohort | 5,059 instances from 81 bodies | All 5,568 instances from 81 bodies |
| Labels | axon or dendrite, with `compartment_qc=ok` | CON, GC, MON1, MON2, PC, VMN |
| Split | Five frozen body-disjoint folds, seed 20261113 | Same splitting rule and seed |
| Training | Separate classifier for each neuron type | One pooled six-class classifier |
| Aggregation | Body ID and true compartment (oracle grouping) | One cell-type prediction per body |
| RF | 100 trees, `min_weight_fraction_leaf=.01`, `max_features=sqrt`, inverse training class counts as sample weights, no scaling | Same settings |
| LR | L2, lbfgs, C=1, balanced class weights, up to 3,000 iterations. Fit StandardScaler per type within each training fold. | Same hyperparameters. Fit StandardScaler on pooled training bodies within each fold. |

Both tasks produce instance-level out-of-fold (OOF) probabilities. For each class, average `log10(clip(p, 1e-15, 1))` within the group. Predict the class with the highest average.

A body can contain multiple mitochondria. Join embeddings one-to-one using the full `record_id`. Missing target instances, duplicate IDs, conflicting bodies or changed input hashes trigger an error. Training separate cell-type models by true class would reveal the target.

## Inspect and run

On the evaluation host, set `FISH2_PY` to the project Python interpreter and `FISH2_TASKS` to the shared task directory. From the checkout root, the following commands use the current environment and the configured directory.

```bash
FISH2_PY=$(command -v python)
FISH2_TASKS=$("$FISH2_PY" -c 'from fish2_downstream.common import ROOT; print(ROOT)')
REF="$FISH2_TASKS/assets/reviewed81_v1"
BAL="$REF/canonical_balanced1152.json"
FUSED="$REF/canonical_fused384.json"

"$FISH2_PY" "$FISH2_TASKS/run.py" tasks
"$FISH2_PY" "$FISH2_TASKS/run.py" inspect --embedding "$BAL"
"$FISH2_PY" "$FISH2_TASKS/run.py" run --embedding "$BAL" --task all --classifier lr --with-handcrafted --owner YOUR_NAME --name fusion50_reference
"$FISH2_PY" "$FISH2_TASKS/run.py" runs
```

Use your own identifier for `--owner` even under a shared account. Set `--name` to identify the experiment. The runner creates unique output paths. It uses two workers and one BLAS thread by default. Inspection and evaluation run on CPU without invoking an encoder.

Run the compartment probe separately or compare cell-type representations on identical instances and folds.

```bash
"$FISH2_PY" "$FISH2_TASKS/run.py" run --embedding "$BAL" --task compartment --classifier lr --with-handcrafted --owner YOUR_NAME --name fusion50_lr
"$FISH2_PY" "$FISH2_TASKS/run.py" run --embedding "$BAL" --task cell_type --classifier lr --with-handcrafted --owner YOUR_NAME --name celltype_balanced_lr
"$FISH2_PY" "$FISH2_TASKS/run.py" run --embedding "$FUSED" --task cell_type --classifier lr --owner YOUR_NAME --name celltype_fused_lr
```

## Register new embeddings

An NPY matrix requires an instance map containing at least `record_id` and `embedding_row`. Include `body_id` for an additional identity check. Replace `/ABS` with the appropriate absolute paths.

```bash
"$FISH2_PY" "$FISH2_TASKS/run.py" register --matrix /ABS/new_vectors.npy --instance-map /ABS/instance_map.csv --representation MY_CHECKPOINT_L12_balanced_CLS --checkpoint /ABS/model.pt --output /ABS/new_embedding.json
"$FISH2_PY" "$FISH2_TASKS/run.py" inspect --embedding /ABS/new_embedding.json
"$FISH2_PY" "$FISH2_TASKS/run.py" run --embedding /ABS/new_embedding.json --task all --classifier lr --with-handcrafted --owner YOUR_NAME --name my_new_checkpoint
```

For CSV input, use `--matrix /ABS/embedding.csv`. By default the runner selects columns starting with `embedding_`. Select other feature columns explicitly with `--columns f0 f1 ...`. Exclude IDs, labels, folds and all other metadata. The descriptor records the representation stage, matrix shape, SHA-256, checkpoint path and file statistics, and optional model configuration.

Name the representation explicitly. The runner accepts other widths too. Point384, EM768, Balanced1152 and Fused384 refer to different stages. The reference Balanced1152 combines balanced Point384 and EM768 from Fusion50 epoch050. Fused384 is the subsequent MLP output. Both use existing exports.

## Export a new checkpoint

Verify the architecture and preprocessing and supply the matching frozen exporter. The `checkpoint` command calls the original exporter with an argument array. See [exporter.example.json](exporter.example.json) for the configuration format. The example is a template and requires model-specific verification.

```bash
# Inspect the plan without using a GPU.
"$FISH2_PY" "$FISH2_TASKS/run.py" checkpoint --checkpoint /ABS/new.pt --export-spec /ABS/verified_exporter.json --owner YOUR_NAME --name new_ckpt
# Execute only after identity and determinism checks on an exclusively idle GPU.
"$FISH2_PY" "$FISH2_TASKS/run.py" checkpoint --checkpoint /ABS/new.pt --export-spec /ABS/verified_exporter.json --owner YOUR_NAME --name new_ckpt --execute --gpu 0
```

Set `cwd` and `argv` to the actual exporter directory and arguments. Use the placeholders `{checkpoint}`, `{export_dir}` and `{gpu}` (logical device 0). Avoid shell interpolation. The exporter must produce the declared matrix and instance map covering all required record IDs. Execution checks compute processes and free memory on the selected physical GPU and rejects busy devices. Run `inspect` and `run` with the resulting `embedding.json`. The original integration tested planning only.

## Provenance and limitations

[history.json](history.json) records source paths, checksums and evidence of completed runs.

- The compartment references are `compartment_classification/balanced_confusion_20261113_v1/` and `balanced_lr_20261113_v1/`. Both retain OOF predictions, metrics and logs. Code revisions were `95cf35c` and `6df5d67`.
- The cell-type reference uses `point-MAE/runs/cell_type_fig2c_rf_20261113/run_cell_type.py` and the `reviewed_81` section of `results.json`. It contains 5,568 instances from 81 bodies. The original directory has no separate stdout log or recorded script commit. A source SHA-256 is available. A shared account does not identify the operator.
- Earlier variants of `fish2_reviewed_81_protocol` include seed 0 and scaling of the full matrix. They remain archival protocols.
- The historical cell-type 21D baseline omitted SBI. Some other 21D experiments omitted skeleton length. Check the actual column list. This runner uses 22 features.
- Some reviewed compartment labels have limited provenance. Oracle grouping uses the true compartment and does not evaluate automatic compartment discovery.
- This protocol reuses existing benchmarks. Independence from encoder training has not been established.

## Records and development

Each evaluation stores `run.json`, `run.log`, `metrics.json`, task manifests, instance and group OOF predictions, fold training records, confusion matrices and a success or failure marker. Run metadata includes the owner, full command, code commit, file hashes, input descriptor, task asset hashes, software versions and checkpoint identity. The read-only `runs` command lists separate directories to avoid concurrent writes to a shared table.

Version new labels, cohorts or folds in a new asset set and task branch. Preserve `reviewed81_v1`. For an embedding change alone, use register, inspect and run. Follow the project Git workflow, develop in separate worktrees and integrate by PR before updating the shared entry point.

```bash
python -m unittest fish2_downstream.test_controls -v
python -m fish2_downstream.verify_reference --rf-run /ABS/completed_rf_run --lr-run /ABS/completed_lr_run
```

See the [validation record](VALIDATION.md) and [fixed cell-type LR and RF benchmark](CELL_TYPE_LR_BENCHMARK_20261114.md).
