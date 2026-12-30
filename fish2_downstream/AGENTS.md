# Using the Fish2 downstream task runner

Read [README.md](README.md) and [history.json](history.json) first to identify the protocol version. Run research jobs on server 113 using the project's configured SSH connection. Follow the parent AGENTS.md and the git-collaboration skill.

- The supported tasks are `compartment` and `cell_type`. By default, keep the research scope, hyperparameters, encoders, labels and folds fixed.
- Run `tasks` and `inspect` before `run`. Map new embeddings strictly by `record_id`. A `body_id` identifies a neuron, so it cannot serve as a mitochondrial instance ID. Never silently subset the cohort.
- The compartment default uses 5,059 QC-passing axonal and dendritic instances. Fit a separate classifier per cell type and aggregate by body and true compartment (oracle grouping).
- The cell-type default pools all 5,568 instances from six classes for RF or LR and aggregates by body. Splitting training by ground-truth cell type would reveal the target.
- Use only embedding values or the declared 22 handcrafted measurements as features. Exclude identifiers, labels, fold assignments and provenance. Fit the LR scaler on its training fold only.
- Set `owner` to the operator and `name` to the experiment identifier. Keep the unique output directory for each run. Preserve earlier results and other users' work.
- For a new checkpoint, verify the architecture, preprocessing, encoder stage and matching exporter before generating a plan. The example exporter is a template.
- Test the original exporter on a small sample for identity, shape, finite values and determinism before a full export. Use an exclusively idle GPU. Do not share a busy device automatically, resume training or continue optimization.
- Both `run` and `inspect` are CPU-only. Use a GPU only for an explicitly requested checkpoint export.
- Keep the shared execution worktree committed. Develop changes in a separate task branch and worktree. Preserve existing edits, test and commit the changes, and push to the verified fork. Integrate changes to shared main through review.
- Report output paths, actual representation and checkpoint, protocol version, instance and body counts, code revision and checks performed. Report only completed validations.
