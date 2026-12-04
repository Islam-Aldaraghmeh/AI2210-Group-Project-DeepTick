# Part 1c: resumable runs with progress

- `run_variants` in `src/experiment.py` runs a dict of variants and skips any run name already in `results.csv`. Interrupting loses only the run in progress. To redo a run, delete its rows first.
- Progress lines: `[3/13] row4_no_window_counts: started at 14:02` / `done in 6.1 min`, `training gru`, `Epoch 4/20`, `trial 5/20`.
- Terminal: `python -m src.experiment --config configs/experiment.json --variants configs/ablations.json`.
- `notebooks/experiment.ipynb` "Reported runs" cells (tuning, main, noise, ablations) all use it. `notebooks/test.ipynb` checks that a second call trains nothing.
- **Tree training log**: `train_models` now keeps the tree's train/val log loss per `log_every` rounds, saved as `reports/<run_name>/tree_training_log.csv`. The training-curves cell in `experiment.ipynb` plots gru, transformer and tree.
