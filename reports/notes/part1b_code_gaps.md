# Part 1b: code gaps before the runs

- **Every reported run is in the repo**: "Reported runs" section of `notebooks/experiment.ipynb` (tuning, main, noise seeds, ablations, final test). `run_ablation` is now `run_variant` in `src/experiment.py`, which also takes a `tune` list.
- **Final predictions**: with `provided_test` scored, `save_predictions` in `src/experiment.py` writes `reports/<run_name>/<model>_provided_test_predictions.csv` (sequence_id + 14 probabilities, 900 rows).
- **Error analysis**: `src/Evaluation/error_analysis.py` (`score_rows`, `loss_by_class`, `loss_by_history`, `confusion`). The scored-row mask moved to `select_scored` in `src/Evaluation/evaluate.py`, so both use the same rows. Bins: `history_bins` in `configs/evaluate_config.json`. Cells at the end of `experiment.ipynb`.
- **Results cells**: main table, training curves, noise spread, ablation deltas at the end of `experiment.ipynb`.
- **Row 10 fairness**: `batch_size` scaled by pieces per sequence (x37, x10, x4) in `configs/ablations.json`.
- **matplotlib** added to `pyproject.toml` / `uv.lock`, it was already used but never listed.
- Checked: all 13 ablations, tuning variant, predictions file and error analysis run in `notebooks/test.ipynb` (8 s, 11 s with the provided test).
