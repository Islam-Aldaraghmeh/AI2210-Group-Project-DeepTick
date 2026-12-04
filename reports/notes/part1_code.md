# Part 1: code

- **Run names in results.csv**: `run_name` in `configs/experiment.json`; `save_results` in `src/experiment.py` appends, a rerun replaces its own rows. Logs and tuning files go to `reports/<run_name>/`, models to `outputs/experiment/<run_name>/`. Default `evaluate_splits` is `["val"]`.
- **Last N events**: `model.last_n` in the DL configs. Training cuts sequences into pieces (`cut_pieces` in `src/Training/dataset_DL.py`), prediction uses windows (`predict_windows` in `src/Models/sequence_model.py`).
- **Positional embedding switch**: `model.use_position` in the transformer configs, used in `src/Models/transformer.py`.
- **Provided test as 4th split**: add `"provided_test"` to `evaluate_splits`. `load_splits` and `attach_labels` in `src/experiment.py`, label on each sequence's last row only.
- **Ablation loop**: entries in `configs/ablations.json`, `run_ablation` + `Experiment.change_setting` in `src/experiment.py`, loop at the end of `notebooks/experiment.ipynb`.
- **Smoke test**: `notebooks/test.ipynb`, whole pipeline on 300 sequences in ~10 s.
