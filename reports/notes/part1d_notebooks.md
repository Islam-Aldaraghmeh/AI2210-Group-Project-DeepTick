# Part 1d: notebooks split

- `notebooks/experiment.ipynb`: tutorial for the `Experiment` class (config, run, predict, `change_setting`, `run_variants`, one stage at a time). Trains only the baselines and writes to `outputs/tutorial`, about 2 min. Your three scratch cells were removed.
- `notebooks/ablations.ipynb`: runs `configs/ablations.json`, then the change against the main run and the seed noise.
- `notebooks/results.ipynb`: tuning, main comparison, training curves, noise, error analysis, final test.
- `configs/experiment.json` now has every model on, so `python -m src.experiment --config configs/experiment.json` is the main comparison.
