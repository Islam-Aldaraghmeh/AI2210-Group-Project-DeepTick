# Islam: deep models and the Experiment class

**Goal:** two tuned deep models, and one class that runs the whole pipeline from a single config and reports every model's score.

## You already have

| File | What it gives you |
|---|---|
| `src/Feature_Engineering/featurize_DL.py` | featurized splits and `DL_artifacts/` |
| `src/Training/train_DL.py` | `DLTrainer` (optimizer and epoch loop only) |
| `src/Evaluation/evaluate.py` | `evaluate(model, data, config)` |

## Create

| File | Contents |
|---|---|
| `src/Models/gru.py` | `GRU` class with `predict(featurized_df)` → 14 probabilities per row |
| `src/Models/transformer.py` | `Transformer` class, same `predict` |
| `src/Training/dataset_DL.py` | `build_loader(data, config)`: featurized rows → padded sequence batches |
| `src/Training/train_DL.py` | add `train_DL(train, val, artifacts, config)` → `out = {"model", "training_log"}` |
| `src/Training/tune_DL.py` | `tune_DL(train, val, artifacts, config, eval_config)`, same shape as Maher's `tune_ML` |
| `src/experiment.py` | `Experiment(config)` with `run()` |
| `configs/experiment.json` | data path, which stages to run, path to each stage's config, which models |
| `configs/tune_DL.json` | `seed`, `n_trials`, a range for every tuned setting |

`Experiment.run()` does this:

1. Split, clean, featurize (ML and DL).
2. Train every model listed in the config.
3. Evaluate each on val and test.
4. Write `results.csv`: one row per model and split, with all metrics.

## Rules

- A model never sees events after the row it predicts for.
- Pick models by the `evaluate` log loss on val. Test is reported once, at the end.
- Seed 1.
- Style: `CONTRACT.md`.

## Done when

- One command runs `Experiment` from the raw CSV to `results.csv`.
- Both deep models beat the logistic baseline on val.
- `results.csv` and the tuning trials are committed under `reports/`.
