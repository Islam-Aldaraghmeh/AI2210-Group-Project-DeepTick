# DeepTick: EventFlow next-event prediction

Code for the AI2210 group project. One pipeline cleans the EventFlow histories, builds the features, trains the baselines, a gradient-boosted tree, a GRU and a Transformer, and scores every model with multiclass log loss. A second part rolls the deep models out as event generators and checks the rollouts against real continuations.

## Report

We included our report (DeepTick_Report.pdf) in the repository for ease of access.

## Setup

Python 3.12. Dependencies are in `pyproject.toml`, pinned in `uv.lock`.

```
uv sync                      # or: pip install -e .
```

Put the three raw csv files in `AI2210_EventFlow_Dataset/` at the repo root:

```
AI2210_EventFlow_Dataset/eventflow_train.csv
AI2210_EventFlow_Dataset/eventflow_test.csv
AI2210_EventFlow_Dataset/eventflow_test_labels.csv
```

Run every command from the repo root. With `uv`, prefix commands with `uv run`, or activate `.venv` first.

## Reproduce the reported results

The main comparison, the noise check and the final test are run from `notebooks/results.ipynb`, the ablations from `notebooks/ablations.ipynb`. Run `results.ipynb` first: tuning, main comparison, noise, then the ablations notebook, then the error analysis and the final test cells. The tuned settings are already in the train configs, so the tuning cells can be skipped.

The same runs from a terminal:

```
python -m src.experiment --config configs/experiment.json                                   # main comparison, val only
python -m src.experiment --config configs/experiment.json --variants configs/ablations.json  # ablation rows, about 1 h
```

Every run appends its rows to `reports/results.csv` under its run name. Runs already there are skipped, so a run can be interrupted and continued. To redo a run, delete its rows first. Trained models go to `outputs/experiment/<run_name>/`, training logs to `reports/<run_name>/`.

The final scores on the provided test set, with the per-sequence probabilities of every model, are in `reports/final/`. The seed is fixed in the configs, so a rerun gives the same numbers up to the usual floating-point and backend differences.

## Reproduce the generation analysis

Section 4.4 of the brief. The generators only see the event type, because an invented event has no sensor readings.

1. Train the event-only GRU and Transformer with the same pipeline:
   ```
   python -m src.experiment --config configs/generation_experiment.json --variants configs/generation_variants.json
   ```
2. Run `notebooks/generation.ipynb` top to bottom for the n-gram baseline generator and its diagnostics.
3. Run `notebooks/generation_deep.ipynb` for the deep generators, the example rollouts and the diagnostics table in the report.
4. Run `notebooks/generation_experiments.ipynb` for the extra checks: seed noise, controls, streaks, memorization, nearest training sequence, failure modes.

Settings are in `configs/generate.json`, `configs/generate_deep.json` and `configs/generate_experiments.json`. All generation tables land in `reports/generation/`.

## Where things are

| Path | What |
| --- | --- |
| `src/experiment.py` | Runs the whole pipeline from one config: split, clean, featurize, train, score |
| `src/Preprocessing/` | Machine-level split and data cleaning (spike clipping, imputation) |
| `src/Feature_Engineering/` | Feature builders for the tree and the deep models. Every feature we tried is still there, the configs switch them on and off |
| `src/Models/` | Baselines, tree, GRU, Transformer |
| `src/Training/` | Training and tuning loops |
| `src/Evaluation/` | Scoring and error analysis |
| `src/Generation/` | Event-only generators, rollouts and diagnostics |
| `src/Unit_Tests/` | Tests for the generation code, run with `pytest src/Unit_Tests` |
| `configs/` | One json per stage and per model |
| `notebooks/` | `experiment.ipynb` is a short tutorial of the pipeline, `feature_analysis.ipynb` the feature exploration, the rest are the reported runs |
| `reports/results.csv` | Experiment log: every reported run, model and split with its metrics |
| `reports/final/` | Final test predictions and training logs |
| `reports/generation/` | Generation diagnostics and example rollouts |
| `reports/data_quality_report.pdf` | Data quality findings |

## Team

DeepTick: Islam Aldaraghmeh, Mohamed Maher, Teya Chobanova.

## AI use

All planning, decision making, and code structure was done by us. AI was only used to implement or continue/extend our hand written code following a plan we manually designed.
