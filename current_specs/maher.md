# Maher: tune the tree model, plan the experiments, start the report

Three tasks, in this order.

# Task 1: tune the tree model

**Goal:** the best classical model we can get, chosen by validation log loss.

NOTE: I reimplemented your tree model as a class.

## You already have

| File | What it gives you |
|---|---|
| `src/Models/gbdt.py` | `GBDT` class with `fit` and `predict` |
| `src/Training/train_ML.py` | `train_ML(train, val, encoders, config)` |
| `src/Evaluation/evaluate.py` | `evaluate(model, data, config)`, returns `log_loss` |

## Create

| File | Contents |
|---|---|
| `src/Training/tune_ML.py` | `tune_ML(train, val, encoders, config, eval_config)` |
| `configs/tune_ML.json` | `seed`, `n_trials`, a range for every setting in `train_ML.json` → `model` |

`tune_ML` does this:

1. Draw `n_trials` random settings from the ranges.
2. For each one, call `train_ML`, then `evaluate` on val.
3. Return `out = {"best_model", "best_settings", "trials"}`.

Run from the command line, it writes `ML_tuning_trials.csv` (one row per trial: settings, val log loss, seconds) and `ML_best_settings.json`.

## Rules

- Pick the winner by the `evaluate` log loss, not the training log. They differ: `evaluate` scores only histories of 90 to 220 events.
- Never score on test while tuning.
- Seed 1.
- Style: `CONTRACT.md`.

## Done when

- `tune_ML.py` runs end to end from the command line.
- The trials file is committed under `reports/`.
- You can say which two settings mattered most and show the numbers.

# Task 2: plan the experiments

**Goal:** a list of every experiment the report needs, described in words. No code, no runs.

## Create

`reports/experiment_plan.md`: one table, one row per experiment.

| Column | Meaning |
|---|---|
| Question | what we want to learn, one sentence |
| Change | the one thing that differs from the final pipeline |
| Fixed | what stays the same |
| Models | which models it runs on |
| Config | the file and key that switches it |

## Must cover

| Topic | Example |
|---|---|
| Model comparison | baselines vs tree vs each deep model, same data |
| Feature groups | remove one group at a time |
| History length | model sees only the last 5, 20, 50 events |
| Sensors and time gaps | events only vs events plus each |
| Cleaning | spike clipping on and off, imputation on and off |
| Architecture | one component of a deep model switched off |

## Rules

- One change per experiment.
- Every experiment is scored with `evaluate` on val.
- If no config key can switch it, write "needs code" in the Config column.

## Done when

- The plan has 10 to 15 rows and Islam has reviewed it.

# Task 3: start the report

**Goal:** the report's skeleton, plus the two sections that don't need results.

## Create

`reports/report.md`

| Section | Now |
|---|---|
| Data understanding | write it, from `reports/data_quality_report.pdf` and `clean_data.py` |
| Feature design | write it: each feature group, why we expected it to help |
| Models | heading and one line per model |
| Tuning and validation | write the validation method, leave results empty |
| Results, ablations, error analysis | headings and empty tables matching the experiment plan |
| Generation | heading only, Teya fills it |

## Rules

- 5 to 8 pages in total. Write a page budget next to every heading.
- No number goes in unless it comes from a file under `reports/`.

## Done when

- The two written sections fit their page budget.
- Every empty table has its columns and row labels.
