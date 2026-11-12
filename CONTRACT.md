# Team Contract: EventFlow Repo

We agree to write code that a tired teammate can read at 2am without asking an AI to explain it.

---

## 1. The golden rule

**Don't commit code you can't explain line by line.**
40% of our grade is an individual oral exam on the *whole* pipeline. Anything in the repo is fair game for any of us.

- AI tools are allowed (within course policy), but whoever commits the code owns it.
- If you used AI for something non-trivial, say so in the PR description. We disclose it in the report as required.
- Delete what you don't understand, then rewrite it smaller.

---

## 2. Functions and data

- Do the work inside functions and classes. Scripts only wire them together.
- **Functions are non-destructive.** Take inputs, return new objects. Never modify an argument in place.
  - No `inplace=True` in pandas. No `df[...] = ...` on a DataFrame you received as an argument (copy first).
  - No global mutable state. Pass things in explicitly.
- One function does one thing. If you need "and" to describe it, split it.
- Prefer plain functions. Only make a class when it actually holds state (a model, a dataset, a cache).
- No inheritance hierarchies "for later". Build what we need now.
- No magic numbers buried in code. Put them in the config (section 6).

---

## 3. Comments and docstrings

- **Max 20 words** per comment or docstring.
- Comments explain *why*, not *what*. The code already says what.
  - Bad: `# loop over sequences`
  - Good: `# test prefixes end before target, so drop last train event to match`
- No `Args:` / `Returns:` boilerplate on obvious functions. Good names and type hints do that job.
- No commented-out code. Git remembers it.
- No ASCII banners, emoji, or section-divider walls.

---

## 4. Files and structure

- Work in modular files grouped by purpose (data, features, models, training, generation, utils).
- **Soft limit ~300 lines per file.** If one file is much bigger than the rest, split it.
- **Notebooks are for exploration and plots only.** Reusable logic lives in `src/` and is imported.
- A notebook that produces a reported result must run top to bottom on a fresh kernel.

**Each big task gets its own folder in `src/`, and its notebook goes in `notebooks/`.**

- Put all the code for your task in one folder named after it, e.g. `src/Data Quality/`, `src/Feature Analysis/`.
- Don't add loose task files directly under `src/`. Only code that every task shares lives there.
- Your notebook goes in `notebooks/`, named after the task, e.g. `notebooks/feature_analysis.ipynb`. No notebooks inside `src/`.
- Your task's config goes in `configs/`, named after the task, e.g. `configs/data_quality.json`.
- Follow the layout below. Don't invent new top-level folders without agreeing on it first.

Repo layout:

```
AI2210_EventFlow_Dataset/   # original CSVs, never edited (gitignored)
src/
  Data Quality/             # one folder per big task
    data.py
    data_quality.py
    imputation.py
    plots_quality.py
  <Your Task>/              # your task's code goes here
configs/                    # one config per task or experiment
notebooks/                  # one notebook per task, EDA and figures
runs/                       # outputs (gitignored except the experiment log)
cache/                      # cached intermediate data (gitignored)
reports/                    # generated reports (gitignored)
experiment_log.csv          # one row per reported run
requirements.txt
```

---

## 5. Naming conventions

- Files and functions: `snake_case`. Classes: `PascalCase`. Constants: `UPPER_CASE`.
- Function names start with a verb: `load_sequences`, `build_gap_features`, `compute_log_loss`.
- Booleans read as questions: `is_valid`, `has_missing`, `use_sensor_features`.
- No vague names: `data2`, `temp`, `df_final_new`, `stuff`, `helper`.
- Short names (`i`, `x`) only inside tiny loops or math.
- **Run folders:** `runs/<YYYYMMDD-HHMM>_<task>_<model>_<tag>/`
  - `task` is one of: `eda`, `feat`, `train`, `tune`, `ablation`, `gen`, `final`
  - Example: `runs/20261110-1430_ablation_gru_no-time-gaps/`
- **Branches:** `<name>/<short-topic>`, e.g. `sara/gru-baseline`.

---

## 6. Every run produces two things

Every script that trains, evaluates, or generates writes into its own run folder:

1. **Results**: predictions, metrics, plots, model weights.
2. **`run_info.txt`**: enough to reproduce and trace the run back to its inputs:
   - command used and timestamp
   - git commit hash (and whether there were uncommitted changes)
   - full config / hyperparameters
   - random seed
   - input data files and their hashes
   - which split was used (train/val fold IDs)
   - runtime and final metrics

Use the shared helper in `utils.py` for this. Don't write your own version.

Runs that appear in the report also get **one row in `experiment_log.csv`** (run folder, model, key settings, val log loss, one-line note). If it's in the report, it's in the log.

---

## 7. Configs and reproducibility

- Hyperparameters live in config files, not hardcoded in scripts.
- Set seeds everywhere (Python, NumPy, PyTorch) from the config.
- Add any new dependency to `requirements.txt` in the same commit that uses it, with a pinned version.
- The README's "reproduce final result" commands must work from a fresh clone + the provided CSVs. Test this before deadline, on a teammate's machine.
- No hidden manual steps. If you did it by hand, script it.

---

## 8. Timing, metrics, caching

- Use the shared `@timed` decorator (in `utils.py`) for slow functions. It logs to the run, not just the console.
- Cache expensive steps (feature building, preprocessed tensors) to `cache/` (gitignored).
- **Cache keys must include the config and input data hash.** A stale cache silently giving wrong results is worse than no cache.
- Everything must still work after `rm -rf cache/`.

---

## 9. Data rules (these protect our grade)

- **Test labels are touched only for the final evaluation.** Never for training, tuning, feature selection, or model selection.
- Anything that learns from data (scalers, imputers, encoders, vocab, target stats) is **fit on the training split only**, then applied to val/test.
- Split by `sequence_id`, never by row. Validation prefixes should mimic test prefixes (cut mid-sequence, predict the next event).
- No future information when building a prediction. Features at step *t* use only events ≤ *t*.
- **No pretrained models, embeddings, or external data.** Everything trained from scratch.
- `data/raw/` is read-only. Derived data goes to `cache/` or a run folder.

---

## 10. Anti-slop checklist

Before opening a PR, check your code doesn't have:

- [ ] Functions longer than ~40 lines
- [ ] Wrapper functions that just call one other function
- [ ] `try/except` that swallows errors or prints and continues. Let it crash unless we can genuinely recover.
- [ ] Defensive checks for things that can't happen
- [ ] Unused imports, variables, parameters, or "might need later" code
- [ ] Print spam. One clear line per stage is enough.
- [ ] Copy-pasted blocks. Second time, consider a function. Third time, definitely.
- [ ] Config options nobody uses
- [ ] Comments that restate the code

---

## 11. Git workflow

- `main` always runs. Never push directly to it.
- One branch per feature or experiment. Keep PRs small (aim < 300 changed lines).
- **Every PR is reviewed by one teammate**, who must be able to explain it afterwards. This is our oral exam prep.
- Commit messages: imperative and specific. `Add time-gap features to GRU input`, not `updates` or `fix stuff`.
- Don't commit data, cache, model weights, or large outputs. Keep `.gitignore` current.
- Pull and rebase on `main` before opening a PR.

---

## 12. Communication

- Claim a task before starting it so we don't duplicate work.
- If you're stuck for more than a couple of hours, ask.
- Changes to shared code (`utils.py`, `data.py`, split logic, configs) get announced first. They affect everyone's results.
- Disagreements are settled by validation evidence, not by who argues longest.