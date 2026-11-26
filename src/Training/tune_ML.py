# Tunes the tree model with a random search. Keeps the settings with the lowest val log loss.
# Run from the repo root:
# python -m src.Training.tune_ML --train_path <featurized train csv>
#     --encoders_path <encoders joblib> --config configs/tune_ML.json
#     --eval_config configs/evaluate_config.json --output_dir <folder>
# Takes:
# - train_path: the featurized train csv. The script finds the val csv in the same folder.
# - encoders_path: the encoders that featurize_ML fitted on the train split.
# - config: the seed, the number of trials and a range for each tree setting.
# - eval_config: the history lengths that evaluate scores (90 to 220 events).
# - output_dir: the folder for the output files. The script makes the folder if it is missing.
# Returns:
# - ML_tuning_trials.csv: one row for each trial, with the settings, val log loss and seconds.
# - ML_best_settings.json: the settings of the trial with the lowest val log loss.
# - The script does not read the test csv.
import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from src.utils import split_siblings, select_xy
from src.Training.train_ML import train_ML
from src.Evaluation.evaluate import evaluate


def draw_settings(ranges, rng):
    """Draws one random value for each tree setting, in its range from the config.
    Input: the ranges and a random generator. Output: a dict with one value for each setting."""
    settings = {}
    for name, r in ranges.items():
        # use a log scale for learning rate and leaf size, because their effect is in ratios
        if r["log"]:
            value = float(np.exp(rng.uniform(np.log(r["low"]), np.log(r["high"]))))
        else:
            value = float(rng.uniform(r["low"], r["high"]))
        if r["int"]:
            value = int(round(value))
        else:
            value = round(value, 4)
        settings[name] = value
    return settings


def tune_ML(train, val, encoders, config, eval_config):
    """Trains one tree for each trial. Keeps the tree with the lowest val log loss from evaluate.
    Input: the train and val tables, the encoders, the config and the eval config.
    Output: out, with best_model, best_settings and the table of trials."""

    rng = np.random.default_rng(config["seed"])
    train_xy = select_xy(train)
    val_xy = select_xy(val)

    rows = []
    best_loss = None
    for trial in range(1, config["n_trials"] + 1):
        settings = draw_settings(config["ranges"], rng)
        train_config = {
            "seed": config["seed"],
            "smallest_prob": config["smallest_prob"],
            "log_every": config["log_every"],
            "model": settings,
        }
        start = time.time()
        model = train_ML(train_xy, val_xy, encoders, train_config)["model"]
        # evaluate scores only histories of 90 to 220 events, as the official test does
        loss = evaluate(model, val, eval_config)["log_loss"].iloc[0]
        seconds = round(time.time() - start, 1)
        print("trial", trial, settings, "val log loss:", round(loss, 4), "seconds:", seconds)

        row = {"trial": trial}
        row.update(settings)
        row["val_log_loss"] = round(loss, 4)
        row["seconds"] = seconds
        rows.append(row)

        if best_loss is None or loss < best_loss:
            best_loss = loss
            best_model = model
            best_settings = settings

    out = {
        "best_model": best_model,
        "best_settings": best_settings,
        "trials": pd.DataFrame(rows),
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", required=True)
    parser.add_argument("--encoders_path", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--eval_config", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    # step 1: read the paths and the two configs
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r") as f:
        config = json.load(f)
    with open(args.eval_config, "r") as f:
        eval_config = json.load(f)

    # step 2: read only train and val. Do not use the test split for tuning

    paths, _ = split_siblings(args.train_path)
    train = pd.read_csv(paths["train"])
    val = pd.read_csv(paths["val"])
    encoders = joblib.load(args.encoders_path)

    # step 3: run all trials
    out = tune_ML(train, val, encoders, config, eval_config)

    # step 4: save the trials and the best settings

    out["trials"].to_csv(output_dir / "ML_tuning_trials.csv", index=False)
    with open(output_dir / "ML_best_settings.json", "w") as f:
        json.dump(out["best_settings"], f, indent=4)
    print("best settings:", out["best_settings"])
