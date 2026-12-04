import argparse
import pandas as pd
import json
import random
import time
import torch
from pathlib import Path
from src.utils import split_siblings
from src.Training.train_DL import train_DL
from src.Evaluation.evaluate import evaluate


def draw_settings(choices, rng):
    """one random pick from the list of values of every setting"""
    return {name: rng.choice(values) for name, values in choices.items()}


def tune_DL(train, val, artifacts, config, eval_config):
    """random search, keeps the model with the lowest val log loss from evaluate"""

    # Read config
    seed = config["seed"]
    n_trials = config["n_trials"]
    fixed = config["fixed"]
    choices = config["choices"]

    rng = random.Random(seed)

    rows = []
    best_loss = float("inf")
    for trial in range(1, n_trials + 1):
        training = draw_settings(choices["training"], rng)
        model = draw_settings(choices["model"], rng)
        train_config = {**fixed, **training, "model": {**fixed["model"], **model}}

        start = time.time()
        result = train_DL(train, val, artifacts, train_config)
        trained_model = result["model"]
        training_log = result["training_log"]
        # evaluate scores only the history lengths the official test has, the training log scores all
        loss = evaluate(trained_model, val, eval_config)["log_loss"].iloc[0]

        rows.append({"trial": trial, **training, **model, "val_log_loss": loss, "seconds": time.time() - start})
        print(f"trial {trial}/{n_trials}: val {loss:.4f}")

        if loss < best_loss:
            best_loss = loss
            best_model = trained_model
            best_settings = train_config
            best_training_log = training_log

    out = {
        "best_model": best_model,
        "training_log": best_training_log,
        "best_settings": best_settings,
        "trials": pd.DataFrame(rows),
        }

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", required=True)
    parser.add_argument("--artifacts_dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--eval_config", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    artifacts_dir = Path(args.artifacts_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r") as f:
        config = json.load(f)
    with open(args.eval_config, "r") as f:
        eval_config = json.load(f)

    # test is never read here
    paths, _ = split_siblings(args.train_path)
    train = pd.read_csv(paths["train"])
    val = pd.read_csv(paths["val"])
    artifacts = {name: pd.read_csv(artifacts_dir / f"{name}.csv") for name in ["classes", "feature_columns"]}

    out = tune_DL(train, val, artifacts, config, eval_config)

    name = config["fixed"]["model"]["name"]
    torch.save(out["best_model"], output_dir / f"{name}.pt")
    out["training_log"].to_csv(output_dir / f"{name}_training_log.csv", index=False)
    out["trials"].to_csv(output_dir / f"{name}_tuning_trials.csv", index=False)
    # the best settings are a full train_DL config, ready to copy into configs/
    with open(output_dir / f"{name}_best_settings.json", "w") as f:
        json.dump(out["best_settings"], f, indent=4)
