import argparse
import pandas as pd
import json
import joblib
from pathlib import Path
from src.utils import split_siblings, compute_log_loss, select_xy, timed
from src.Models.gbdt import GBDT


def compute_training_curve(model, train, val, config):
    """train and val log loss every log_every rounds"""
    X_train, y_train = train
    X_val, y_val = val
    trees = model.pipeline.named_steps["model"]
    prepare = model.pipeline.named_steps["prepare"]

    # staged_predict_proba gives the probabilities after round 1, then round 2, and so on
    stages = zip(trees.staged_predict_proba(prepare.transform(X_train)), trees.staged_predict_proba(prepare.transform(X_val)))
    rows = []
    for round_number, (train_probs, val_probs) in enumerate(stages, start=1):
        if round_number % config["log_every"] == 0 or round_number == trees.n_iter_:
            rows.append({
                "round": round_number,
                "train_log_loss": round(compute_log_loss(train_probs, y_train, config["smallest_prob"]), 4),
                "val_log_loss": round(compute_log_loss(val_probs, y_val, config["smallest_prob"]), 4),
                })
    return pd.DataFrame(rows)


@timed
def train_ML(train, val, encoders, config):
    """trains the tree model and logs its train and val loss per round"""

    model = GBDT(config["model"], config["seed"], encoders["tree"]).fit(*train)

    out = {
        "model": model,
        "training_log": compute_training_curve(model, train, val, config),
        }

    last = out["training_log"].iloc[-1]
    print(f"train: {last['train_log_loss']:.4f} | val: {last['val_log_loss']:.4f}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", required=True)
    parser.add_argument("--encoders_path", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r") as f:
        config = json.load(f)

    paths, _ = split_siblings(args.train_path)
    train = select_xy(pd.read_csv(paths["train"]))
    val = select_xy(pd.read_csv(paths["val"]))
    encoders = joblib.load(args.encoders_path)

    out = train_ML(train, val, encoders, config)

    joblib.dump(out["model"], output_dir / "ML_Model.joblib")
    out["training_log"].to_csv(output_dir / "ML_Model_training_log.csv", index=False)
