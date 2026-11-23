import argparse
import pandas as pd
import json
import time
import joblib
from pathlib import Path
from src.utils import split_siblings, compute_log_loss, select_xy
from src.Models.baselines import ClassFrequency, RepeatLast, ExponentialSmoothing, LastEvents, Logistic


def make_baseline(name, settings, encoders, config):
    """an unfitted baseline, picked by its settings or its name"""
    n_classes = len(config["events"])
    if "n_events" in settings:
        return LastEvents(settings["n_events"], settings["smoothing"], n_classes)
    if "C" in settings:
        return Logistic(settings, encoders["linear"])
    if name == "class_frequency":
        return ClassFrequency(n_classes)
    if name == "repeat_last_event":
        return RepeatLast(config["events"])
    if name == "exponential_smoothing":
        return ExponentialSmoothing(config["events"], config["smallest_prob"])
    raise ValueError(f"unknown baseline: {name}")


def train_baseline(name, train, val, encoders, config):
    """fits one baseline and scores it on train and val"""
    X_train, y_train = train
    X_val, y_val = val
    start = time.time()
    model = make_baseline(name, config["baselines"][name], encoders, config)
    model.fit(X_train, y_train)

    scores = {
        "name": name,
        "train_log_loss": round(compute_log_loss(model.predict(X_train), y_train, config["smallest_prob"]), 4),
        "val_log_loss": round(compute_log_loss(model.predict(X_val), y_val, config["smallest_prob"]), 4),
        "train_rows": len(y_train),
        "val_rows": len(y_val),
        "seconds": round(time.time() - start, 1),
        }
    return model, scores


def build_baselines(train, val, encoders, config):
    """fits every baseline switched on in the config"""

    models = {}
    rows = []
    for name, settings in config["baselines"].items():
        if not settings["use"]:
            continue
        models[name], scores = train_baseline(name, train, val, encoders, config)
        print(f"{name}: train {scores['train_log_loss']:.4f} | val {scores['val_log_loss']:.4f}")
        rows.append(scores)

    out = {
        "models": models,
        "log": pd.DataFrame(rows),
        }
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

    out = build_baselines(train, val, encoders, config)

    for name, model in out["models"].items():
        joblib.dump(model, output_dir / f"{name}.joblib")
    out["log"].to_csv(output_dir / "baselines_log.csv", index=False)
