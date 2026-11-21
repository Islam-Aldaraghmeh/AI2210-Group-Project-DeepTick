# Trains the simple baselines that the ML model has to beat, saves each one as <name>.joblib.
# Run from the repo root:
# python -m src.ML_Pipeline.build_baselines --data_root_path <featurized folder>
#     --config_path configs/build_baselines.json --output_path <folder>
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils import (
    EVENTS,
    compute_log_loss,
    encode_events,
    load_config,
    load_train_val,
    parse_paths,
    split_columns,
)


def compute_class_shares(y: np.ndarray) -> np.ndarray:
    return np.bincount(y, minlength=len(EVENTS)) / len(y)


def join_events(X: pd.DataFrame, n_events: int) -> np.ndarray:
    """The last n events joined into one key, like RECOVERY|TEMP_WARNING."""
    key = X["event_1"].astype(str)
    for k in range(2, n_events + 1):
        key = key + "|" + X["event_" + str(k)].astype(str)
    return key.to_numpy()


def count_next_events(key: np.ndarray, y: np.ndarray, smoothing: float) -> pd.DataFrame:
    # one row per key, one column per next event, each cell is a count
    counts = pd.crosstab(key, y)
    # a next event that never appeared still needs its column
    counts = counts.reindex(columns=range(len(EVENTS)), fill_value=0)
    totals = counts.sum(axis=1)
    # add-smoothing, so no event ever gets a chance of 0
    shares = (counts + smoothing).div(totals + smoothing * len(EVENTS), axis=0)
    return shares


class ClassFrequency:
    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.shares = compute_class_shares(y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(self.shares, (len(X), 1))


class RepeatLast:
    """The current event comes again, as often as it did in training."""

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        current = encode_events(X["event_1"])
        self.repeat_share = np.mean(current == y)
        self.shares = compute_class_shares(y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        current = encode_events(X["event_1"])
        rows = np.arange(len(X))
        probs = np.tile(self.shares, (len(X), 1))
        # the other 13 events share what is left, in their training proportions
        probs[rows, current] = 0
        probs = probs / probs.sum(axis=1, keepdims=True) * (1 - self.repeat_share)
        probs[rows, current] = self.repeat_share
        return probs


class ExponentialSmoothing:
    """The smoothed event shares from featurize, mixed with the class shares."""

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.columns = []
        for event in EVENTS:
            self.columns.append("smoothed_" + event.lower())
        self.shares = compute_class_shares(y)
        # try each mix and keep the one with the lowest training log loss
        best_loss = None
        for mix in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            self.mix = mix
            loss = compute_log_loss(self.predict_proba(X), y)
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_mix = mix
        self.mix = best_mix
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        smoothed = X[self.columns].to_numpy()
        return (1 - self.mix) * smoothed + self.mix * self.shares


class LastEvents:
    """What came next after the same last n events in training."""

    def __init__(self, n_events: int, smoothing: float):
        self.n_events = n_events
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.table = count_next_events(join_events(X, self.n_events), y, self.smoothing)
        self.shares = compute_class_shares(y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        keys = join_events(X, self.n_events)
        # a key that is not in the table comes back as a row of NaN
        # copy, because pandas can give back a read-only array
        probs = self.table.reindex(keys).to_numpy().copy()
        is_unseen = np.isnan(probs[:, 0])
        probs[is_unseen] = self.shares
        return probs


def make_logistic(X: pd.DataFrame, settings: dict) -> Pipeline:
    text_cols, number_cols = split_columns(X)
    # logistic regression cannot take NaN, and needs numbers on the same scale
    numbers = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    prepare = ColumnTransformer(
        [
            ("categories", OneHotEncoder(handle_unknown="ignore"), text_cols),
            ("numbers", numbers, number_cols),
        ]
    )
    model = LogisticRegression(C=settings["C"], max_iter=settings["max_iter"])
    return Pipeline([("prepare", prepare), ("model", model)])


def make_baseline(entry: dict, X: pd.DataFrame):
    if entry["type"] == "class_frequency":
        return ClassFrequency()
    if entry["type"] == "repeat_last":
        return RepeatLast()
    if entry["type"] == "exponential_smoothing":
        return ExponentialSmoothing()
    if entry["type"] == "last_events":
        return LastEvents(entry["n_events"], entry["smoothing"])
    if entry["type"] == "logistic":
        return make_logistic(X, entry)
    raise ValueError("unknown baseline type: " + entry["type"])


def train_baseline(entry: dict, train: tuple, val: tuple) -> tuple:
    X_train, y_train = train
    X_val, y_val = val
    start = time.time()
    model = make_baseline(entry, X_train)
    model.fit(X_train, y_train)
    train_loss = compute_log_loss(model.predict_proba(X_train), y_train)
    val_loss = compute_log_loss(model.predict_proba(X_val), y_val)
    row = {
        "name": entry["name"],
        "type": entry["type"],
        "train_log_loss": round(train_loss, 4),
        "val_log_loss": round(val_loss, 4),
        "train_rows": len(y_train),
        "val_rows": len(y_val),
        "seconds": round(time.time() - start, 1),
    }
    return model, row


def main():
    args = parse_paths("Train the baseline models.")
    cfg = load_config(args.config_path)
    train, val = load_train_val(args.data_root_path, cfg)
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in cfg["baselines"]:
        model, row = train_baseline(entry, train, val)
        joblib.dump(model, output / (entry["name"] + ".joblib"))
        print(entry["name"], "train log loss:", row["train_log_loss"], "val:", row["val_log_loss"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / "baselines_log.csv", index=False)


if __name__ == "__main__":
    # run main from the imported module, so the saved models can be loaded by other scripts
    from src.ML_Pipeline.build_baselines import main as run

    run()
