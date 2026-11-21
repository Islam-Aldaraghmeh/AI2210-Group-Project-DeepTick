# Shared code for the pipeline scripts (draft by Maher)
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ["train", "val", "test"]
# alphabetical, this is also the column order of every predict_proba
EVENTS = [
    "COMPONENT_REPLACED",
    "CONTROL_ALERT",
    "COOLING_ACTIVATED",
    "COOLING_FAULT",
    "EMERGENCY_STOP",
    "LOAD_DECREASE",
    "LOAD_INCREASE",
    "MAINTENANCE_CHECK",
    "PRESSURE_WARNING",
    "RECOVERY",
    "ROUTINE_CHECK",
    "SENSOR_RESET",
    "TEMP_WARNING",
    "VIBRATION_WARNING",
]
NOT_FEATURES = ["sequence_id", "event_index", "next_event"]
SMALLEST_PROB = 1e-15


def parse_paths(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data_root_path", required=True)
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--output_path", required=True)
    return parser.parse_args()


def load_config(path) -> dict:
    with open(path) as f:
        return json.load(f)


def find_split_files(folder) -> dict:
    """The csv files of a folder, keyed by the last part of their name: train, val or test."""
    files = {}
    for path in sorted(Path(folder).glob("*.csv")):
        split = path.stem.split("_")[-1]
        if split in SPLITS:
            files[split] = path
    return files


def timed(function):
    """Put @timed above a function to print how long it took."""

    def wrapper(*args, **kwargs):
        start = time.time()
        result = function(*args, **kwargs)
        print(function.__name__, "took", round(time.time() - start, 1), "s")
        return result

    return wrapper


def encode_events(events: pd.Series) -> np.ndarray:
    codes = {}
    for i, event in enumerate(EVENTS):
        codes[event] = i
    return events.map(codes).to_numpy().astype(int)


def compute_log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    assert np.allclose(probs.sum(axis=1), 1), "every row of probabilities must sum to 1"
    # the chance each row gave to its true next event
    true_probs = probs[np.arange(len(y)), y]
    # a chance of 0 would give log(0)
    true_probs = np.clip(true_probs, SMALLEST_PROB, 1)
    return float(-np.log(true_probs).mean())


def compute_class_log_loss(probs: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, event in enumerate(EVENTS):
        is_event = y == i
        loss = compute_log_loss(probs[is_event], y[is_event])
        rows.append({"event": event, "rows": int(is_event.sum()), "log_loss": loss})
    return pd.DataFrame(rows)


def select_history_rows(df: pd.DataFrame, rows: dict) -> pd.DataFrame:
    # row i of a machine ends a history of i + 1 events
    history = df["event_index"] + 1
    is_long_enough = history >= rows["min_history"]
    is_short_enough = history <= rows["max_history"]
    # the last row of a machine has no next event to predict
    has_target = df["next_event"].notna()
    return df[is_long_enough & is_short_enough & has_target]


def split_features_target(df: pd.DataFrame) -> tuple:
    X = df.drop(columns=NOT_FEATURES)
    y = encode_events(df["next_event"])
    return X, y


def load_train_val(folder, cfg: dict) -> tuple:
    files = find_split_files(folder)
    train = pd.read_csv(files["train"])
    val = pd.read_csv(files["val"])
    shared = set(train["sequence_id"]) & set(val["sequence_id"])
    assert not shared, "some machines are in both train and val"
    train = split_features_target(select_history_rows(train, cfg["train_rows"]))
    val = split_features_target(select_history_rows(val, cfg["val_rows"]))
    return train, val


def split_columns(X: pd.DataFrame) -> tuple:
    """Text columns and number columns, because the models encode them differently."""
    text_cols = []
    number_cols = []
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            number_cols.append(col)
        else:
            text_cols.append(col)
    return text_cols, number_cols
