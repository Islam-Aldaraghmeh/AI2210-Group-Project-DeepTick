import time
import numpy as np
import pandas as pd
from pathlib import Path


def split_siblings(train_path):
    train_path = Path(train_path)
    if not train_path.stem.endswith("_train"):
        raise ValueError(f"expected a file ending in _train, got {train_path.name}")
    prefix = train_path.stem.removesuffix("_train")
    paths = {name: train_path.with_name(f"{prefix}_{name}{train_path.suffix}") for name in ["train", "val", "test"]}
    return paths, prefix


def timed(function):
    """put @timed above a slow function to print how long it took"""

    def wrapper(*args, **kwargs):
        start = time.time()
        result = function(*args, **kwargs)
        print(f"{function.__name__} took {time.time() - start:.1f}s")
        return result

    return wrapper


def encode_events(events, event_names):
    """event names to codes 0..13, in the order of the config list"""
    codes = {name: i for i, name in enumerate(event_names)}
    return events.map(codes).to_numpy().astype(int)


def compute_log_loss(probs, y, smallest_prob):
    """mean of minus log of the probability given to the true next event"""
    assert np.allclose(probs.sum(axis=1), 1), "every row of probabilities must sum to 1"
    true_probs = probs[np.arange(len(y)), y]
    # a probability of 0 would give log(0)
    return float(-np.log(np.clip(true_probs, smallest_prob, 1)).mean())


def select_xy(data):
    """features X and target codes y, the last row of a sequence has no target"""
    data = data[data["target"].notna()]
    X = data.drop(columns=["sequence_id", "event_index", "target"])
    y = data["target"].to_numpy().astype(int)
    return X, y


def split_columns(X):
    """text and number columns, the models encode them differently"""
    is_number = [pd.api.types.is_numeric_dtype(X[col]) for col in X.columns]
    text_cols = [col for col, number in zip(X.columns, is_number) if not number]
    number_cols = [col for col, number in zip(X.columns, is_number) if number]
    return text_cols, number_cols


def join_events(X, n_events):
    """the last n events joined into one key, like RECOVERY|TEMP_WARNING"""
    key = X["event_1"].astype(str)
    for k in range(2, n_events + 1):
        key = key + "|" + X[f"event_{k}"].astype(str)
    return key.to_numpy()


def count_next_events(key, y, smoothing, n_classes):
    """probability of each next event after every key, add-smoothed so none is 0"""
    counts = pd.crosstab(key, y)
    # a next event that never appeared still needs its column
    counts = counts.reindex(columns=range(n_classes), fill_value=0)
    totals = counts.sum(axis=1)
    return (counts + smoothing).div(totals + smoothing * n_classes, axis=0)
