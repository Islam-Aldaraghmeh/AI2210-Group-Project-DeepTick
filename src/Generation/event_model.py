import numpy as np
import pandas as pd
from src.utils import compute_log_loss, encode_events, timed


def make_context_pairs(data: pd.DataFrame, events: list, n_context: int):
    """the last n_context events as one code, and the event that followed"""
    ordered = data.sort_values(["sequence_id", "event_index"])
    codes = encode_events(ordered["event_type"], events)
    position = ordered.groupby("sequence_id").cumcount().to_numpy()
    is_last = ordered["sequence_id"].ne(ordered["sequence_id"].shift(-1)).to_numpy()
    # most recent event has weight 1, so a shorter context is the code modulo a power
    context = sum(np.roll(codes, lag) * len(events) ** lag for lag in range(n_context))
    # rolled values wrap around the array, so keep rows with a full context and a next event
    is_valid = (position >= n_context - 1) & ~is_last
    return context[is_valid], np.roll(codes, -1)[is_valid]


def count_transitions(context: np.ndarray, next_code: np.ndarray, n_contexts: int, n_classes: int):
    """how often each event followed each context"""
    flat = np.bincount(context * n_classes + next_code, minlength=n_contexts * n_classes)
    return flat.reshape(n_contexts, n_classes)


def build_tables(context: np.ndarray, next_code: np.ndarray, n_classes: int, order: int, smoothing: float):
    """next-event probabilities for every context length up to order, each smoothed towards the shorter one"""
    tables = [(np.bincount(next_code, minlength=n_classes) / len(next_code))[None, :]]
    for length in range(1, order + 1):
        n_contexts = n_classes**length
        counts = count_transitions(context % n_contexts, next_code, n_contexts, n_classes)
        # dropping the oldest event of a context gives its parent in the shorter level
        parent = np.arange(n_contexts) % n_classes ** (length - 1)
        tables.append((counts + smoothing * tables[-1][parent]) / (counts.sum(axis=1, keepdims=True) + smoothing))
    return tables


class EventModel:
    """next event from the last few events, smoothed towards shorter histories"""

    def __init__(self, config: dict):
        self.events = config["events"]
        self.settings = config["model"]
        self.smallest_prob = config["smallest_prob"]

    @timed
    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        n_classes = len(self.events)
        n_context = max(self.settings["orders"])
        train_context, train_next = make_context_pairs(train, self.events, n_context)
        val_context, val_next = make_context_pairs(val, self.events, n_context)
        rows = []
        for order in self.settings["orders"]:
            for smoothing in self.settings["smoothings"]:
                tables = build_tables(train_context, train_next, n_classes, order, smoothing)
                probs = tables[order][val_context % n_classes**order]
                loss = compute_log_loss(probs, val_next, self.smallest_prob)
                rows.append({"order": order, "smoothing": smoothing, "val_log_loss": loss})
        # val only picks the settings, the counts come from train
        self.search = pd.DataFrame(rows).sort_values("val_log_loss", ignore_index=True)
        best = self.search.iloc[0]
        self.order = int(best["order"])
        self.smoothing = float(best["smoothing"])
        self.val_log_loss = float(best["val_log_loss"])
        self.tables = build_tables(train_context, train_next, n_classes, self.order, self.smoothing)
        return self

    def predict(self, events: np.ndarray) -> np.ndarray:
        """probability of each event after one history, or one row per history in a batch"""
        histories = np.atleast_2d(np.asarray(events, dtype=int))
        # a history shorter than the context falls back to the table of its own length
        length = min(histories.shape[1], self.order)
        recent = histories[:, histories.shape[1] - length :][:, ::-1]
        code = (recent * len(self.events) ** np.arange(length)).sum(axis=1)
        probs = self.tables[length][code]
        return probs[0] if np.ndim(events) == 1 else probs
