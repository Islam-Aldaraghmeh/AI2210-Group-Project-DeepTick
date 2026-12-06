import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from src.Generation.diagnostics import compare_sequences, make_ngram_index
from src.Generation.event_model import build_tables, count_transitions, make_context_pairs
from src.Generation.generate import generate
from src.Generation.sequences import make_sequence_array
from src.utils import compute_log_loss, encode_events, timed


class GreedyModel:
    """puts all probability on the most likely event of another model"""

    def __init__(self, model):
        self.model = model

    def predict(self, events: np.ndarray) -> np.ndarray:
        probs = self.model.predict(events)
        return np.eye(probs.shape[-1])[probs.argmax(axis=-1)]


class MarginalModel:
    """the overall event shares, whatever the history"""

    def __init__(self, shares: np.ndarray):
        self.shares = shares

    def predict(self, events: np.ndarray) -> np.ndarray:
        return np.tile(self.shares, (len(events), 1))


def compute_run_lengths(codes: np.ndarray) -> np.ndarray:
    """length of every run of the same event, over all rollouts"""
    is_start = np.ones(codes.shape, dtype=bool)
    is_start[:, 1:] = codes[:, 1:] != codes[:, :-1]
    # every rollout starts a run, so no run crosses into the next rollout
    return np.diff(np.append(np.flatnonzero(is_start.ravel()), codes.size))


def compute_run_length_shares(codes: np.ndarray, max_length: int) -> np.ndarray:
    """share of runs of length 1 up to max_length, the last bucket also holds longer runs"""
    lengths = np.minimum(compute_run_lengths(codes), max_length)
    counts = np.bincount(lengths, minlength=max_length + 1)[1:]
    return counts / counts.sum()


def count_events_per_rollout(codes: np.ndarray, n_classes: int) -> np.ndarray:
    """how often each event occurs in each rollout, one row per rollout"""
    return np.stack([(codes == event).sum(axis=1) for event in range(n_classes)], axis=1)


def compute_dominant_shares(codes: np.ndarray, n_classes: int) -> np.ndarray:
    """per rollout, the share of its steps taken by its most common event"""
    return count_events_per_rollout(codes, n_classes).max(axis=1) / codes.shape[1]


def compute_dominant_events(codes: np.ndarray, n_classes: int) -> np.ndarray:
    """per rollout, the code of its most common event, a tie goes to the lower code"""
    return count_events_per_rollout(codes, n_classes).argmax(axis=1)


def collect_train_ngrams(train: pd.DataFrame, events: list, n: int) -> np.ndarray:
    """every n-gram of the training machines as a code, without the last window of each machine"""
    return np.unique(make_context_pairs(train, events, n)[0])


def compute_novel_share(codes: np.ndarray, known: np.ndarray, n: int, n_classes: int) -> float:
    """share of the rollouts' n-grams that never occur in the training machines"""
    return float(1 - np.isin(make_ngram_index(codes, n, n_classes), known).mean())


def describe_sparsity(train: tuple, val: tuple, order: int, smoothing: float, n_classes: int, smallest_prob: float) -> dict:
    """how thin the counts of one context length are, and what raw counts cost against smoothing"""
    n_contexts = n_classes**order
    val_context, val_next = val[0] % n_contexts, val[1]
    counts = count_transitions(train[0] % n_contexts, train[1], n_contexts, n_classes)
    totals = counts.sum(axis=1)
    is_seen = totals > 0
    # a context never seen has nothing to count, so raw counts guess uniformly there
    raw = np.where(is_seen[:, None], counts / np.maximum(totals, 1)[:, None], 1 / n_classes)
    smoothed = build_tables(train[0], train[1], n_classes, order, smoothing)[order]
    return {
        "order": order,
        "possible contexts": n_contexts,
        "seen in train": int(is_seen.sum()),
        "seen at most twice": float((totals[is_seen] <= 2).mean()),
        "val unseen context": float((~is_seen[val_context]).mean()),
        "val true event never seen in its context": float((is_seen[val_context] & (counts[val_context, val_next] == 0)).mean()),
        "raw counts log loss": compute_log_loss(raw[val_context], val_next, smallest_prob),
        "smoothing": smoothing,
        "smoothed log loss": compute_log_loss(smoothed[val_context], val_next, smallest_prob),
    }


def collect_train_windows(train: pd.DataFrame, events: list, length: int) -> np.ndarray:
    """every stretch of length events inside a training machine, one row each"""
    ordered = train.sort_values(["sequence_id", "event_index"])
    codes = encode_events(ordered["event_type"], events).astype(np.int8)
    groups = ordered.groupby("sequence_id")["event_index"]
    remaining = (groups.transform("size") - groups.cumcount()).to_numpy()
    # a window may not run past the end of its machine
    return sliding_window_view(codes, length)[remaining[: len(codes) - length + 1] >= length]


@timed
def compute_nearest_similarity(codes: np.ndarray, windows: np.ndarray, sample_size: int, rng: np.random.Generator) -> np.ndarray:
    """for a sample of rollouts, the best share of equal positions against any training window"""
    sample = codes[rng.choice(len(codes), size=min(sample_size, len(codes)), replace=False)]
    return np.array([(windows == rollout).mean(axis=1).max() for rollout in sample])


def score_by_history(model, data: pd.DataFrame, events: list, min_history: int, max_history: int, smallest_prob: float) -> float:
    """log loss after every history of min_history to max_history events, the rows the team scores"""
    rows = make_sequence_array(data, events)
    lengths = (rows >= 0).sum(axis=1)
    total, count = 0.0, 0
    for length in range(min_history, max_history + 1):
        # a history is scored only if its sequence has an event after it
        has_next = lengths > length
        probs = model.predict(rows[has_next, :length])
        true = probs[np.arange(has_next.sum()), rows[has_next, length]]
        total, count = total - np.log(np.clip(true, smallest_prob, 1)).sum(), count + len(true)
    return total / count


def compute_distances(real: pd.DataFrame, generated: pd.DataFrame, config: dict) -> pd.Series:
    """the distance of every diagnostic between real and generated rollouts, named by diagnostic"""
    return compare_sequences(real, generated, config).set_index("diagnostic")["distance"]


def compute_novelty_by_length(codes_by_name: dict, train: pd.DataFrame, events: list, lengths: list) -> pd.DataFrame:
    """share of rollout n-grams not in training, for every n-gram length and set of rollouts"""
    known = {length: collect_train_ngrams(train, events, length) for length in lengths}
    return pd.DataFrame({
        name: {length: compute_novel_share(codes, known[length], length, len(events)) for length in lengths}
        for name, codes in codes_by_name.items()}).rename_axis("n-gram length")


def describe_nearest(codes: np.ndarray, windows: np.ndarray, settings: dict, rng: np.random.Generator) -> pd.Series:
    """how close the rollouts come to a stretch of the training machines, from a sample"""
    values = compute_nearest_similarity(codes, windows, settings["nearest_sample"], rng)
    threshold, percentile = settings["copy_threshold"], settings["nearest_percentile"]
    return pd.Series({
        "mean best match": values.mean(),
        f"{percentile}th percentile": np.percentile(values, percentile),
        f"share with at least {threshold:.0%} of positions equal": (values >= threshold).mean(),
        "share identical to a training stretch": (values == 1).mean(),
    })


def compare_score_and_realism(tables: dict, scores: pd.Series, real: pd.DataFrame, config: dict) -> pd.DataFrame:
    """one row per generator: its next-event score and the distances of its rollouts to the real ones"""
    rows = {name: {"val log loss": scores[name], **compute_distances(real, table, config).to_dict()} for name, table in tables.items()}
    return pd.DataFrame(rows).T


def compute_seed_spread(generator, held_out: pd.DataFrame, real: pd.DataFrame, config: dict, seeds: list) -> pd.DataFrame:
    """mean and standard deviation of every distance over seeds, only the random draws change"""
    by_seed = pd.DataFrame({seed: compute_distances(real, generate(generator, held_out, {**config, "seed": seed}), config)
                            for seed in seeds})
    return pd.DataFrame({"mean": by_seed.mean(axis=1), "std": by_seed.std(axis=1)})


def describe_streaks(codes: np.ndarray, cap: int, n_classes: int) -> pd.Series:
    """share of runs of each length, mean run length and dominant event share of one set of rollouts"""
    labels = [f"share of runs of length {length}" for length in range(1, cap)] + [f"share of runs of length {cap} or more"]
    dominant = compute_dominant_shares(codes, n_classes)
    values = [*compute_run_length_shares(codes, cap), compute_run_lengths(codes).mean(), dominant.mean(), dominant.std()]
    return pd.Series(values, index=[*labels, "mean run length", "dominant event share, mean", "dominant event share, spread"])


def count_takeover(codes: np.ndarray, is_concentrated: np.ndarray, events: list) -> pd.Series:
    """share of the concentrated rollouts that each event takes over"""
    dominant = compute_dominant_events(codes[is_concentrated], len(events))
    return pd.Series(dominant).value_counts(normalize=True).reindex(range(len(events)), fill_value=0).set_axis(events)


def describe_closeness(groups: dict, windows: np.ndarray, settings: dict, rng: np.random.Generator) -> pd.DataFrame:
    """per group of rollouts: how many, the mean best match to training and the share of near copies"""
    threshold = settings["copy_threshold"]
    rows = {}
    for name, group in groups.items():
        values = compute_nearest_similarity(group, windows, settings["nearest_sample"], rng)
        rows[name] = {"rollouts": len(group), "mean best match": values.mean(),
                      f"share with at least {threshold:.0%} of positions equal": (values >= threshold).mean()}
    return pd.DataFrame(rows)
