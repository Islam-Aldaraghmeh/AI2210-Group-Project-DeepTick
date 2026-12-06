import numpy as np
import pandas as pd
from src.utils import encode_events

UNIGRAM = 1
BIGRAM = 2
TRIGRAM = 3


def get_rollout_codes(table: pd.DataFrame, config: dict):
    """one row of event codes per rollout, and the prefix each rollout came from"""
    n_steps = config["n_steps"]
    ordered = table.sort_values(["sequence_id", "sample_id", "step"])
    codes = encode_events(ordered["event_type"], config["events"]).reshape(-1, n_steps)
    return codes, ordered["sequence_id"].to_numpy()[::n_steps]


def make_ngram_index(codes: np.ndarray, n: int, n_classes: int) -> np.ndarray:
    """every n-gram of every rollout as one integer, oldest event most significant"""
    width = codes.shape[1] - n + 1
    return sum(codes[:, i : i + width] * n_classes ** (n - 1 - i) for i in range(n))


def compute_ngram_frequencies(codes: np.ndarray, n: int, n_classes: int) -> np.ndarray:
    """share of all n-grams that each possible n-gram makes up"""
    counts = np.bincount(make_ngram_index(codes, n, n_classes).ravel(), minlength=n_classes**n)
    return counts / counts.sum()


def compute_kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """in bits, summed only over the events p can produce"""
    is_seen = p > 0
    return float((p[is_seen] * np.log2(p[is_seen] / q[is_seen])).sum())


def compute_js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """0 for equal distributions, 1 for distributions that share no event"""
    middle = (p + q) / 2
    return (compute_kl_divergence(p, middle) + compute_kl_divergence(q, middle)) / 2


def compute_total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """half the summed absolute difference, 0 for equal and 1 for disjoint distributions"""
    return float(np.abs(p - q).sum() / 2)


def compute_unique_ngram_ratio(codes: np.ndarray, n: int, n_classes: int) -> float:
    """share of a rollout's n-grams that differ from each other, averaged over rollouts"""
    index = np.sort(make_ngram_index(codes, n, n_classes), axis=1)
    n_unique = 1 + (np.diff(index, axis=1) != 0).sum(axis=1)
    return float((n_unique / index.shape[1]).mean())


def compute_duplicate_share(codes: np.ndarray, prefix_ids: np.ndarray) -> float:
    """share of rollouts that have an identical twin from the same prefix"""
    keys = pd.DataFrame(np.column_stack([pd.factorize(prefix_ids)[0], codes]))
    return float(keys.duplicated(keep=False).mean())


def make_row(aspect: str, diagnostic: str, distance: float, real: float = np.nan, generated: float = np.nan):
    return {"aspect": aspect, "diagnostic": diagnostic, "real": real, "generated": generated, "distance": distance}


def compare_sequences(real: pd.DataFrame, generated: pd.DataFrame, config: dict) -> pd.DataFrame:
    """one row per diagnostic, distance 0 means generated looks like real"""
    n_classes = len(config["events"])
    real_codes, real_ids = get_rollout_codes(real, config)
    generated_codes, generated_ids = get_rollout_codes(generated, config)
    freq = {n: (compute_ngram_frequencies(real_codes, n, n_classes),
                compute_ngram_frequencies(generated_codes, n, n_classes)) for n in (UNIGRAM, BIGRAM, TRIGRAM)}
    unique = [compute_unique_ngram_ratio(codes, TRIGRAM, n_classes) for codes in (real_codes, generated_codes)]
    duplicates = [compute_duplicate_share(codes, ids)
                  for codes, ids in ((real_codes, real_ids), (generated_codes, generated_ids))]
    rows = [
        make_row("event frequencies", "Jensen-Shannon divergence", compute_js_divergence(*freq[UNIGRAM])),
        make_row("ordering", "bigram total variation", compute_total_variation(*freq[BIGRAM])),
        make_row("ordering", "trigram total variation", compute_total_variation(*freq[TRIGRAM])),
        make_row("diversity", "unique trigram ratio", abs(unique[1] - unique[0]), *unique),
        make_row("diversity", "duplicate rollout share", abs(duplicates[1] - duplicates[0]), *duplicates),
        ]
    return pd.DataFrame(rows)
