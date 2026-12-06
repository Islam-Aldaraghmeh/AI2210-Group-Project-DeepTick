import numpy as np
import pandas as pd
from src.utils import encode_events, timed


def split_prefixes(data: pd.DataFrame, config: dict):
    """prefix and real continuation codes of every sequence long enough to hold both"""
    n_prefix = config["prefix_length"]
    n_total = n_prefix + config["n_steps"]
    ordered = data.sort_values(["sequence_id", "event_index"])
    groups = ordered.groupby("sequence_id")["event_index"]
    # a shorter sequence has no real continuation to compare with
    kept = ordered[(groups.transform("size") >= n_total) & (groups.cumcount() < n_total)]
    codes = encode_events(kept["event_type"], config["events"]).reshape(-1, n_total)
    return kept["sequence_id"].to_numpy()[::n_total], codes[:, :n_prefix], codes[:, n_prefix:]


def build_rollout_table(sequence_ids: np.ndarray, sample_ids: np.ndarray, codes: np.ndarray, events: list):
    """one row per event, from one row of codes per rollout"""
    n_steps = codes.shape[1]
    return pd.DataFrame({
        "sequence_id": np.repeat(sequence_ids, n_steps),
        "sample_id": np.repeat(sample_ids, n_steps),
        "step": np.tile(np.arange(n_steps), len(codes)),
        "event_type": np.asarray(events)[codes.ravel()],
        })


def sample_next_events(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """one draw per row of probabilities, by inverse cumulative distribution"""
    draws = rng.random((len(probs), 1))
    # rounding can leave the last cumulative value just below 1
    return np.minimum((draws > probs.cumsum(axis=1)).sum(axis=1), probs.shape[1] - 1)


@timed
def generate(model, data: pd.DataFrame, config: dict) -> pd.DataFrame:
    """n_samples sampled continuations of n_steps events after every prefix"""
    n_samples = config["n_samples"]
    rng = np.random.default_rng(config["seed"])
    ids, prefixes, _ = split_prefixes(data, config)
    histories = np.repeat(prefixes, n_samples, axis=0)
    for _ in range(config["n_steps"]):
        probs = model.predict(histories)
        histories = np.column_stack([histories, sample_next_events(probs, rng)])
    sampled = histories[:, config["prefix_length"] :]
    sample_ids = np.tile(np.arange(n_samples), len(ids))
    return build_rollout_table(np.repeat(ids, n_samples), sample_ids, sampled, config["events"])


def get_real_continuations(data: pd.DataFrame, config: dict) -> pd.DataFrame:
    """the real events after each prefix, laid out like the generated rollouts"""
    ids, _, real = split_prefixes(data, config)
    return build_rollout_table(ids, np.zeros(len(ids), dtype=int), real, config["events"])
