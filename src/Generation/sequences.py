import numpy as np
import pandas as pd
from src.utils import encode_events


def make_sequence_array(data: pd.DataFrame, events: list) -> np.ndarray:
    """event codes of every sequence in one row, padded with -1 after the end"""
    ordered = data.sort_values(["sequence_id", "event_index"])
    groups = ordered.groupby("sequence_id")["event_index"]
    sizes = groups.size().to_numpy()
    rows = np.full((len(sizes), sizes.max()), -1)
    rows[np.repeat(np.arange(len(sizes)), sizes), groups.cumcount().to_numpy()] = encode_events(ordered["event_type"], events)
    return rows
