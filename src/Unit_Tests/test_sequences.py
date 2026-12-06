import pandas as pd
from src.Generation.sequences import make_sequence_array

EVENTS = ["A", "B", "C"]


def make_sequences(sequences: dict) -> pd.DataFrame:
    rows = [(name, i, i * 1.0, event) for name, events in sequences.items() for i, event in enumerate(events)]
    return pd.DataFrame(rows, columns=["sequence_id", "event_index", "timestamp", "event_type"])


def test_sequence_array_has_one_padded_row_per_sequence_in_id_order():
    data = make_sequences({"b": "BA", "a": "ABC"}).sample(frac=1, random_state=0)
    assert make_sequence_array(data, EVENTS).tolist() == [[0, 1, 2], [1, 0, -1]]
