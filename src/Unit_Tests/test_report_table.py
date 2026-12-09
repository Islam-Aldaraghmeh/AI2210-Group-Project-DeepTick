import numpy as np
import pandas as pd
from src.Generation.experiments import score_by_history
from src.Generation.generate import build_rollout_table
from src.Generation.report_table import build_report_table

EVENTS = ["A", "B", "C"]
CONFIG = {"seed": 1, "events": EVENTS, "n_steps": 4}
ROWS = ["Number of rollouts", "Rollout length", "JS divergence of event shares", "Bigram share difference", "Trigram share difference",
        "Unique trigram ratio", "Duplicate rollouts", "Nearest training sequence", "Gap distribution (if gaps are generated)"]


def make_table(codes, ids):
    codes = np.asarray(codes)
    return build_rollout_table(np.asarray(ids), np.zeros(len(codes), dtype=int), codes, EVENTS)


def make_machines(sequences: dict) -> pd.DataFrame:
    rows = [(name, i, i * 1.0, event) for name, events in sequences.items() for i, event in enumerate(events)]
    return pd.DataFrame(rows, columns=["sequence_id", "event_index", "timestamp", "event_type"])


class Fixed:
    def predict(self, events):
        return np.tile([0.5, 0.3, 0.2], (len(events), 1))


def test_score_by_history_scores_only_histories_with_a_next_event_in_range():
    data = make_machines({"m1": "ABCAB", "m2": "BBB"})
    score = score_by_history(Fixed(), data, EVENTS, 2, 4, 1e-15)
    # m1 gives histories of 2, 3, 4 events followed by C, A, B; m2 gives one, followed by B
    expected = -(np.log(0.2) + np.log(0.5) + np.log(0.3) + np.log(0.3)) / 4
    assert np.isclose(score, expected)


def test_report_table_has_the_rows_and_columns_of_the_report():
    real = make_table([[0, 1, 2, 0], [1, 1, 0, 2], [2, 0, 1, 1]], ["a", "b", "c"])
    real_train = make_table([[0, 1, 2, 1], [1, 0, 0, 2], [2, 2, 1, 1]], ["d", "e", "f"])
    windows = np.array([[0, 1, 2, 0], [1, 1, 0, 2], [2, 0, 1, 1]], dtype=np.int8)
    table = build_report_table(real=real, real_train=real_train, generated=real, shares_only=real, windows=windows, config=CONFIG, sample_size=10)
    assert table.index.tolist() == ROWS and table.columns.tolist() == ["Generated", "Real test vs train", "Shares only"]
    # generated equals real here, so every distance is 0, and every rollout is a training window
    assert table.loc["JS divergence of event shares", "Generated"] == 0 and table.loc["Bigram share difference", "Generated"] == 0
    assert table.loc["Number of rollouts"].tolist() == [3, 3, 3] and table.loc["Rollout length"].tolist() == [4, 4, 4]
    assert table.loc["Gap distribution (if gaps are generated)"].isna().all()
    assert table.loc["Nearest training sequence", "Generated"] == 1.0

def test_report_table_label_follows_split_and_nothing_else_changes():
    real = make_table([[0, 1, 2, 0], [1, 1, 0, 2], [2, 0, 1, 1]], ["a", "b", "c"])
    real_train = make_table([[0, 1, 2, 1], [1, 0, 0, 2], [2, 2, 1, 1]], ["d", "e", "f"])
    windows = np.array([[0, 1, 2, 0], [1, 1, 0, 2], [2, 0, 1, 1]], dtype=np.int8)
    inputs = dict(real=real, real_train=real_train, generated=real, shares_only=real, windows=windows, config=CONFIG, sample_size=10)
    default = build_report_table(**inputs)
    validation = build_report_table(**inputs, split="val")
    assert default.columns.tolist() == ["Generated", "Real test vs train", "Shares only"]
    assert validation.columns.tolist() == ["Generated", "Real val vs train", "Shares only"]
    pd.testing.assert_frame_equal(validation.rename(columns={"Real val vs train": "Real test vs train"}), default)