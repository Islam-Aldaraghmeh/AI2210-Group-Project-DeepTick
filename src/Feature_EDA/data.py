import pandas as pd

from src.Feature_EDA.config import TRAIN_FILE, TEST_FILE, LABELS_FILE


def load_train():
    return pd.read_csv(TRAIN_FILE)


def load_test():
    return pd.read_csv(TEST_FILE)


def load_labels():
    return pd.read_csv(LABELS_FILE)


def add_next_event(df):
    """Add a column with the event of the next row in the same sequence."""
    df = df.copy()
    df["next_event"] = df.groupby("sequence_id")["event_type"].shift(-1)
    return df
