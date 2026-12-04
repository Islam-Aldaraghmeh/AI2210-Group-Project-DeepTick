import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

# the label CrossEntropyLoss skips by default
SKIPPED_TARGET = -100


def locate_rows(data):
    """for every row, which sequence it belongs to and which step of that sequence it is"""
    seq, _ = pd.factorize(data["sequence_id"])
    # rows of a sequence are already in time order
    step = data.groupby("sequence_id").cumcount().to_numpy()
    return seq, step


def pad_sequences(data, cols, pad_value):
    """rows to an array of shape (sequences, longest sequence, columns), short ones padded at the end"""
    seq, step = locate_rows(data)
    padded = np.full((seq.max() + 1, step.max() + 1, len(cols)), pad_value, dtype=np.float32)
    padded[seq, step] = data[cols].to_numpy(dtype=np.float32)
    return padded


def cut_pieces(padded, last_n, pad_value):
    """every sequence cut into pieces of last_n events, so no prediction sees more than last_n"""
    n_sequences, n_steps = padded.shape[:2]
    n_pieces = -(-n_steps // last_n)
    # pad the time axis up to a multiple of last_n, other axes untouched
    extra = [(0, 0), (0, n_pieces * last_n - n_steps)] + [(0, 0)] * (padded.ndim - 2)
    padded = np.pad(padded, extra, constant_values=pad_value)
    return padded.reshape(n_sequences * n_pieces, last_n, *padded.shape[2:])


def build_loader(data, cols, config, shuffle):
    """featurized rows to batches of whole sequences, or of pieces of last_n events"""

    # Read config
    target_col = config["target_column"]
    batch_size = config["batch_size"]
    last_n = config["model"]["last_n"]

    x = pad_sequences(data, cols, 0)

    # padding and the last row of a sequence have no next event, so they add no loss
    targets = data.fillna({target_col: SKIPPED_TARGET})
    y = pad_sequences(targets, [target_col], SKIPPED_TARGET)[:, :, 0]

    if last_n is not None:
        x = cut_pieces(x, last_n, 0)
        y = cut_pieces(y, last_n, SKIPPED_TARGET)
        # pieces made only of padding have nothing to learn from
        has_target = (y != SKIPPED_TARGET).any(axis=1)
        x, y = x[has_target], y[has_target]

    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y).long())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
