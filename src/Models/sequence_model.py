import numpy as np
import torch
import torch.nn as nn
from src.Training.dataset_DL import locate_rows, pad_sequences


class SequenceModel(nn.Module):
    """what the deep models share: turning an event's feature columns into numbers, and predict"""

    def __init__(self, settings, columns):
        super().__init__()
        ids = columns[columns["kind"] == "id"]
        nums = columns[columns["kind"] == "num"]

        # id columns come first, so embed_events knows where to cut
        self.cols = ids["column"].tolist() + nums["column"].tolist()
        self.n_ids = len(ids)
        self.batch_size = settings["predict_batch_size"]
        # None means every row sees its whole history
        self.last_n = settings["last_n"]

        self.embeddings = nn.ModuleList(
            [nn.Embedding(int(size), settings["embedding_dim"]) for size in ids["embedding_size"]]
            )
        self.input_size = len(ids) * settings["embedding_dim"] + len(nums)


    def embed_events(self, x):
        """swaps every id for its learned list of numbers, then joins them with the number columns"""
        ids = x[:, :, :self.n_ids].long()
        nums = x[:, :, self.n_ids:]
        embedded = [embedding(ids[:, :, i]) for i, embedding in enumerate(self.embeddings)]
        return torch.cat(embedded + [nums], dim=2)


    def predict_windows(self, x, seq, step):
        """each row sees only the last_n events that end at it"""
        # a view of every window, nothing is copied until a batch is picked
        windows = x.unfold(1, self.last_n, 1)
        starts = step - self.last_n + 1

        proba = []
        for rows in np.array_split(np.arange(len(seq)), -(-len(seq) // self.batch_size)):
            batch = windows[seq[rows], starts[rows]].transpose(1, 2)
            # the prediction for the window's last event
            proba.append(torch.softmax(self(batch), dim=1)[:, :, -1])
        return torch.cat(proba).numpy()


    def predict(self, data):
        """one probability per event for every row"""
        x = torch.from_numpy(pad_sequences(data, self.cols, 0))
        seq, step = locate_rows(data)

        self.eval()
        with torch.no_grad():
            # self(batch) gives scores of shape (sequences, classes, events)
            proba = torch.cat([torch.softmax(self(batch), dim=1) for batch in x.split(self.batch_size)])
            # back from padded sequences to the rows of data, in their order
            proba = proba.transpose(1, 2).numpy()[seq, step]

            # rows with at most last_n events of history are already right
            if self.last_n is not None:
                is_long = step >= self.last_n
                proba[is_long] = self.predict_windows(x, seq[is_long], step[is_long])

        return proba
