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


    def predict(self, data):
        """one probability per event for every row"""
        x = torch.from_numpy(pad_sequences(data, self.cols, 0))

        self.eval()
        with torch.no_grad():
            # self(batch) gives scores of shape (sequences, classes, events)
            proba = torch.cat([torch.softmax(self(batch), dim=1) for batch in x.split(self.batch_size)])
        
        # back from padded sequences to the rows of data, in their order
        seq, step = locate_rows(data)
        return proba.transpose(1, 2).numpy()[seq, step]
