import torch.nn as nn
from src.Models.sequence_model import SequenceModel


class GRU(SequenceModel):
    """reads a sequence event by event and keeps a memory of what it has seen"""

    def __init__(self, settings, columns, n_classes):
        super().__init__(settings, columns)
        self.gru = nn.GRU(self.input_size, settings["hidden_size"], settings["num_layers"], batch_first=True)
        self.dropout = nn.Dropout(settings["dropout"])
        self.head = nn.Linear(settings["hidden_size"], n_classes)


    def forward(self, x):
        # the memory after event t has only seen events up to t, so no future leaks in
        memory, _ = self.gru(self.embed_events(x))
        scores = self.head(self.dropout(memory))
        # CrossEntropyLoss wants the classes second: (sequences, classes, events)
        return scores.transpose(1, 2)
