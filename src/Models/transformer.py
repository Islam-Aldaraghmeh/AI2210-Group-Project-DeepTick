import torch
import torch.nn as nn
from src.Models.sequence_model import SequenceModel


class Transformer(SequenceModel):
    """every event looks directly at all earlier events and picks what matters"""

    def __init__(self, settings, columns, n_classes):
        super().__init__(settings, columns)
        size = settings["model_size"]

        self.project = nn.Linear(self.input_size, size)
        # attention has no sense of order, so every step gets its own learned vector
        self.position = nn.Embedding(settings["max_length"], size)
        # off for the ablation, then only the causal mask tells the model about order
        self.use_position = settings["use_position"]

        layer = nn.TransformerEncoderLayer(
            size,
            settings["num_heads"],
            settings["feedforward_size"],
            settings["dropout"],
            batch_first=True,
            )
        self.encoder = nn.TransformerEncoder(layer, settings["num_layers"])
        self.head = nn.Linear(size, n_classes)


    def forward(self, x):
        n_steps = x.shape[1]
        steps = torch.arange(n_steps, device=x.device)
        events = self.project(self.embed_events(x))
        if self.use_position:
            events = events + self.position(steps)

        # the mask hides later events, so a prediction never sees the future
        mask = nn.Transformer.generate_square_subsequent_mask(n_steps, device=x.device)
        scores = self.head(self.encoder(events, mask=mask))
        # CrossEntropyLoss wants the classes second: (sequences, classes, events)
        return scores.transpose(1, 2)
