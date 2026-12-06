import numpy as np
import torch


class DeepGenerator:
    """wraps a trained event-only deep model, predict gives next-event probabilities after event histories"""

    def __init__(self, model):
        if model.cols != ["event_type_id"]:
            raise ValueError(f"this model reads {model.cols}, a generator needs one that reads only event_type_id")
        self.model = model.eval()
        # only a GRU that sees the whole history can carry its memory from one call to the next
        self.can_continue = hasattr(model, "gru") and model.last_n is None
        self.previous = None

    def predict(self, events: np.ndarray) -> np.ndarray:
        """probability of each event after one history, or one row per history in a batch"""
        histories = np.atleast_2d(np.asarray(events, dtype=int))
        if self.model.last_n is not None:
            histories = histories[:, -self.model.last_n :]
        steps, memory = self.find_continuation(histories)
        size = self.model.batch_size
        probs, memories = [], []
        with torch.no_grad():
            for start in range(0, len(histories), size):
                rows = slice(start, start + size)
                batch_memory = None if memory is None else memory[:, rows].contiguous()
                batch_probs, batch_memory = self.read(steps[rows], batch_memory)
                probs.append(batch_probs.numpy())
                memories.append(batch_memory)
        if self.can_continue:
            self.previous = {"events": histories, "memory": torch.cat(memories, dim=1)}
        # float32 rows sum to 1 only approximately
        probabilities = np.concatenate(probs).astype(np.float64)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        return probabilities[0] if np.ndim(events) == 1 else probabilities

    def find_continuation(self, histories: np.ndarray):
        """the steps still to read, and the memory to start from when the histories extend the previous call"""
        is_extension = (
            self.can_continue
            and self.previous is not None
            and self.previous["events"].shape[0] == histories.shape[0]
            and self.previous["events"].shape[1] == histories.shape[1] - 1
            and np.array_equal(self.previous["events"], histories[:, :-1])
            )
        return (histories[:, -1:], self.previous["memory"]) if is_extension else (histories, None)

    def read(self, steps: np.ndarray, memory):
        """probabilities after the last step, and the GRU memory if there is one"""
        # the featurizer's ids start at 1, id 0 is kept for unknown events
        x = torch.from_numpy(steps + 1).float().unsqueeze(-1)
        if not self.can_continue:
            return torch.softmax(self.model(x)[:, :, -1], dim=1), None
        outputs, memory = self.model.gru(self.model.embed_events(x), memory)
        return torch.softmax(self.model.head(outputs[:, -1]), dim=1), memory
