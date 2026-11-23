import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.utils import encode_events, compute_log_loss, split_columns, join_events, count_next_events


# every model's predict returns one probability per event for every row


def compute_class_shares(y, n_classes):
    return np.bincount(y, minlength=n_classes) / len(y)


class ClassFrequency:
    """always predicts the class shares of the training data"""

    def __init__(self, n_classes):
        self.n_classes = n_classes

    def fit(self, X, y):
        self.shares = compute_class_shares(y, self.n_classes)
        return self

    def predict(self, X):
        return np.tile(self.shares, (len(X), 1))


class RepeatLast:
    """the current event comes again, as often as it did in training"""

    def __init__(self, events):
        self.events = events

    def fit(self, X, y):
        current = encode_events(X["event_1"], self.events)
        self.repeat_share = np.mean(current == y)
        self.shares = compute_class_shares(y, len(self.events))
        return self

    def predict(self, X):
        current = encode_events(X["event_1"], self.events)
        rows = np.arange(len(X))
        probs = np.tile(self.shares, (len(X), 1))
        # the other 13 events share what is left, in their training proportions
        probs[rows, current] = 0
        probs = probs / probs.sum(axis=1, keepdims=True) * (1 - self.repeat_share)
        probs[rows, current] = self.repeat_share
        return probs


class ExponentialSmoothing:
    """the smoothed event shares from featurize_ML, mixed with the class shares"""

    def __init__(self, events, smallest_prob):
        self.events = events
        self.smallest_prob = smallest_prob

    def fit(self, X, y):
        self.columns = [f"smoothed_{event.lower()}" for event in self.events]
        self.shares = compute_class_shares(y, len(self.events))
        # keep the mix with the lowest training log loss
        best_loss = None
        for mix in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            self.mix = mix
            loss = compute_log_loss(self.predict(X), y, self.smallest_prob)
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_mix = mix
        self.mix = best_mix
        return self

    def predict(self, X):
        smoothed = X[self.columns].to_numpy()
        return (1 - self.mix) * smoothed + self.mix * self.shares


class LastEvents:
    """what came next after the same last n events in training"""

    def __init__(self, n_events, smoothing, n_classes):
        self.n_events = n_events
        self.smoothing = smoothing
        self.n_classes = n_classes

    def fit(self, X, y):
        self.table = count_next_events(join_events(X, self.n_events), y, self.smoothing, self.n_classes)
        self.shares = compute_class_shares(y, self.n_classes)
        return self

    def predict(self, X):
        # unseen keys come back as NaN rows, copy because pandas can return a read-only array
        probs = self.table.reindex(join_events(X, self.n_events)).to_numpy().copy()
        is_unseen = np.isnan(probs[:, 0])
        probs[is_unseen] = self.shares
        return probs


class Logistic:
    """logistic regression on one-hot text columns and scaled numbers"""

    def __init__(self, settings, encoder):
        self.settings = settings
        self.encoder = encoder

    def fit(self, X, y):
        text_cols, number_cols = split_columns(X)
        numbers = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        # frozen, so fitting keeps the encoder featurize_ML fitted on train
        prepare = ColumnTransformer([
            ("categories", FrozenEstimator(self.encoder), text_cols),
            ("numbers", numbers, number_cols),
            ])
        model = LogisticRegression(C=self.settings["C"], max_iter=self.settings["max_iter"])
        self.pipeline = Pipeline([("prepare", prepare), ("model", model)]).fit(X, y)
        return self

    def predict(self, X):
        return self.pipeline.predict_proba(X)
