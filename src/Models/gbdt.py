from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline
from src.utils import split_columns


class GBDT:
    """gradient boosted trees, text columns become category codes"""

    def __init__(self, settings, seed, encoder):
        self.settings = settings
        self.seed = seed
        self.encoder = encoder

    def fit(self, X, y):
        text_cols, number_cols = split_columns(X)
        # frozen, so fitting keeps the encoder featurize_ML fitted on train
        prepare = ColumnTransformer([
            ("categories", FrozenEstimator(self.encoder), text_cols),
            ("numbers", "passthrough", number_cols),
            ])
        # fixed rounds: early stopping stopped at random points and made seeds 0.01 apart
        trees = HistGradientBoostingClassifier(
            learning_rate=self.settings["learning_rate"],
            max_iter=self.settings["rounds"],
            max_leaf_nodes=self.settings["leaves"],
            min_samples_leaf=self.settings["min_rows_per_leaf"],
            l2_regularization=self.settings["l2"],
            early_stopping=False,
            categorical_features=[True] * len(text_cols) + [False] * len(number_cols),
            random_state=self.seed,
            )
        self.pipeline = Pipeline([("prepare", prepare), ("model", trees)]).fit(X, y)
        return self

    def predict(self, X):
        """one probability per event for every row"""
        return self.pipeline.predict_proba(X)
