# Trains the gradient boosted tree model, saves it as ML_Model.joblib with its two logs.
# Run from the repo root:
# python -m src.ML_Pipeline.train_ML --data_root_path <featurized folder>
#     --config_path configs/train_ML.json --output_path <folder>
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.utils import (
    compute_class_log_loss,
    compute_log_loss,
    load_config,
    load_train_val,
    parse_paths,
    split_columns,
    timed,
)

MODEL_FILE = "ML_Model.joblib"


def make_gbdt(X: pd.DataFrame, settings: dict, seed: int) -> Pipeline:
    text_cols, number_cols = split_columns(X)
    # text becomes category codes; unseen or missing categories stay missing, trees handle that
    codes = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan
    )
    prepare = ColumnTransformer(
        [("categories", codes, text_cols), ("numbers", "passthrough", number_cols)]
    )
    is_category = [True] * len(text_cols) + [False] * len(number_cols)
    # fixed rounds: early stopping stopped at random points and made seeds 0.01 apart
    model = HistGradientBoostingClassifier(
        learning_rate=settings["learning_rate"],
        max_iter=settings["rounds"],
        max_leaf_nodes=settings["leaves"],
        min_samples_leaf=settings["min_rows_per_leaf"],
        l2_regularization=settings["l2"],
        early_stopping=False,
        categorical_features=is_category,
        random_state=seed,
    )
    return Pipeline([("prepare", prepare), ("model", model)])


@timed
def train_model(train: tuple, cfg: dict) -> Pipeline:
    X, y = train
    model = make_gbdt(X, cfg["model"], cfg["seed"])
    model.fit(X, y)
    return model


def save_ml_model(model: Pipeline, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / MODEL_FILE)


def load_ml_model(folder) -> Pipeline:
    return joblib.load(Path(folder) / MODEL_FILE)


def compute_training_curve(model: Pipeline, train: tuple, val: tuple, log_every: int):
    X_train, y_train = train
    X_val, y_val = val
    trees = model.named_steps["model"]
    prepared_train = model.named_steps["prepare"].transform(X_train)
    prepared_val = model.named_steps["prepare"].transform(X_val)
    # staged_predict_proba gives the probabilities after round 1, then round 2, and so on
    train_stages = trees.staged_predict_proba(prepared_train)
    val_stages = trees.staged_predict_proba(prepared_val)
    rows = []
    round_number = 0
    for train_probs, val_probs in zip(train_stages, val_stages):
        round_number += 1
        is_last_round = round_number == trees.n_iter_
        if round_number % log_every == 0 or is_last_round:
            row = {
                "round": round_number,
                "train_log_loss": round(compute_log_loss(train_probs, y_train), 4),
                "val_log_loss": round(compute_log_loss(val_probs, y_val), 4),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_paths("Train the ML model.")
    cfg = load_config(args.config_path)
    train, val = load_train_val(args.data_root_path, cfg)
    model = train_model(train, cfg)
    output = Path(args.output_path)
    save_ml_model(model, output)
    curve = compute_training_curve(model, train, val, cfg["log_every"])
    curve.to_csv(output / "ML_Model_training_log.csv", index=False)
    class_loss = compute_class_log_loss(model.predict_proba(val[0]), val[1])
    class_loss.to_csv(output / "ML_Model_validation_log.csv", index=False)
    last = curve.iloc[-1]
    print("train log loss:", last["train_log_loss"], "val log loss:", last["val_log_loss"])


if __name__ == "__main__":
    main()
