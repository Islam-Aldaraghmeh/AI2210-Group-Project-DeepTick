import argparse
import pandas as pd
import json
import numpy as np
import torch
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss


def load_model(model_path):
    """loads .joblib for statistical/ML models and .pt for DL models"""
    
    if model_path.suffix == ".joblib":
        return joblib.load(model_path)
    if model_path.suffix == ".pt":
        # the full model is saved, not a state_dict
        return torch.load(model_path, map_location="cpu", weights_only=False)
    
    raise ValueError("model must be saved as .joblib or .pt")


def select_scored(data, config):
    """rows with a next event and a history length the official test has"""
    # the official test cuts every sequence after 90 to 220 events, so only those rows are scored
    # row i of a sequence ends a history of i + 1 events
    history = data["event_index"] + 1
    # the last row of a sequence has no next event to score
    is_scored = (history >= config["min_history"]) & (history <= config["max_history"]) & data[config["target_column"]].notna()
    return is_scored.to_numpy()


def evaluate(model, data, config):
    """evaluates any model on featurized and cleaned data"""
    
    # Read config
    target_col = config["target_column"]
    
    # every model's predict returns one probability per class, columns in class order
    # it gets every row, since sequence models need the events before the scored ones
    proba = np.asarray(model.predict(data.drop(columns=[target_col])))
    scored = select_scored(data, config)
    
    y = data.loc[scored, target_col].to_numpy().astype(int)
    proba = proba[scored]
    y_pred = proba.argmax(axis=1)
    
    # macro averaged so small classes count as much as big ones
    out = {
        "n_samples": len(y),
        "accuracy": accuracy_score(y, y_pred),
        "precision_macro": precision_score(y, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, y_pred, average="weighted", zero_division=0),
        "log_loss": log_loss(y, proba, labels=np.arange(proba.shape[1])),
        }
    
    return pd.DataFrame([out])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_path", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    
    test_path = Path(args.test_path)
    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data = pd.read_csv(test_path)
    with open(args.config, "r") as f:
        config = json.load(f)
    
    model = load_model(model_path)
    
    evaluate(model, data, config).to_csv(output_dir / f"{model_path.stem}_metrics.csv", index=False)
