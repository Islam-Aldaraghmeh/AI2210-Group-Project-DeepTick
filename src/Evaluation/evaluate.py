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


def predict(model, X, config):
    """uses model.predict if it exists, otherwise runs it like model(x)
    proba and classes are None when the model can't give probabilities"""
    
    if hasattr(model, "predict"):
        out = {
            "y_pred": np.asarray(model.predict(X)),
            "proba": None,
            "classes": None,
            }
        if hasattr(model, "predict_proba"):
            out["proba"] = np.asarray(model.predict_proba(X))
            # column order of proba, sklearn keeps it in classes_
            out["classes"] = getattr(model, "classes_", np.arange(out["proba"].shape[1]))
        return out
    
    # Read config
    device = config["device"]
    batch_size = config["batch_size"]
    
    if isinstance(model, torch.nn.Module):
        model.to(device)
        model.eval()
    
    X = torch.tensor(X.to_numpy(), dtype=torch.float32)
    batch_outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch_outs.append(model(X[i:i + batch_size].to(device)).cpu())
    raw = torch.cat(batch_outs)
    
    # model already outputs labels, nothing to get probabilities from
    if raw.ndim == 1:
        out = {
            "y_pred": raw.numpy(),
            "proba": None,
            "classes": None,
            }
        return out
    
    # logits -> probabilities -> class index
    proba = torch.softmax(raw, dim=1).numpy()
    out = {
        "y_pred": proba.argmax(axis=1),
        "proba": proba,
        "classes": np.arange(proba.shape[1]),
        }
    
    return out


def evaluate(model, data, config):
    """evaluates any model on featurized and cleaned data"""
    
    # Read config
    target_col = config["target_column"]
    
    y = data[target_col].to_numpy()
    X = data.drop(columns=[target_col])
    preds = predict(model, X, config)
    y_pred = preds["y_pred"]
    proba = preds["proba"]
    
    # macro averaged so small classes count as much as big ones
    out = {
        "n_samples": len(y),
        "accuracy": accuracy_score(y, y_pred),
        "precision_macro": precision_score(y, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, y_pred, average="weighted", zero_division=0),
        # needs probabilities, NaN for models that only output labels
        "log_loss": log_loss(y, proba, labels=preds["classes"]) if proba is not None else np.nan,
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
