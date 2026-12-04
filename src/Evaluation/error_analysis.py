import numpy as np
import pandas as pd
from src.Evaluation.evaluate import select_scored


def score_rows(model, data, config):
    """one row per scored event: history length, true and predicted class, and its log loss"""
    target_col = config["target_column"]
    proba = np.asarray(model.predict(data.drop(columns=[target_col])))
    scored = select_scored(data, config)

    proba = proba[scored]
    y = data.loc[scored, target_col].to_numpy().astype(int)
    p_true = proba[np.arange(len(y)), y]

    out = pd.DataFrame({
        "sequence_id": data.loc[scored, "sequence_id"].to_numpy(),
        "history": data.loc[scored, "event_index"].to_numpy() + 1,
        "true": y,
        "predicted": proba.argmax(axis=1),
        "is_correct": proba.argmax(axis=1) == y,
        "p_true": p_true,
        # same clipping as sklearn's log_loss, so the mean matches evaluate
        "log_loss": -np.log(np.clip(p_true, np.finfo(proba.dtype).eps, 1)),
        })
    return out


def loss_by_class(rows, class_names):
    """which next events are hard to predict, and how much of the total loss each causes"""
    table = rows.groupby("true").agg(
        n=("log_loss", "size"),
        log_loss=("log_loss", "mean"),
        mean_p_true=("p_true", "mean"),
        recall=("is_correct", "mean"),
        )
    table["share_of_loss"] = rows.groupby("true")["log_loss"].sum() / rows["log_loss"].sum()
    table.index = [class_names[i] for i in table.index]
    return table.sort_values("share_of_loss", ascending=False).round(3)


def loss_by_history(rows, bins):
    """log loss for shorter and longer histories, does more context help"""
    groups = pd.cut(rows["history"], bins, right=False)
    return rows.groupby(groups, observed=True).agg(
        n=("log_loss", "size"),
        log_loss=("log_loss", "mean"),
        accuracy=("is_correct", "mean"),
        ).round(3)


def confusion(rows, class_names):
    """share of each true next event predicted as each class, every row sums to 1"""
    n_classes = len(class_names)
    table = pd.crosstab(rows["true"], rows["predicted"], normalize="index")
    table = table.reindex(index=range(n_classes), columns=range(n_classes), fill_value=0.0)
    table.index, table.columns = class_names, class_names
    return table.round(3)
