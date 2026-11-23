import argparse
import pandas as pd
import json
from pathlib import Path
from src.utils import split_siblings


def fit_fill_values(train_df, cols):
    """Compute fallback values from the training split only."""
    return train_df[cols].median().to_dict()


def fit_clip_bounds(train_df, cols, quantiles):
    """Low and high quantile of each spike column, from the training split only."""
    bounds = train_df[cols].quantile(quantiles)
    return {col: bounds[col].tolist() for col in cols}


def clean_data(df, config, fill_values, clip_bounds):
    """Spike clipping, then back-only imputation within each sequence, with training-set fallbacks."""
    
    window_size = config["back_median_window_size"]
    missing_cols = config["missing_columns"]
    drop_cols_names = config["drop_columns_names"]
    spike_cols = config["spike_columns"]

    df = df.drop(columns=drop_cols_names)
    
    if df.empty:
        return df


    # a spike only shows once the next reading returns to normal, so cap extremes instead of detecting them
    # clipped before imputing so spikes don't leak into the fill medians
    lower = pd.Series({col: clip_bounds[col][0] for col in spike_cols})
    upper = pd.Series({col: clip_bounds[col][1] for col in spike_cols})
    df[spike_cols] = df[spike_cols].clip(lower=lower, upper=upper, axis=1)

    g = df.groupby("sequence_id")[missing_cols]
    prev_window_median = (
        g.rolling(window_size, min_periods=1, closed="left")
         .median()
         .reset_index(level=0, drop=True)
    )
    
    
    df[missing_cols] = df[missing_cols].fillna(prev_window_median)
    
    # long nan gaps
    df[missing_cols] = df[missing_cols].fillna(g.ffill())
    
    # first row in sequence missing
    df[missing_cols] = df[missing_cols].fillna(fill_values)

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(args.config, "r") as f:
        config = json.load(f)
    
    paths, prefix = split_siblings(args.train_path)
    splits = {name: pd.read_csv(path) for name, path in paths.items()}
    
    fill_values = fit_fill_values(splits["train"], config["missing_columns"])
    with open(output_dir / f"{prefix}_fill_values.json", "w") as f:
        json.dump(fill_values, f, indent=2)

    clip_bounds = fit_clip_bounds(splits["train"], config["spike_columns"], config["clip_quantiles"])
    with open(output_dir / f"{prefix}_clip_bounds.json", "w") as f:
        json.dump(clip_bounds, f, indent=2)
    
    
    for name, data in splits.items():
        clean_data(data, config, fill_values, clip_bounds).to_csv(output_dir / f"{prefix}_cleaned_{name}.csv", index=False)