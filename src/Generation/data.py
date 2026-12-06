import json
import pandas as pd
from src.Preprocessing.clean_data import clean_data, fit_clip_bounds, fit_fill_values
from src.Preprocessing.split_data import split_data


def read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def load_cleaned_splits(experiment: dict) -> dict:
    """train, val and test cleaned the way the experiment pipeline does it, straight from the raw csv"""
    split_config = read_json(experiment["stage_configs"]["split"])
    clean_config = read_json(experiment["stage_configs"]["clean"])
    splits = split_data(pd.read_csv(experiment["data_path"]), split_config)
    # fill values and clip bounds come from train only, as in Experiment.prepare_data
    fill_values = fit_fill_values(splits["train"], clean_config["missing_columns"])
    clip_bounds = fit_clip_bounds(splits["train"], clean_config["spike_columns"], clean_config["clip_quantiles"])
    return {name: clean_data(df, clean_config, fill_values, clip_bounds) for name, df in splits.items()}
