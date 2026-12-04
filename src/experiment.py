import argparse
import pandas as pd
import json
import torch
import joblib
from pathlib import Path
from src.utils import select_xy
from src.Preprocessing.split_data import split_data
from src.Preprocessing.clean_data import fit_fill_values, fit_clip_bounds, clean_data
from src.Feature_Engineering import featurize_ML, featurize_DL
from src.Training.build_baselines import build_baselines
from src.Training.train_ML import train_ML
from src.Training.train_DL import train_DL
from src.Training.tune_DL import tune_DL
from src.Evaluation.evaluate import evaluate


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


class Experiment:
    """runs the whole pipeline from one config and scores every model the same way"""

    def __init__(self, config):
        self.config = config
        self.stage_configs = {name: read_json(path) for name, path in config["stage_configs"].items()}
        self.ML = None
        self.DL = None
        # name -> (model, the featurized splits it reads)
        self.models = {}
        self.training_logs = {}
        # name -> what tune_DL returned, only for models with tune switched on
        self.tuned = {}


    def prepare_data(self):
        """splits and cleans once, then featurizes once for the ML models and once for the DL models"""
        clean_config = self.stage_configs["clean"]

        data = pd.read_csv(self.config["data_path"])
        splits = split_data(data, self.stage_configs["split"])

        fill_values = fit_fill_values(splits["train"], clean_config["missing_columns"])
        clip_bounds = fit_clip_bounds(splits["train"], clean_config["spike_columns"], clean_config["clip_quantiles"])
        cleaned = {name: clean_data(df, clean_config, fill_values, clip_bounds) for name, df in splits.items()}

        self.ML = featurize_ML.featurize(cleaned, self.stage_configs["featurize_ML"])
        self.DL = featurize_DL.featurize(cleaned, self.stage_configs["featurize_DL"])


    def train_models(self):
        """trains every model switched on in the config"""
        ML_splits = self.ML["splits"]
        DL_splits = self.DL["splits"]
        train = select_xy(ML_splits["train"])
        val = select_xy(ML_splits["val"])

        for name, entry in self.config["models"].items():
            if not entry["use"]:
                continue
            model_config = read_json(entry["config"])

            if name == "baselines":
                baselines = build_baselines(train, val, self.ML["encoders"], model_config)["models"]
                self.models.update({baseline: (model, ML_splits) for baseline, model in baselines.items()})
            elif name == "tree":
                model = train_ML(train, val, self.ML["encoders"], model_config)["model"]
                self.models[name] = (model, ML_splits)
            elif entry["tune"]:
                tune_config = read_json(entry["tune_config"])
                result = tune_DL(DL_splits["train"], DL_splits["val"], self.DL, tune_config, self.stage_configs["evaluate"])
                self.tuned[name] = result
                self.models[name] = (result["best_model"], DL_splits)
                self.training_logs[name] = result["training_log"]
            else:
                result = train_DL(DL_splits["train"], DL_splits["val"], self.DL, model_config)
                model = result["model"]
                training_log = result["training_log"]
                self.models[name] = (model, DL_splits)
                self.training_logs[name] = training_log


    def evaluate_models(self):
        """one row of metrics per model and split"""
        rows = []
        for name, (model, splits) in self.models.items():
            for split in self.config["evaluate_splits"]:
                metrics = evaluate(model, splits[split], self.stage_configs["evaluate"])
                metrics.insert(0, "split", split)
                metrics.insert(0, "model", name)
                rows.append(metrics)

        return pd.concat(rows, ignore_index=True)


    def save_models(self):
        models_dir = Path(self.config["models_dir"])
        models_dir.mkdir(parents=True, exist_ok=True)

        for name, (model, _) in self.models.items():
            # same two formats evaluate.py loads
            if isinstance(model, torch.nn.Module):
                torch.save(model, models_dir / f"{name}.pt")
            else:
                joblib.dump(model, models_dir / f"{name}.joblib")


    def run(self):
        self.prepare_data()
        self.train_models()
        self.save_models()

        results = self.evaluate_models()
        results_path = Path(self.config["results_path"])
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(results_path, index=False)
        
        for model_name, log in self.training_logs.items():
            file_name = f"{model_name}_training_log.csv"
            log.to_csv(results_path.parent / file_name, index=False)
        
        for name, tuned in self.tuned.items():
            tuned["trials"].to_csv(results_path.parent / f"{name}_tuning_trials.csv", index=False)
            with open(results_path.parent / f"{name}_best_settings.json", "w") as f:
                json.dump(tuned["best_settings"], f, indent=4)

        print(results[["model", "split", "log_loss"]].to_string(index=False))
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    Experiment(read_json(args.config)).run()
