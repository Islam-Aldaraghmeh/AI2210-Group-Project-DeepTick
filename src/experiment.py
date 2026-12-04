import argparse
import numpy as np
import pandas as pd
import json
import time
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


def attach_labels(featurized, labels, class_names):
    """the provided test has one label per sequence, the next event after its last row"""
    codes = {name: i for i, name in enumerate(class_names)}
    next_event = featurized["sequence_id"].map(labels.set_index("sequence_id")["next_event"]).map(codes)
    is_last = featurized["event_index"] == featurized.groupby("sequence_id")["event_index"].transform("max")
    # every other row gets no target, so only the given labels are scored
    return featurized.assign(target=next_event.where(is_last).astype("Int64"))


class Experiment:
    """runs the whole pipeline from one config and scores every model the same way"""

    def __init__(self, config):
        self.config = config
        # read once here, so change_setting can edit them before run
        self.stage_configs = {name: read_json(path) for name, path in config["stage_configs"].items()}
        self.model_configs = {name: read_json(entry["config"]) for name, entry in config["models"].items()}
        self.ML = None
        self.DL = None
        # name -> (model, the featurized splits it reads)
        self.models = {}
        # name -> train and val log loss per epoch, or per log_every rounds for the tree
        self.training_logs = {}
        # name -> what tune_DL returned, only for models with tune switched on
        self.tuned = {}


    def change_setting(self, config_name, key, value):
        """sets one stage or model setting, key like 'features.time_gap.enabled'"""
        configs = self.stage_configs if config_name in self.stage_configs else self.model_configs
        *path, last = key.split(".")
        settings = configs[config_name]
        for part in path:
            settings = settings[part]
        # a typo would otherwise add a new key and change nothing
        if last not in settings:
            raise KeyError(f"{config_name} has no setting {key}")
        settings[last] = value


    def load_splits(self):
        """our train, val and test split, plus the provided test set when it is scored"""
        splits = split_data(pd.read_csv(self.config["data_path"]), self.stage_configs["split"])
        # its labels are only read when it is scored, which happens once, at the very end
        if "provided_test" in self.config["evaluate_splits"]:
            splits["provided_test"] = pd.read_csv(self.config["provided_test"]["data_path"])
        return splits


    def prepare_data(self):
        """splits and cleans once, then featurizes once for the ML models and once for the DL models"""
        clean_config = self.stage_configs["clean"]
        splits = self.load_splits()

        fill_values = fit_fill_values(splits["train"], clean_config["missing_columns"])
        clip_bounds = fit_clip_bounds(splits["train"], clean_config["spike_columns"], clean_config["clip_quantiles"])
        cleaned = {name: clean_data(df, clean_config, fill_values, clip_bounds) for name, df in splits.items()}

        self.ML = featurize_ML.featurize(cleaned, self.stage_configs["featurize_ML"])
        self.DL = featurize_DL.featurize(cleaned, self.stage_configs["featurize_DL"])

        if "provided_test" in cleaned:
            labels = pd.read_csv(self.config["provided_test"]["labels_path"])
            ML_test = self.ML["splits"]["provided_test"]
            DL_test = self.DL["splits"]["provided_test"]
            self.ML["splits"]["provided_test"] = attach_labels(ML_test, labels, self.stage_configs["featurize_ML"]["events"])
            self.DL["splits"]["provided_test"] = attach_labels(DL_test, labels, self.DL["classes"]["event"])


    def train_models(self):
        """trains every model switched on in the config"""
        ML_splits = self.ML["splits"]
        DL_splits = self.DL["splits"]
        train = select_xy(ML_splits["train"])
        val = select_xy(ML_splits["val"])

        for name, entry in self.config["models"].items():
            if not entry["use"]:
                continue
            model_config = self.model_configs[name]
            print(f"training {name}")

            if name == "baselines":
                baselines = build_baselines(train, val, self.ML["encoders"], model_config)["models"]
                self.models.update({baseline: (model, ML_splits) for baseline, model in baselines.items()})
            elif name == "tree":
                result = train_ML(train, val, self.ML["encoders"], model_config)
                self.models[name] = (result["model"], ML_splits)
                self.training_logs[name] = result["training_log"]
            elif entry["tune"]:
                tune_config = read_json(entry["tune_config"])
                result = tune_DL(DL_splits["train"], DL_splits["val"], self.DL, tune_config, self.stage_configs["evaluate"])
                self.tuned[name] = result
                self.models[name] = (result["best_model"], DL_splits)
                self.training_logs[name] = result["training_log"]
            else:
                result = train_DL(DL_splits["train"], DL_splits["val"], self.DL, model_config)
                self.models[name] = (result["model"], DL_splits)
                self.training_logs[name] = result["training_log"]


    def evaluate_models(self):
        """one row of metrics per model and split"""
        rows = []
        for name, (model, splits) in self.models.items():
            for split in self.config["evaluate_splits"]:
                metrics = evaluate(model, splits[split], self.stage_configs["evaluate"])
                metrics.insert(0, "split", split)
                metrics.insert(0, "model", name)
                rows.append(metrics)

        results = pd.concat(rows, ignore_index=True)
        results.insert(0, "run", self.config["run_name"])
        return results


    def save_models(self):
        models_dir = Path(self.config["models_dir"]) / self.config["run_name"]
        models_dir.mkdir(parents=True, exist_ok=True)

        for name, (model, _) in self.models.items():
            # same two formats evaluate.py loads
            if isinstance(model, torch.nn.Module):
                torch.save(model, models_dir / f"{name}.pt")
            else:
                joblib.dump(model, models_dir / f"{name}.joblib")


    def save_results(self, results):
        """one results file for every run, the training logs and tuning files in a folder per run"""
        results_path = Path(self.config["results_path"])
        run_dir = results_path.parent / self.config["run_name"]
        run_dir.mkdir(parents=True, exist_ok=True)

        if results_path.exists():
            previous = pd.read_csv(results_path)
            # running a run name again replaces its old rows
            results = pd.concat([previous[previous["run"] != self.config["run_name"]], results], ignore_index=True)
        results.to_csv(results_path, index=False)

        for name, log in self.training_logs.items():
            log.to_csv(run_dir / f"{name}_training_log.csv", index=False)

        for name, tuned in self.tuned.items():
            tuned["trials"].to_csv(run_dir / f"{name}_tuning_trials.csv", index=False)
            with open(run_dir / f"{name}_best_settings.json", "w") as f:
                json.dump(tuned["best_settings"], f, indent=4)

        if "provided_test" in self.config["evaluate_splits"]:
            self.save_predictions(run_dir)


    def save_predictions(self, run_dir):
        """every model's 14 probabilities for each provided test sequence, the final predictions"""
        target_col = self.stage_configs["evaluate"]["target_column"]
        for name, (model, splits) in self.models.items():
            data = splits["provided_test"]
            class_names = self.DL["classes"]["event"] if splits is self.DL["splits"] else self.stage_configs["featurize_ML"]["events"]
            proba = np.asarray(model.predict(data.drop(columns=[target_col])))

            # attach_labels gave only each sequence's last row a target, that row ends the prefix
            is_last = data[target_col].notna().to_numpy()
            predictions = pd.DataFrame(proba[is_last], columns=list(class_names))
            predictions.insert(0, "sequence_id", data.loc[is_last, "sequence_id"].to_numpy())
            predictions.to_csv(run_dir / f"{name}_provided_test_predictions.csv", index=False)


    def run(self):
        self.prepare_data()
        self.train_models()
        self.save_models()

        results = self.evaluate_models()
        self.save_results(results)

        print(results[["model", "split", "log_loss"]].to_string(index=False))
        return results


def run_variant(config, run_name, variant):
    """one run with only the variant's models on, the ones in its tune list tuned, its settings changed"""
    tune = variant.get("tune", [])
    models = {name: {**entry, "use": name in variant["models"], "tune": name in tune} for name, entry in config["models"].items()}
    experiment = Experiment({**config, "run_name": run_name, "models": models})
    for config_name, key, value in variant.get("changes", []):
        experiment.change_setting(config_name, key, value)
    return experiment.run()


def completed_runs(results_path):
    """run names that already have rows in the results file"""
    results_path = Path(results_path)
    return set(pd.read_csv(results_path)["run"]) if results_path.exists() else set()


def run_variants(config, variants):
    """runs every variant not yet in the results file, so an interrupted loop picks up where it stopped"""
    done = completed_runs(config["results_path"])
    ran = []
    for i, (run_name, variant) in enumerate(variants.items(), start=1):
        step = f"[{i}/{len(variants)}] {run_name}"
        # a run only writes its rows once it finishes, so an interrupted run starts over
        if run_name in done:
            print(f"{step}: already in results, skipped")
            continue
        print(f"{step}: started at {time.strftime('%H:%M')}")
        start = time.time()
        run_variant(config, run_name, variant)
        print(f"{step}: done in {(time.time() - start) / 60:.1f} min")
        ran.append(run_name)
    return ran


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    # e.g. configs/ablations.json, runs only the variants not yet in results
    parser.add_argument("--variants")
    args = parser.parse_args()

    config = read_json(args.config)
    if args.variants:
        run_variants(config, read_json(args.variants))
    else:
        Experiment(config).run()
