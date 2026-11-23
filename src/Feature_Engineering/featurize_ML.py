# Turns the cleaned train, val and test csvs into featurized csvs for the ML models.
# Run from the repo root:
# python -m src.ML_Pipeline.featurize_ML --data_root_path <cleaned folder>
#     --config_path configs/featurize_ML.json --output_path <folder>
from pathlib import Path

import numpy as np
import pandas as pd

from src.ML_Pipeline.build_baselines import count_next_events, join_events
from src.utils import EVENTS, encode_events, find_split_files, load_config, parse_paths, timed

TROUBLE = ["COOLING_FAULT", "TEMP_WARNING", "VIBRATION_WARNING", "EMERGENCY_STOP"]
SENSORS = [
    "load_reading",
    "temperature_reading",
    "temp_probe_b",
    "vibration_reading",
    "vibration_probe_b",
    "pressure_reading",
    "power_draw",
    "coolant_flow",
    "control_signal",
    "ambient_index",
]
# sensors we dropped, only used to count missing values
DROPPED_SENSORS = [
    "efficiency_estimate",
    "acoustic_level",
    "telemetry_ch_1",
    "telemetry_ch_2",
    "telemetry_ch_3",
    "telemetry_ch_4",
]
TWINS = [("temperature_reading", "temp_probe_b"), ("vibration_reading", "vibration_probe_b")]


def add_next_event(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["next_event"] = df.groupby("sequence_id")["event_type"].shift(-1)
    return out


def roll_by_machine(values: pd.Series, df: pd.DataFrame, window: int, how: str) -> pd.Series:
    """Sum or mean of the last window values of the same machine."""
    rolled = values.groupby(df["sequence_id"]).rolling(window, min_periods=1).agg(how)
    # groupby puts the machine id in the index, drop it so the rows line up with df again
    return rolled.reset_index(level=0, drop=True).sort_index()


def count_since(df: pd.DataFrame, is_event: pd.Series) -> pd.Series:
    """Events since is_event was last true, empty if it was never true yet."""
    event_positions = df["event_index"].where(is_event)
    last_position = event_positions.groupby(df["sequence_id"]).ffill()
    return df["event_index"] - last_position


def build_current_row(df: pd.DataFrame) -> pd.DataFrame:
    return df[SENSORS + ["severity"]].copy()


def build_past_events(df: pd.DataFrame, steps: int) -> pd.DataFrame:
    # event_1 is the current event, event_2 the one before, and so on
    out = pd.DataFrame(index=df.index)
    for k in range(1, steps + 1):
        out["event_" + str(k)] = df.groupby("sequence_id")["event_type"].shift(k - 1)
    return out


def build_since_each_event(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for event in EVENTS:
        is_event = df["event_type"] == event
        out["since_" + event.lower()] = count_since(df, is_event)
    return out


def build_recent_event_counts(df: pd.DataFrame, window: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for event in EVENTS:
        is_event = (df["event_type"] == event).astype(float)
        out["recent_" + event.lower()] = roll_by_machine(is_event, df, window, "sum")
    return out


def build_smoothed_event_shares(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    # new = alpha * now + (1 - alpha) * old, so older events count less and less
    out = pd.DataFrame(index=df.index)
    for event in EVENTS:
        is_event = (df["event_type"] == event).astype(float)
        smoothed = is_event.groupby(df["sequence_id"]).ewm(alpha=alpha, adjust=False).mean()
        out["smoothed_" + event.lower()] = smoothed.reset_index(level=0, drop=True).sort_index()
    return out


def build_trouble_context(df: pd.DataFrame, window: int) -> pd.DataFrame:
    is_trouble = df["event_type"].isin(TROUBLE).astype(float)
    trouble_count = is_trouble.groupby(df["sequence_id"]).cumsum()
    gap = df.groupby("sequence_id")["timestamp"].diff()
    out = pd.DataFrame(index=df.index)
    out["trouble_recent"] = roll_by_machine(is_trouble, df, window, "mean")
    out["trouble_so_far"] = trouble_count / (df["event_index"] + 1)
    out["last_gap"] = gap
    out["gap_recent"] = roll_by_machine(gap, df, window, "mean")
    return out


def build_sensor_changes(df: pd.DataFrame, steps: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for sensor in SENSORS:
        earlier = df.groupby("sequence_id")[sensor].shift(steps)
        out[sensor + "_change"] = df[sensor] - earlier
    return out


# Tried features: they did not help (see tried_features.md), all switched off in the config


# did not work: no gain in the final set, since_each_event already has these counts
def build_since_key_events(df: pd.DataFrame) -> pd.DataFrame:
    is_replaced = df["event_type"] == "COMPONENT_REPLACED"
    is_trouble = df["event_type"].isin(TROUBLE)
    out = pd.DataFrame(index=df.index)
    out["since_replaced"] = count_since(df, is_replaced)
    out["since_trouble"] = count_since(df, is_trouble)
    return out


def compute_time_since(df: pd.DataFrame, is_event: pd.Series) -> pd.Series:
    event_times = df["timestamp"].where(is_event)
    last_time = event_times.groupby(df["sequence_id"]).ffill()
    return df["timestamp"] - last_time


# did not work: -0.0005 alone, no gain in the final set
def build_time_since(df: pd.DataFrame) -> pd.DataFrame:
    is_replaced = df["event_type"] == "COMPONENT_REPLACED"
    is_trouble = df["event_type"].isin(TROUBLE)
    out = pd.DataFrame(index=df.index)
    out["time_since_replaced"] = compute_time_since(df, is_replaced)
    out["time_since_trouble"] = compute_time_since(df, is_trouble)
    return out


# did not work: -0.0007 alone, no gain in the final set
def build_machine_deviation(df: pd.DataFrame) -> pd.DataFrame:
    """Each sensor minus the mean of this machine so far, missing values skipped."""
    out = pd.DataFrame(index=df.index)
    for sensor in SENSORS:
        count = df[sensor].notna().astype(float).groupby(df["sequence_id"]).cumsum()
        total = df[sensor].fillna(0).groupby(df["sequence_id"]).cumsum()
        out[sensor + "_dev"] = df[sensor] - total / count
    return out


# did not work: +0.0003, no change
def build_twin_probe_average(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for first, second in TWINS:
        out[first + "_avg"] = (df[first] + df[second]) / 2
    return out


# did not work: 0.0000, no change
def build_probe_gap(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for first, second in TWINS:
        out[first + "_probe_gap"] = (df[first] - df[second]).abs()
    return out


# did not work: 0.0000, the trees find this cut on the raw coolant flow
def build_low_cooling(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    is_low = (df["coolant_flow"] < threshold).astype(float)
    # keep it empty when coolant flow is missing, not 0
    is_low = is_low.where(df["coolant_flow"].notna())
    return pd.DataFrame({"cooling_low": is_low})


# did not work: -0.0006, below the noise limit
def build_rolling_means(df: pd.DataFrame, window: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for sensor in SENSORS:
        out[sensor + "_mean" + str(window)] = roll_by_machine(df[sensor], df, window, "mean")
    return out


# did not work: -0.0002, below the noise limit
def build_past_severity(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["severity_2"] = df.groupby("sequence_id")["severity"].shift(1)
    out["severity_3"] = df.groupby("sequence_id")["severity"].shift(2)
    return out


# did not work: +0.0004, no change
def build_position(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"history_length": df["event_index"] + 1.0})


# did not work: -0.0001, no change, missing values look random
def build_missing_sensors(df: pd.DataFrame) -> pd.DataFrame:
    is_missing = df[SENSORS + DROPPED_SENSORS].isna()
    return pd.DataFrame({"missing_sensors": is_missing.sum(axis=1).astype(float)})


def compute_ngram_chances(fit: pd.DataFrame, apply: pd.DataFrame, settings: dict) -> np.ndarray:
    """Next event chances after the last long events, or the last short events if rarely seen."""
    has_target = fit["next_event"].notna()
    y = encode_events(fit["next_event"][has_target])
    chances = []
    seen = None
    for n in [settings["long"], settings["short"]]:
        fit_keys = join_events(build_past_events(fit, n), n)[has_target.to_numpy()]
        apply_keys = join_events(build_past_events(apply, n), n)
        table = count_next_events(fit_keys, y, settings["smoothing"])
        chances.append(table.reindex(apply_keys).to_numpy())
        if seen is None:
            counts = pd.Series(fit_keys).value_counts()
            seen = counts.reindex(apply_keys).fillna(0).to_numpy() >= settings["min_count"]
    probs = np.where(seen[:, None], chances[0], chances[1])
    # a short key never seen in training gets equal chances
    return np.nan_to_num(probs, nan=1 / len(EVENTS))


# did not work: +0.0013, worse
def build_ngram(df: pd.DataFrame, train: pd.DataFrame, split: str, settings: dict, seed: int):
    """Counted on the training machines; the train split itself gets out-of-fold chances."""
    columns = []
    for event in EVENTS:
        columns.append("ngram_" + event.lower())
    if split != "train":
        probs = compute_ngram_chances(train, df, settings)
        return pd.DataFrame(probs, columns=columns, index=df.index)
    # every machine gets a fold, so a row never sees counts from its own machine
    machines = np.array(sorted(df["sequence_id"].unique()))
    np.random.default_rng(seed).shuffle(machines)
    fold_of = {}
    for i, machine in enumerate(machines):
        fold_of[machine] = i % settings["folds"]
    fold = df["sequence_id"].map(fold_of)
    out = pd.DataFrame(0.0, columns=columns, index=df.index)
    for k in range(settings["folds"]):
        is_fold = fold == k
        out.loc[is_fold] = compute_ngram_chances(df[~is_fold], df[is_fold], settings)
    return out


def make_featurized_name(path: Path) -> str:
    """eventflow_cleaned_train.csv becomes eventflow_cleaned_MLfeaturized_train.csv."""
    parts = path.stem.split("_")
    if len(parts) < 2 or parts[-2] != "cleaned":
        raise ValueError(path.name + ": expected a name like eventflow_cleaned_train.csv")
    parts.insert(-1, "MLfeaturized")
    return "_".join(parts) + ".csv"


@timed
def featurize(df: pd.DataFrame, split: str, train: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    features = cfg["features"]
    tables = [df[["sequence_id", "event_index"]]]
    # the test file has no next events, they are in a separate labels file
    if split != "test":
        tables.append(df[["next_event"]])
    tables.append(build_current_row(df))
    if features["past_events"]["use"]:
        tables.append(build_past_events(df, features["past_events"]["steps"]))
    if features["since_each_event"]["use"]:
        tables.append(build_since_each_event(df))
    if features["recent_event_counts"]["use"]:
        tables.append(build_recent_event_counts(df, features["recent_event_counts"]["window"]))
    if features["smoothed_event_shares"]["use"]:
        tables.append(build_smoothed_event_shares(df, features["smoothed_event_shares"]["alpha"]))
    if features["trouble_context"]["use"]:
        tables.append(build_trouble_context(df, features["trouble_context"]["window"]))
    if features["sensor_changes"]["use"]:
        tables.append(build_sensor_changes(df, features["sensor_changes"]["steps"]))
    tables = tables + build_tried_features(df, split, train, cfg)
    return pd.concat(tables, axis=1)


def build_tried_features(df: pd.DataFrame, split: str, train: pd.DataFrame, cfg: dict) -> list:
    features = cfg["features"]
    tables = []
    if features["since_key_events"]["use"]:
        tables.append(build_since_key_events(df))
    if features["time_since"]["use"]:
        tables.append(build_time_since(df))
    if features["machine_deviation"]["use"]:
        tables.append(build_machine_deviation(df))
    if features["twin_probe_average"]["use"]:
        tables.append(build_twin_probe_average(df))
    if features["probe_gap"]["use"]:
        tables.append(build_probe_gap(df))
    if features["low_cooling"]["use"]:
        tables.append(build_low_cooling(df, features["low_cooling"]["threshold"]))
    if features["rolling_means"]["use"]:
        tables.append(build_rolling_means(df, features["rolling_means"]["window"]))
    if features["past_severity"]["use"]:
        tables.append(build_past_severity(df))
    if features["position"]["use"]:
        tables.append(build_position(df))
    if features["missing_sensors"]["use"]:
        tables.append(build_missing_sensors(df))
    if features["ngram"]["use"]:
        tables.append(build_ngram(df, train, split, features["ngram"], cfg["seed"]))
    return tables


def main():
    args = parse_paths("Featurize the cleaned csvs for the ML models.")
    cfg = load_config(args.config_path)
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    files = find_split_files(args.data_root_path)
    # the n-gram feature counts on the training machines for every split
    train = add_next_event(pd.read_csv(files["train"]))
    for split, path in files.items():
        # check the name first, so a wrong file stops the run before any work
        name = make_featurized_name(path)
        df = add_next_event(pd.read_csv(path))
        features = featurize(df, split, train, cfg)
        features.to_csv(output / name, index=False)
        print(split, "->", name, features.shape)


if __name__ == "__main__":
    main()
