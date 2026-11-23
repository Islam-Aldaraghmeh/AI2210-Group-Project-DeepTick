import argparse
import pandas as pd
import json
import joblib
import numpy as np
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from src.utils import split_siblings, encode_events, split_columns, join_events, count_next_events, timed


def add_next_event(df):
    """the event after this one in the same sequence, empty on the last row"""
    out = df.copy()
    out["next_event"] = df.groupby("sequence_id")["event_type"].shift(-1)
    return out


def roll_by_sequence(values, df, window, how):
    """sum or mean of the last window values of the same sequence"""
    rolled = values.groupby(df["sequence_id"]).rolling(window, min_periods=1).agg(how)
    # groupby puts the sequence in the index, drop it so rows line up with df again
    return rolled.reset_index(level=0, drop=True).sort_index()


def count_since(df, is_event):
    """events since is_event was last true, empty if it never was"""
    last_position = df["event_index"].where(is_event).groupby(df["sequence_id"]).ffill()
    return df["event_index"] - last_position


def compute_time_since(df, is_event):
    """clock time since is_event was last true"""
    last_time = df["timestamp"].where(is_event).groupby(df["sequence_id"]).ffill()
    return df["timestamp"] - last_time


# every feature on a row uses only the events up to that row

# current event
def build_current_row(df, sensors):
    """the sensor readings and severity of the current event"""
    return df[sensors + ["severity"]].copy()


# event history
def build_past_events(df, steps):
    """the last few event types, event_1 is the current event"""
    out = pd.DataFrame(index=df.index)
    for k in range(1, steps + 1):
        out[f"event_{k}"] = df.groupby("sequence_id")["event_type"].shift(k - 1)
    return out


def build_since_each_event(df, events):
    """events since each event type last happened"""
    out = pd.DataFrame(index=df.index)
    for event in events:
        out[f"since_{event.lower()}"] = count_since(df, df["event_type"] == event)
    return out


def build_recent_event_counts(df, events, window):
    """how often each event type happened in the last window events"""
    out = pd.DataFrame(index=df.index)
    for event in events:
        is_event = (df["event_type"] == event).astype(float)
        out[f"recent_{event.lower()}"] = roll_by_sequence(is_event, df, window, "sum")
    return out


def build_smoothed_event_shares(df, events, alpha):
    """fading share of each event type: new = alpha * now + (1 - alpha) * old"""
    out = pd.DataFrame(index=df.index)
    for event in events:
        is_event = (df["event_type"] == event).astype(float)
        smoothed = is_event.groupby(df["sequence_id"]).ewm(alpha=alpha, adjust=False).mean()
        out[f"smoothed_{event.lower()}"] = smoothed.reset_index(level=0, drop=True).sort_index()
    return out


def build_trouble_context(df, trouble, window):
    """share of trouble events recently and so far, and the time gaps"""
    is_trouble = df["event_type"].isin(trouble).astype(float)
    gap = df.groupby("sequence_id")["timestamp"].diff()
    out = pd.DataFrame(index=df.index)
    out["trouble_recent"] = roll_by_sequence(is_trouble, df, window, "mean")
    out["trouble_so_far"] = is_trouble.groupby(df["sequence_id"]).cumsum() / (df["event_index"] + 1)
    out["last_gap"] = gap
    out["gap_recent"] = roll_by_sequence(gap, df, window, "mean")
    return out


def build_since_key_events(df, trouble):
    """events since the last replacement and the last trouble event"""
    out = pd.DataFrame(index=df.index)
    out["since_replaced"] = count_since(df, df["event_type"] == "COMPONENT_REPLACED")
    out["since_trouble"] = count_since(df, df["event_type"].isin(trouble))
    return out


def build_time_since(df, trouble):
    """clock time since the last replacement and the last trouble event"""
    out = pd.DataFrame(index=df.index)
    out["time_since_replaced"] = compute_time_since(df, df["event_type"] == "COMPONENT_REPLACED")
    out["time_since_trouble"] = compute_time_since(df, df["event_type"].isin(trouble))
    return out


def build_past_severity(df):
    """severity of the 2nd and 3rd last events"""
    out = pd.DataFrame(index=df.index)
    out["severity_2"] = df.groupby("sequence_id")["severity"].shift(1)
    out["severity_3"] = df.groupby("sequence_id")["severity"].shift(2)
    return out


def build_position(df):
    """how many events the sequence has had so far"""
    return pd.DataFrame({"history_length": df["event_index"] + 1.0})


def compute_ngram_chances(fit, apply, settings, events):
    """next event probabilities after the last long events, or the last short ones if rarely seen"""
    has_target = fit["next_event"].notna()
    y = encode_events(fit["next_event"][has_target], events)
    chances = []
    seen = None
    for n in [settings["long"], settings["short"]]:
        fit_keys = join_events(build_past_events(fit, n), n)[has_target.to_numpy()]
        apply_keys = join_events(build_past_events(apply, n), n)
        chances.append(count_next_events(fit_keys, y, settings["smoothing"], len(events)).reindex(apply_keys).to_numpy())
        if seen is None:
            counts = pd.Series(fit_keys).value_counts()
            seen = counts.reindex(apply_keys).fillna(0).to_numpy() >= settings["min_count"]
    probs = np.where(seen[:, None], chances[0], chances[1])
    # a short key never seen in training gets equal chances
    return np.nan_to_num(probs, nan=1 / len(events))


def build_ngram(df, train, split, settings, seed, events):
    """n-gram probabilities counted on train, the train split itself gets out-of-fold counts"""
    columns = [f"ngram_{event.lower()}" for event in events]
    if split != "train":
        return pd.DataFrame(compute_ngram_chances(train, df, settings, events), columns=columns, index=df.index)

    # every sequence gets a fold, so a row never sees counts from its own sequence
    sequences = np.array(sorted(df["sequence_id"].unique()))
    np.random.default_rng(seed).shuffle(sequences)
    fold = df["sequence_id"].map({seq: i % settings["folds"] for i, seq in enumerate(sequences)})
    out = pd.DataFrame(0.0, columns=columns, index=df.index)
    for k in range(settings["folds"]):
        is_fold = fold == k
        out.loc[is_fold] = compute_ngram_chances(df[~is_fold], df[is_fold], settings, events)
    return out


# sensors
def build_sensor_changes(df, sensors, steps):
    """each sensor now minus its value steps events back"""
    out = pd.DataFrame(index=df.index)
    for sensor in sensors:
        out[f"{sensor}_change"] = df[sensor] - df.groupby("sequence_id")[sensor].shift(steps)
    return out


def build_machine_deviation(df, sensors):
    """each sensor minus its sequence's mean so far, missing values skipped"""
    out = pd.DataFrame(index=df.index)
    for sensor in sensors:
        count = df[sensor].notna().astype(float).groupby(df["sequence_id"]).cumsum()
        total = df[sensor].fillna(0).groupby(df["sequence_id"]).cumsum()
        out[f"{sensor}_dev"] = df[sensor] - total / count
    return out


def build_twin_probe_average(df, twins):
    """mean of each pair of twin probes"""
    out = pd.DataFrame(index=df.index)
    for first, second in twins:
        out[f"{first}_avg"] = (df[first] + df[second]) / 2
    return out


def build_probe_gap(df, twins):
    """absolute difference between the two probes of each pair"""
    out = pd.DataFrame(index=df.index)
    for first, second in twins:
        out[f"{first}_probe_gap"] = (df[first] - df[second]).abs()
    return out


def build_low_cooling(df, threshold):
    """1 when coolant flow is below the threshold, empty when it is missing"""
    is_low = (df["coolant_flow"] < threshold).astype(float)
    return pd.DataFrame({"cooling_low": is_low.where(df["coolant_flow"].notna())})


def build_rolling_means(df, sensors, window):
    """mean of each sensor over the last window events"""
    out = pd.DataFrame(index=df.index)
    for sensor in sensors:
        out[f"{sensor}_mean{window}"] = roll_by_sequence(df[sensor], df, window, "mean")
    return out


def build_missing_sensors(df, sensors):
    """number of missing sensor values in the row"""
    return pd.DataFrame({"missing_sensors": df[sensors].isna().sum(axis=1).astype(float)})


def build_event_features(df, split, train, config):
    """the event history features switched on in the config"""
    features = config["features"]
    tables = []
    if features["past_events"]["use"]:
        tables.append(build_past_events(df, features["past_events"]["steps"]))
    if features["since_each_event"]["use"]:
        tables.append(build_since_each_event(df, config["events"]))
    if features["recent_event_counts"]["use"]:
        tables.append(build_recent_event_counts(df, config["events"], features["recent_event_counts"]["window"]))
    if features["smoothed_event_shares"]["use"]:
        tables.append(build_smoothed_event_shares(df, config["events"], features["smoothed_event_shares"]["alpha"]))
    if features["trouble_context"]["use"]:
        tables.append(build_trouble_context(df, config["trouble_events"], features["trouble_context"]["window"]))
    if features["since_key_events"]["use"]:
        tables.append(build_since_key_events(df, config["trouble_events"]))
    if features["time_since"]["use"]:
        tables.append(build_time_since(df, config["trouble_events"]))
    if features["past_severity"]["use"]:
        tables.append(build_past_severity(df))
    if features["position"]["use"]:
        tables.append(build_position(df))
    if features["ngram"]["use"]:
        tables.append(build_ngram(df, train, split, features["ngram"], config["seed"], config["events"]))
    return tables


def build_sensor_features(df, config):
    """the sensor features switched on in the config"""
    features = config["features"]
    tables = []
    if features["sensor_changes"]["use"]:
        tables.append(build_sensor_changes(df, config["sensors"], features["sensor_changes"]["steps"]))
    if features["machine_deviation"]["use"]:
        tables.append(build_machine_deviation(df, config["sensors"]))
    if features["twin_probe_average"]["use"]:
        tables.append(build_twin_probe_average(df, config["twin_probes"]))
    if features["probe_gap"]["use"]:
        tables.append(build_probe_gap(df, config["twin_probes"]))
    if features["low_cooling"]["use"]:
        tables.append(build_low_cooling(df, features["low_cooling"]["threshold"]))
    if features["rolling_means"]["use"]:
        tables.append(build_rolling_means(df, config["sensors"], features["rolling_means"]["window"]))
    if features["missing_sensors"]["use"]:
        tables.append(build_missing_sensors(df, config["sensors"]))
    return tables


@timed
def build_features(df, split, train, config):
    """all switched-on features of one split, side by side"""
    # the target is the next event as a code 0..13, in the order of the config list
    codes = {name: i for i, name in enumerate(config["events"])}
    ids = df[["sequence_id", "event_index"]].assign(target=df["next_event"].map(codes).astype("Int64"))
    tables = [ids, build_current_row(df, config["sensors"])]
    tables += build_event_features(df, split, train, config)
    tables += build_sensor_features(df, config)
    return pd.concat(tables, axis=1)


def fit_encoders(train_features, config):
    """text column encoders fitted on train, one for trees and one for linear models"""
    X = train_features.drop(columns=["sequence_id", "event_index", "target"])
    text_cols, _ = split_columns(X)
    # trees handle missing codes, so unseen or missing categories stay missing
    tree = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)
    # an unseen category gets all zeros
    linear = OneHotEncoder(handle_unknown="ignore")
    out = {
        "tree": tree.fit(X[text_cols]),
        "linear": linear.fit(X[text_cols]),
        }
    return out


def featurize(splits, config):
    """featurizes every split, n-gram counts and encoders are learned from train only"""

    train = add_next_event(splits["train"])
    features = {name: build_features(add_next_event(df), name, train, config) for name, df in splits.items()}

    out = {
        "splits": features,
        "encoders": fit_encoders(features["train"], config),
        }
    return out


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
    if not prefix.endswith("_cleaned"):
        raise ValueError(f"expected a cleaned train file, got {args.train_path}, run clean_data.py first")
    splits = {name: pd.read_csv(path) for name, path in paths.items()}

    out = featurize(splits, config)

    for name, data in out["splits"].items():
        data.to_csv(output_dir / f"{prefix}_MLfeaturized_{name}.csv", index=False)
    joblib.dump(out["encoders"], output_dir / f"{prefix}_MLencoders.joblib")
