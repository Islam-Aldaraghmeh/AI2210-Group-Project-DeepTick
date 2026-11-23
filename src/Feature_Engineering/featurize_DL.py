import argparse
import pandas as pd
import json
import numpy as np
from pathlib import Path
from src.utils import split_siblings


def sort_sequences(df):
    """every feature below depends on time order inside a sequence"""
    return df.sort_values(["sequence_id", "event_index"], kind="stable").reset_index(drop=True)


def pattern_codes(event_ids, seq, size, base):
    """the last size events as one integer, each event is one digit in base"""
    code = np.zeros(len(event_ids), dtype=np.int64)
    for j in range(size):
        code += event_ids.groupby(seq).shift(j).fillna(0).astype(np.int64).to_numpy() * base ** j
    return code


def describe_pattern(code, size, base, classes):
    """readable pattern name, oldest event first, like 'RECOVERY|TEMP_WARNING'"""
    ids = [(code // base ** j) % base for j in range(size)]
    return "|".join(classes[i - 1] if i > 0 else "<none>" for i in reversed(ids))


def fit_patterns(train, config, vocab, base):
    """codes for event patterns common in train, rare ones share code 0 so they aren't learned"""
    p = config["features"]["pattern_ids"]
    event_ids = train["event_type"].map(vocab["event_type"]).fillna(0).astype(int)
    patterns = {}
    for size in p["sizes"]:
        counts = pd.Series(pattern_codes(event_ids, train["sequence_id"].to_numpy(), size, base)).value_counts()
        kept = sorted(counts[counts >= p["min_count"]].index)
        patterns[size] = {int(c): i + 1 for i, c in enumerate(kept)}
    return patterns


def fit_state(train, config):
    """class list, category codes and pattern codes, learned from train only"""
    classes = sorted(train["event_type"].dropna().unique())
    vocab_cols = {"event_type"}
    if config["features"]["categorical"]["enabled"]:
        vocab_cols |= set(config["features"]["categorical"]["cols"])

    # code 0 is left for categories never seen in train
    vocab = {col: {v: i + 1 for i, v in enumerate(sorted(train[col].dropna().unique()))} for col in sorted(vocab_cols)}

    patterns = {}
    if config["features"]["pattern_ids"]["enabled"]:
        patterns = fit_patterns(train, config, vocab, len(classes) + 1)

    out = {
        "classes": classes,
        "vocab": vocab,
        "patterns": patterns,
        }
    return out


def build_context(df, config, state):
    """per-row values that many feature groups share"""
    seq = df["sequence_id"].to_numpy()
    events = df["event_type"]
    timestamps = df["timestamp"].astype(float)

    out = {
        "df": df,
        "seq": seq,
        "pos": df.groupby("sequence_id").cumcount(),
        "events": events,
        "event_ids": events.map(state["vocab"]["event_type"]).fillna(0).astype(int),
        "timestamps": timestamps,
        "gaps": timestamps.groupby(seq).diff().fillna(0.0),
        "is_trouble": events.isin(config["event_sets"]["trouble"]),
        "is_repair": events.isin(config["event_sets"]["repair"]),
        "sensor_cols": config["sensor_cols"],
        "classes": state["classes"],
        "vocab": state["vocab"],
        "patterns": state["patterns"],
        }
    return out


def squash(x, clip, use_log1p):
    """caps and log-compresses long-tailed counts and gaps so they are easier to learn from"""
    if clip is not None:
        x = x.clip(upper=clip)
    return np.log1p(x) if use_log1p else x


def rows_since(ctx, mask):
    """rows since mask was last true, position + 1 if it never was"""
    last = ctx["pos"].where(mask).groupby(ctx["seq"]).ffill()
    return (ctx["pos"] - last).fillna(ctx["pos"] + 1)


def window_sum(ctx, x, window):
    """sum of x over the last window rows of its sequence, current row included"""
    running = x.groupby(ctx["seq"]).cumsum()
    return running - running.groupby(ctx["seq"]).shift(window).fillna(0)


# every feature on row n uses only rows 0..n of the same sequence

# current event
def build_categorical(ctx, p):
    """category codes learned from train, the model embeds each one"""
    return {f"{col}_id": ctx["df"][col].map(ctx["vocab"][col]).fillna(0).astype(int) for col in p["cols"]}


def build_sensors_current(ctx, p):
    """the cleaned sensor readings at this event"""
    return {c: ctx["df"][c] for c in ctx["sensor_cols"]}


# event history
def build_event_lags(ctx, p):
    """the event k rows back, 0 if there is none yet"""
    return {f"event_lag_{k}_id": ctx["event_ids"].groupby(ctx["seq"]).shift(k).fillna(0).astype(int) for k in p["lags"]}


def build_since_event_type(ctx, p):
    """for each event type, rows since it last happened"""
    return {f"since_{name.lower()}": squash(rows_since(ctx, ctx["events"] == name), p["clip"], p["log1p"])
            for name in ctx["classes"]}


def build_window_counts(ctx, p):
    """for each event type, how often it happened in the last window rows"""
    w = p["window"]
    return {f"count_last{w}_{name.lower()}": window_sum(ctx, (ctx["events"] == name).astype(float), w)
            for name in ctx["classes"]}


def build_trouble_stats(ctx, p):
    """share of trouble events and mean gap over the last window rows"""
    w = p["window"]
    # a sequence has fewer than w rows at its start
    n_rows = np.minimum(ctx["pos"] + 1, w)
    out = {
        f"trouble_share_last{w}": window_sum(ctx, ctx["is_trouble"].astype(float), w) / n_rows,
        f"mean_gap_last{w}": window_sum(ctx, ctx["gaps"], w) / n_rows,
        }
    return out


def build_since_repair_problem(ctx, p):
    """rows since the last repair and since the last trouble event"""
    out = {
        "events_since_repair": squash(rows_since(ctx, ctx["is_repair"]), p["clip"], p["log1p"]),
        "events_since_problem": squash(rows_since(ctx, ctx["is_trouble"]), p["clip"], p["log1p"]),
        }
    return out


def build_smoothed_shares(ctx, p):
    """fading share of each event type: new = alpha * now + (1 - alpha) * old"""
    onehot = pd.DataFrame({name: (ctx["events"] == name).astype(float) for name in ctx["classes"]})
    smooth = onehot.groupby(ctx["seq"], sort=False).ewm(alpha=p["alpha"], adjust=False).mean()
    # groupby puts the sequence in the index, drop it so rows line up again
    smooth = smooth.reset_index(level=0, drop=True).sort_index()
    return {f"ewm_share_{name.lower()}": smooth[name] for name in ctx["classes"]}


def build_streaks(ctx, p):
    """how long the current event has repeated, and the event before the streak"""
    # lag columns can't tell a streak of 5 from a streak of 50
    ids, seq = ctx["event_ids"], ctx["seq"]
    prev = ids.groupby(seq).shift(1)
    is_new_run = (ids != prev) | (ctx["pos"] == 0)
    run_number = is_new_run.astype(int).groupby(seq).cumsum().to_numpy()
    length = pd.Series(1, index=ids.index).groupby([seq, run_number], sort=False).cumsum()
    out = {
        "run_length": squash(length, p["clip"], p["log1p"]),
        "last_different_event_id": prev.where(is_new_run).groupby(seq).ffill().fillna(0).astype(int),
        }
    return out


def build_machine_profile(ctx, p):
    """over the whole history so far: share of each event, share of trouble, mean gap"""
    seq, n_rows = ctx["seq"], ctx["pos"] + 1
    out = {}
    for name in ctx["classes"]:
        out[f"history_share_{name.lower()}"] = (ctx["events"] == name).astype(float).groupby(seq).cumsum() / n_rows
    out["history_trouble_share"] = ctx["is_trouble"].astype(float).groupby(seq).cumsum() / n_rows
    out["history_mean_gap"] = ctx["gaps"].groupby(seq).cumsum() / np.maximum(ctx["pos"], 1)
    return out


def build_severity_history(ctx, p):
    """severity a few rows back, and its mean and maximum over the last window rows"""
    col, w = p["col"], p["window"]
    x = ctx["df"][col].astype(float)
    by_seq = x.groupby(ctx["seq"])
    out = {f"{col}_lag_{k}": by_seq.shift(k).fillna(0.0) for k in p["lags"]}
    out[f"{col}_mean_last{w}"] = window_sum(ctx, x, w) / np.minimum(ctx["pos"] + 1, w)
    shifted = np.column_stack([by_seq.shift(k).to_numpy() for k in range(w)])
    out[f"{col}_max_last{w}"] = np.nanmax(shifted, axis=1)
    return out


def build_pattern_ids(ctx, p):
    """the last few events as one category id, patterns rare in train get id 0"""
    base = len(ctx["classes"]) + 1
    out = {}
    for size in p["sizes"]:
        codes = pattern_codes(ctx["event_ids"], ctx["seq"], size, base)
        out[f"pattern{size}_id"] = pd.Series(codes).map(ctx["patterns"][size]).fillna(0).astype(int)
    return out


def build_position(ctx, p):
    """how far into its sequence this row is"""
    return {"position": np.log1p(ctx["pos"]) if p["log1p"] else ctx["pos"]}


# sensors
def build_sensor_diff(ctx, p):
    """each sensor now minus the same sensor lag rows ago"""
    out = {}
    for c in p["cols"] or ctx["sensor_cols"]:
        x = ctx["df"][c]
        out[f"{c}_diff{p['lag']}"] = (x - x.groupby(ctx["seq"]).shift(p["lag"])).fillna(0.0)
    return out


def build_sensor_deviation(ctx, p):
    """each sensor minus its sequence's running mean, since every machine has its own normal level"""
    out = {}
    for c in p["cols"] or ctx["sensor_cols"]:
        x = ctx["df"][c]
        out[f"{c}_dev_mean"] = x - x.groupby(ctx["seq"]).cumsum() / (ctx["pos"] + 1)
    return out


def build_sensor_dynamics(ctx, p):
    """per sensor: change over several lags, and spread over the last std_window rows"""
    w = p["std_window"]
    n = np.minimum(ctx["pos"] + 1, w)
    out = {}
    for c in p["cols"] or ctx["sensor_cols"]:
        x = ctx["df"][c]
        for k in p["diff_lags"]:
            out[f"{c}_diff{k}"] = (x - x.groupby(ctx["seq"]).shift(k)).fillna(0.0)
        # sample variance from running sums, undefined on a single row
        var = (window_sum(ctx, x ** 2, w) - window_sum(ctx, x, w) ** 2 / n) / (n - 1).replace(0, np.nan)
        out[f"{c}_roll_std{w}"] = np.sqrt(var.clip(lower=0)).fillna(0.0)
    return out

# time between events
def build_time_gap(ctx, p):
    """time since the previous event"""
    return {"time_gap_prev": np.log1p(ctx["gaps"]) if p["log1p"] else ctx["gaps"]}


def build_clock_since_repair_problem(ctx, p):
    """clock time since the last repair or trouble event, or since the sequence start"""
    ts, seq = ctx["timestamps"], ctx["seq"]
    start = ts.groupby(seq).transform("first")
    out = {}
    for tag, mask in [("repair", ctx["is_repair"]), ("problem", ctx["is_trouble"])]:
        clock = ts - ts.where(mask).groupby(seq).ffill().fillna(start)
        out[f"clock_since_{tag}"] = np.log1p(clock) if p["log1p"] else clock
    return out


def build_time_gap_dynamics(ctx, p):
    """earlier gaps, and whether events are speeding up: short mean gap over long mean gap"""
    gaps, pos = ctx["gaps"], ctx["pos"]
    out = {}
    for k in p["lags"]:
        lagged = gaps.groupby(ctx["seq"]).shift(k).fillna(0.0)
        out[f"time_gap_lag_{k}"] = np.log1p(lagged) if p["log1p"] else lagged
    short, long = p["short_window"], p["long_window"]
    mean_short = window_sum(ctx, gaps, short) / np.minimum(pos + 1, short)
    mean_long = window_sum(ctx, gaps, long) / np.minimum(pos + 1, long)
    # above 1 means gaps are getting longer
    ratio = (mean_short / mean_long.where(mean_long > 0)).fillna(1.0)
    out["gap_ratio"] = np.log(ratio.clip(lower=1e-6)) if p["log_ratio"] else ratio
    return out


FEATURE_GROUPS = {
    "categorical": build_categorical,
    "sensors_current": build_sensors_current,
    "event_lags": build_event_lags,
    "since_event_type": build_since_event_type,
    "window_counts": build_window_counts,
    "trouble_stats": build_trouble_stats,
    "since_repair_problem": build_since_repair_problem,
    "smoothed_shares": build_smoothed_shares,
    "streaks": build_streaks,
    "machine_profile": build_machine_profile,
    "severity_history": build_severity_history,
    "pattern_ids": build_pattern_ids,
    "position": build_position,
    "sensor_diff": build_sensor_diff,
    "sensor_deviation": build_sensor_deviation,
    "sensor_dynamics": build_sensor_dynamics,
    "time_gap": build_time_gap,
    "clock_since_repair_problem": build_clock_since_repair_problem,
    "time_gap_dynamics": build_time_gap_dynamics,
    }


def build_features(df, config, state):
    """unscaled features and targets for one split, plus the group of every feature column"""
    ctx = build_context(df, config, state)
    columns = {}
    groups = {}
    for name, p in config["features"].items():
        if not p["enabled"]:
            continue
        for col, values in FEATURE_GROUPS[name](ctx, p).items():
            # sensor_diff and sensor_dynamics can both make e.g. load_reading_diff3
            if col in columns:
                raise ValueError(f"duplicate feature column: {col}")
            columns[col] = pd.Series(np.asarray(values), index=df.index)
            groups[col] = name

    # the only values that look forward, they are labels and never inputs
    next_event = ctx["events"].groupby(ctx["seq"]).shift(-1)
    class_index = {name: i for i, name in enumerate(state["classes"])}
    targets = {
        "sequence_id": df["sequence_id"],
        "event_index": df["event_index"],
        "target": next_event.map(class_index).astype("Int64"),
        }
    next_gap = config["targets"]["next_gap"]
    if next_gap["enabled"]:
        gap = ctx["timestamps"].groupby(ctx["seq"]).shift(-1) - ctx["timestamps"]
        targets["next_gap"] = np.log1p(gap) if next_gap["log1p"] else gap

    return pd.concat([pd.DataFrame(targets), pd.DataFrame(columns)], axis=1), groups


def embedding_size(col, group, state):
    """number of ids plus one, since id 0 means unknown or none"""
    if group == "categorical":
        return len(state["vocab"][col.removesuffix("_id")]) + 1
    if group == "pattern_ids":
        return len(state["patterns"][int(col.removeprefix("pattern").removesuffix("_id"))]) + 1
    if group in ["event_lags", "streaks"]:
        return len(state["classes"]) + 1
    raise ValueError(f"no embedding size rule for {col} in group {group}")


def describe_columns(groups, state):
    """kind of every feature column: id gets embedded, num gets scaled"""
    rows = []
    for col, group in groups.items():
        row = {"column": col, "group": group, "kind": "num", "embedding_size": None}
        if col.endswith("_id"):
            row["kind"] = "id"
            row["embedding_size"] = embedding_size(col, group, state)
        rows.append(row)
    return pd.DataFrame(rows).astype({"embedding_size": "Int64"})


def describe_vocab(state):
    """every category and pattern next to its code, so ids can be read back"""
    base = len(state["classes"]) + 1
    rows = [{"column": col, "value": v, "id": i} for col, codes in state["vocab"].items() for v, i in codes.items()]
    for size, codes in state["patterns"].items():
        rows += [{"column": f"pattern{size}_id", "value": describe_pattern(code, size, base, state["classes"]), "id": i}
                 for code, i in codes.items()]
    return pd.DataFrame(rows)


def fit_scaler(features, columns):
    """train mean and spread of every num column"""
    cols = columns.loc[columns["kind"] == "num", "column"].tolist()
    # a constant column gets spread 1 so we never divide by zero
    std = features[cols].std(ddof=0).replace(0, 1.0)
    return pd.DataFrame({"column": cols, "mean": features[cols].mean().to_numpy(), "std": std.to_numpy()})


def apply_scaler(features, stats):
    cols = stats["column"].tolist()
    scaled = features.copy()
    scaled[cols] = (features[cols] - stats["mean"].to_numpy()) / stats["std"].to_numpy()
    return scaled


def featurize(splits, config):
    """featurizes every split, codes and scaling are learned from train only"""

    splits = {name: sort_sequences(df) for name, df in splits.items()}
    state = fit_state(splits["train"], config)
    built = {name: build_features(df, config, state) for name, df in splits.items()}
    columns = describe_columns(built["train"][1], state)
    stats = fit_scaler(built["train"][0], columns)

    out = {
        "splits": {},
        "classes": pd.DataFrame({"class_index": range(len(state["classes"])), "event": state["classes"]}),
        "vocab": describe_vocab(state),
        "scaler_stats": stats,
        "feature_columns": columns,
        }
    for name, (features, _) in built.items():
        out["splits"][name] = apply_scaler(features, stats) if config["scaling"] == "standard" else features

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    artifacts_dir = output_dir / "DL_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r") as f:
        config = json.load(f)

    paths, prefix = split_siblings(args.train_path)
    if not prefix.endswith("_cleaned"):
        raise ValueError(f"expected a cleaned train file, got {args.train_path}, run clean_data.py first")
    splits = {name: pd.read_csv(path) for name, path in paths.items()}

    out = featurize(splits, config)

    for name, data in out["splits"].items():
        data.to_csv(output_dir / f"{prefix}_DLfeaturized_{name}.csv", index=False, float_format=config["float_format"])
    for name in ["classes", "vocab", "scaler_stats", "feature_columns"]:
        out[name].to_csv(artifacts_dir / f"{name}.csv", index=False)
