"""featurize_DL.py: turn cleaned EventFlow CSVs into featurized CSVs for a deep learning model.

Usage:
    python featurize_DL.py --data_root_path <folder> --config_path <json> --output_path <folder>

Input : every <name>_cleaned_{train,val,test}.csv in the folder. A file whose last "_" part is a split
        name but whose part before it is not "cleaned" raises an error. Files whose last part is not a
        split name (e.g. eventflow_test_labels.csv) are ignored.
Output: <name>_cleaned_DLfeaturized_{train,val,test}.csv, plus featurize_artifacts/ with what was fitted
        on the train file (classes, vocabularies, scaler statistics, the list of feature columns, and
        embedding_sizes.csv: the table size to use for each integer-id column).

One output row per input event, in chronological order within each sequence:
    id_col, order_col, next_event, target, [next_gap], <feature columns>
  next_event / target : the event that follows this row in its sequence (name / class index 0..K-1).
                        Empty on the last row of every sequence. For the test file that last row is the
                        prediction point; its true label stays in the separate labels file.
  next_gap            : optional second target, the time until the next event (never a feature).
  *_id columns        : integers, 1..V for known categories, 0 for unknown / padding.
                        event_type_id - 1 == class index used in `target`.

What happens, in order:
  1. read the config and find the cleaned train / val / test files
  2. read each file and sort it: by machine, then by event order
  3. learn from the TRAIN file only: the event list, the number codes of the categories, the common event patterns
  4. for every file, build the columns of each feature group the config switches on
     (each group looks only at the current and earlier rows of a machine)
  5. add the answer columns: the next event (and optionally the time to it)
  6. learn the scaling (mean and spread) from the TRAIN file only, then apply it to all three files
  7. write the three CSVs and the saved lists (featurize_artifacts/)

Every feature is causal: the value on row n only uses rows 0..n of the same sequence.
Everything learned from data (class list, vocabularies, scaler) is fitted on the train file only.

All choices (which features, windows, lags, event sets, scaling) come from the JSON config.
There is no randomness in featurization; the config seed is recorded in run_info.csv for later stages.

Feature groups are in four sections below, ordered by what we know about them for the deep model: CORE INPUTS
(always needed), HISTORY FEATURES and ADDED GROUPS (candidates, decided by the GRU tests) and OTHER OPTIONS (not
tested on the GRU yet). A group runs only if config["features"][group]["enabled"] is true.
Once a group has been tested on its own on the GRU, it belongs in a KEPT section if it lowers the validation log
loss and in a TRIED section if it does not. Its code is never deleted.

To add a feature group:
  - write a function f(ctx, p) that calls ctx.add(name, values, kind) for each new column, where kind is
      "id"   a category code (the model turns it into a learned vector),
      "num"  a number (scaled with the train mean and spread),
      "flag" a 0/1 column (left as it is);
  - register it in GROUPS with its default parameters;
  - add a block with "enabled" to the config.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# the split names we look for in file names, and the two words the file-name rules use
SPLITS = ("train", "val", "test")
CLEANED_TOKEN = "cleaned"
OUTPUT_TOKEN = "DLfeaturized"


# files and config
def load_config(path):
    with open(path) as f:
        return json.load(f)


def find_cleaned_inputs(root):
    """Map split -> (file stem without the split part, path). Enforces '..._cleaned_<split>.csv'."""
    inputs = {}
    for path in sorted(Path(root).glob("*.csv")):
        parts = path.stem.split("_")  # e.g. eventflow_cleaned_train -> [eventflow, cleaned, train]
        split = parts[-1]
        if split not in SPLITS:
            continue  # not a split file (for example a labels file): ignore it
        if len(parts) < 2 or parts[-2] != CLEANED_TOKEN:
            # a split file that was not cleaned first: stop, as the spec requires
            raise ValueError(f"{path.name}: expected '{CLEANED_TOKEN}' right before the split part "
                             f"('{split}'). Run clean.py first.")
        inputs[split] = ("_".join(parts[:-1]), path)
    return inputs


def validate_config(cfg):
    # catch mistakes early: a misspelled group name would otherwise be ignored silently
    required = ["seed", "id_col", "order_col", "time_col", "event_col", "sensor_cols",
                "event_sets", "scaling", "targets", "features"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"config is missing keys: {missing}")
    unknown = set(cfg["features"]) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups in config: {sorted(unknown)}; known: {list(GROUPS)}")
    if cfg["scaling"] not in ("standard", "none"):
        raise ValueError("scaling must be 'standard' or 'none'")


def group_params(cfg, name):
    """Parameters of a feature group (config values over defaults), or None if the group is off."""
    group_cfg = cfg["features"].get(name)
    if not group_cfg or not group_cfg.get("enabled", False):
        return None
    return {**GROUPS[name][1], **group_cfg}  # values in the config override the defaults in GROUPS


def _pattern_codes(ev_id, id_key, size, base):
    """One integer per row for the last `size` events (current event first). Rows before the start count as 0."""
    s = pd.Series(np.asarray(ev_id))
    code = np.zeros(len(s), dtype=np.int64)
    for j in range(size):
        # the event j rows back (0 if there is none), written as one digit of a number in base `base`
        code += s.groupby(id_key, sort=False).shift(j).fillna(0).astype(np.int64).to_numpy() * base ** j
    return code


def _pattern_name(code, size, base, classes):
    """Readable name of a pattern code, oldest event first, e.g. 'EVENT_A|EVENT_B'."""
    ids = [(code // base ** j) % base for j in range(size)]
    return "|".join(classes[i - 1] if i > 0 else "<none>" for i in reversed(ids))


def sort_sequences(df, cfg):
    # time order inside each machine: every feature below depends on it
    return df.sort_values([cfg["id_col"], cfg["order_col"]], kind="stable").reset_index(drop=True)


# fitted state (train only)
def fit_state(train, cfg):
    """Class list, categorical vocabularies and pattern vocabularies, from the train file only."""
    ev_col = cfg["event_col"]
    classes = sorted(train[ev_col].dropna().unique())  # position in this sorted list = class index of the answer
    vocab_cols = {ev_col}
    cat_cfg = cfg["features"].get("categorical", {})
    if cat_cfg.get("enabled", False):
        vocab_cols |= set(cat_cfg["cols"])
    # category value -> code 1, 2, 3, ...; code 0 is kept for a value never seen in train (or empty)
    vocab = {col: {v: i + 1 for i, v in enumerate(sorted(train[col].dropna().unique()))}
             for col in sorted(vocab_cols)}

    patterns = {}
    p = group_params(cfg, "pattern_ids")
    if p:
        base = len(classes) + 1
        ev_id = train[ev_col].map(vocab[ev_col]).fillna(0).astype(int)
        key = train[cfg["id_col"]].to_numpy()
        for size in p["sizes"]:
            counts = pd.Series(_pattern_codes(ev_id, key, size, base)).value_counts()
            # patterns seen fewer than min_count times in train share code 0, so the model does not
            # learn a separate entry for combinations it has hardly seen
            kept = sorted(counts[counts >= p["min_count"]].index)
            if not kept:
                raise ValueError(f"pattern_ids: no pattern of size {size} occurs {p['min_count']} times in the "
                                 f"train file; lower min_count")
            patterns[size] = {int(c): i + 1 for i, c in enumerate(kept)}
    return {"classes": classes, "vocab": vocab, "patterns": patterns}


def fit_scaler(frame, meta):
    # mean and spread of every numeric column, measured on the train file only
    # (ids and 0/1 flags are not scaled)
    cols = [m["column"] for m in meta if m["kind"] == "num"]
    std = frame[cols].std(ddof=0).replace(0, 1.0)  # a column that never changes gets spread 1: no division by zero
    return pd.DataFrame({"column": cols, "mean": frame[cols].mean().to_numpy(), "std": std.to_numpy()})


def apply_scaler(frame, stats, cfg):
    if cfg["scaling"] == "none":
        return frame
    frame = frame.copy()
    cols = list(stats["column"])
    # (value - train mean) / train spread; the same train numbers are used for train, val and test
    frame[cols] = (frame[cols] - stats["mean"].to_numpy()) / stats["std"].to_numpy()
    return frame


# per-split context
class Ctx:
    """Everything a feature group needs for one split, plus the place to add columns."""

    def __init__(self, df, cfg, state):
        self.df, self.cfg, self.state = df, cfg, state
        self.id_key = df[cfg["id_col"]].to_numpy()  # machine id of every row: used to group, so machines never mix
        # row number inside the machine: 0, 1, 2, ...
        self.pos = pd.Series(df.groupby(cfg["id_col"], sort=False).cumcount().to_numpy(), index=df.index)
        self.ev_names = df[cfg["event_col"]]  # the event as text
        # the event as a number code (1..K, 0 if never seen in train)
        self.ev_id = self.ev_names.map(state["vocab"][cfg["event_col"]]).fillna(0).astype(int)
        self.ts = df[cfg["time_col"]].astype(float)
        self.dt = self.by_seq(self.ts).diff().fillna(0.0)  # gap since the previous event (already happened)
        self.cols, self.meta, self.group = {}, [], None  # new columns, their descriptions, and the group being built

    def by_seq(self, s):
        # every shift and running sum goes through this, so a value never crosses from one machine into the next
        return s.groupby(self.id_key, sort=False)

    def add(self, name, values, kind):
        # kind: "id" (category code), "num" (scaled number) or "flag" (0/1 left as it is)
        if name in self.cols:
            raise ValueError(f"duplicate feature column: {name}")
        self.cols[name] = pd.Series(np.asarray(values), index=self.df.index)
        self.meta.append({"column": name, "kind": kind, "group": self.group})

    def sensors(self, cols=None):
        cols = list(self.cfg["sensor_cols"] if cols is None else cols)
        absent = [c for c in cols if c not in self.df.columns]
        if absent:
            raise ValueError(f"sensor columns not in the data: {absent}")
        if self.df[cols].isna().any().any():
            # empty cells must have been filled by the cleaning step
            raise ValueError("NaN in sensor columns: the input should come from clean.py")
        return cols

    def numeric(self, col):
        if col not in self.df.columns:
            raise ValueError(f"column not in the data: {col}")
        x = self.df[col].astype(float)
        if x.isna().any():
            raise ValueError(f"NaN in {col}")
        return x

    def event_set(self, name):
        # a list of events named in the config (for example which events count as trouble), as a True/False column
        names = self.cfg["event_sets"][name]
        unknown = [e for e in names if e not in self.state["classes"]]
        if unknown:
            raise ValueError(f"event_sets['{name}'] has events not seen in train: {unknown}")
        return self.ev_names.isin(names)


def _shape(x, clip=None, log1p=False):
    # clip caps very large values; log1p compresses long tails (counts, gaps) so they are easier to learn from
    if clip is not None:
        x = x.clip(upper=clip)
    return np.log1p(x) if log1p else x


def _since(ctx, mask):
    """Rows since the last row where mask is true (0 on that row). Never seen: position + 1."""
    # row number of the last time the condition was true, carried forward inside the machine
    last = ctx.by_seq(ctx.pos.where(mask)).ffill()
    # distance back to it; if it never happened, count it as one row before the start of the history
    return (ctx.pos - last).fillna(ctx.pos + 1)


def _window_sum(ctx, s, window):
    """Sum of s over the last `window` rows (including the current one) within each sequence."""
    cs = ctx.by_seq(s).cumsum()  # running total up to this row
    # minus the running total `window` rows earlier = the sum over the last `window` rows (no loop needed)
    return cs - ctx.by_seq(cs).shift(window).fillna(0)


def _tag(name):
    return str(name).lower()


# CORE INPUTS
# What the model reads at every event: the current event, the severity and the sensor readings.
def categorical(ctx, p):
    # category -> number code (learned from train); the model turns each code into a learned vector
    for col in p["cols"]:
        ids = ctx.df[col].map(ctx.state["vocab"][col]).fillna(0).astype(int)
        ctx.add(f"{col}_id", ids, "id")


def sensors_current(ctx, p):
    # the cleaned sensor readings at this event
    for c in ctx.sensors():
        ctx.add(c, ctx.df[c], "num")


# HISTORY FEATURES
# Summaries of the recent past. On the GRU they helped as a bundle (base version against lean); which single groups
# help is decided by the one-group-at-a-time test.
def event_lags(ctx, p):
    """The event k rows back (0 = none yet)."""
    # Why it may help: the last events are given directly. A GRU can also learn this itself, so it may be redundant.
    for k in p["lags"]:
        ctx.add(f"event_lag_{k}_id", ctx.by_seq(ctx.ev_id).shift(k).fillna(0).astype(int), "id")


def time_gap(ctx, p):
    """Time since the previous event. Only gaps that already happened."""
    # Why it may help: the time between events is irregular and may carry information of its own.
    ctx.add("time_gap_prev", np.log1p(ctx.dt) if p["log1p"] else ctx.dt, "num")


def since_event_type(ctx, p):
    """For each event type, how many rows ago it last happened."""
    # Why it may help: long-range memory of when each event type last occurred, which a recurrent model
    # finds hard to keep exactly over histories of a hundred events or more.
    for name in ctx.state["classes"]:
        ctx.add(f"since_{_tag(name)}", _shape(_since(ctx, ctx.ev_names == name), p["clip"], p["log1p"]), "num")


def window_counts(ctx, p):
    """For each event type, how often it occurred in the last `window` rows."""
    # Why it may help: a summary of what happened recently. The GRU could also learn this itself.
    w = p["window"]
    for name in ctx.state["classes"]:
        ctx.add(f"count_last{w}_{_tag(name)}", _window_sum(ctx, (ctx.ev_names == name).astype(float), w), "num")


def sensor_diff(ctx, p):
    """Each sensor now minus the same sensor `lag` rows ago (0 while there is no earlier row)."""
    # Why it may help: the direction and speed of change, not only the level.
    for c in ctx.sensors(p["cols"]):
        x = ctx.df[c]
        ctx.add(f"{c}_diff{p['lag']}", (x - ctx.by_seq(x).shift(p["lag"])).fillna(0.0), "num")


def trouble_stats(ctx, p):
    """Share of trouble events in the last `window` rows, and the mean gap between those rows."""
    # Why it may help: a machine that is having trouble may behave differently from a calm one.
    w = p["window"]
    n_rows = np.minimum(ctx.pos + 1, w)  # at the start of a machine fewer than `window` rows exist
    is_trouble = ctx.event_set("trouble").astype(float)  # which events count as trouble comes from the config
    ctx.add(f"trouble_share_last{w}", _window_sum(ctx, is_trouble, w) / n_rows, "num")
    ctx.add(f"mean_gap_last{w}", _window_sum(ctx, ctx.dt, w) / n_rows, "num")


# OTHER OPTIONS
# Not tested on the GRU yet. Kept here so they can be switched on for experiments.
def since_repair_problem(ctx, p):
    # Why it might help: time since a repair or a trouble event, in rows.
    ctx.add("events_since_repair", _shape(_since(ctx, ctx.event_set("repair")), p["clip"], p["log1p"]), "num")
    ctx.add("events_since_problem", _shape(_since(ctx, ctx.event_set("trouble")), p["clip"], p["log1p"]), "num")


def sensor_deviation(ctx, p):
    """Each sensor minus this sequence's own running mean so far."""
    # Why it might help: each machine has its own normal level; this shows how far it is from its own normal.
    for c in ctx.sensors(p["cols"]):
        x = ctx.df[c]
        ctx.add(f"{c}_dev_mean", x - ctx.by_seq(x).cumsum() / (ctx.pos + 1), "num")


def clock_since_repair_problem(ctx, p):
    """Clock time since the last repair / trouble event (never: since the sequence start)."""
    # Why it might help: the same number of rows can be a short or a long time; this uses real time.
    start = ctx.by_seq(ctx.ts).transform("first")
    for tag, mask in (("repair", ctx.event_set("repair")), ("problem", ctx.event_set("trouble"))):
        last = ctx.by_seq(ctx.ts.where(mask)).ffill()
        clock = ctx.ts - last.fillna(start)
        ctx.add(f"clock_since_{tag}", np.log1p(clock) if p["log1p"] else clock, "num")


def position(ctx, p):
    """How far into the history this row is."""
    # Why it might help: some events may depend on how far into the history we are.
    ctx.add("position", np.log1p(ctx.pos) if p["log1p"] else ctx.pos, "num")


def smoothed_shares(ctx, p):
    """Exponentially smoothed share of each event type: new = alpha * now + (1 - alpha) * old."""
    # Why it might help: a fading memory of how often each event type occurs.
    onehot = pd.DataFrame({name: (ctx.ev_names == name).astype(float) for name in ctx.state["classes"]})
    smooth = (onehot.groupby(ctx.id_key, sort=False).ewm(alpha=p["alpha"], adjust=False).mean()
              .reset_index(level=0, drop=True).sort_index())
    for name in ctx.state["classes"]:
        ctx.add(f"ewm_share_{_tag(name)}", smooth[name], "num")


def cleaning_flags(ctx, p):
    """0/1 flags written by clean.py: which cells were glitches (_spike), empty (_missing), filled in (_imputed)."""
    # Why it might help: keeps a trace of which values were replaced by the cleaning, in case that is informative.
    flags = [c for c in ctx.df.columns if any(c.endswith(suffix) for suffix in p["suffixes"])]
    if not flags:
        raise ValueError(f"no columns ending in {p['suffixes']}: turn the flags on in the cleaning config")
    for c in flags:
        ctx.add(c, ctx.df[c].astype(int), "flag")


# ADDED GROUPS
# Designed for the GRU. As a bundle they did not help in the first screening (extended version against base);
# they are tested one at a time next. Each is one switch in the config.
def streaks(ctx, p):
    """How long the current event has been repeating, and which event came before the streak."""
    # Why it may help: events come in streaks, and when the last few events are all the same, a streak of 5 and a
    # streak of 50 look identical to the lag columns.
    ev = ctx.ev_id
    prev = ctx.by_seq(ev).shift(1)
    new_run = (ev != prev) | (ctx.pos == 0)  # True on the first row of each streak
    run_id = ctx.by_seq(new_run.astype(int)).cumsum().to_numpy()  # streak number inside the machine
    length = pd.Series(1, index=ev.index).groupby([ctx.id_key, run_id], sort=False).cumsum()  # rows in the streak so far
    ctx.add("run_length", _shape(length, p["clip"], p["log1p"]), "num")
    # the event just before the streak started, carried along the streak (0 if the machine began with it)
    before_run = ctx.by_seq(ev).shift(1).where(new_run)
    ctx.add("last_different_event_id", ctx.by_seq(before_run).ffill().fillna(0).astype(int), "id")


def machine_profile(ctx, p):
    """The machine's habits so far: share of each event type, share of trouble, mean gap, over its whole history."""
    # Why it may help: machines differ in their habits. This is a long-range summary that a recurrent model with
    # limited memory may not keep exactly.
    n_rows = ctx.pos + 1  # rows seen so far, including this one
    for name in ctx.state["classes"]:
        ctx.add(f"history_share_{_tag(name)}", ctx.by_seq((ctx.ev_names == name).astype(float)).cumsum() / n_rows, "num")
    trouble = ctx.event_set("trouble").astype(float)
    ctx.add("history_trouble_share", ctx.by_seq(trouble).cumsum() / n_rows, "num")
    ctx.add("history_mean_gap", ctx.by_seq(ctx.dt).cumsum() / np.maximum(ctx.pos, 1), "num")


def severity_history(ctx, p):
    """Severity one and two rows back, and its mean and maximum over the last `window` rows."""
    # Why it may help: severity before the current event may show a build-up.
    col, w = p["col"], p["window"]
    if not col:
        raise ValueError("severity_history needs the column name in the config: features.severity_history.col")
    x = ctx.numeric(col)
    for k in p["lags"]:
        ctx.add(f"{col}_lag_{k}", ctx.by_seq(x).shift(k).fillna(0.0), "num")
    ctx.add(f"{col}_mean_last{w}", _window_sum(ctx, x, w) / np.minimum(ctx.pos + 1, w), "num")
    # maximum over the last w rows: the value now and the w-1 values before it, side by side, then the row maximum
    shifted = np.column_stack([ctx.by_seq(x).shift(k).to_numpy() for k in range(w)])
    ctx.add(f"{col}_max_last{w}", np.nanmax(shifted, axis=1), "num")


def pattern_ids(ctx, p):
    """The last 2 (or 3, ...) events as one category id; patterns rarer than min_count in train get id 0."""
    # Why it may help: a lookup table can memorise common combinations of events. Large tables can overfit when
    # there is little training data.
    base = len(ctx.state["classes"]) + 1
    for size in p["sizes"]:
        if size not in ctx.state["patterns"]:
            raise ValueError("pattern vocabulary missing: fit_state must run with pattern_ids enabled")
        codes = _pattern_codes(ctx.ev_id, ctx.id_key, size, base)
        ctx.add(f"pattern{size}_id", pd.Series(codes).map(ctx.state["patterns"][size]).fillna(0).astype(int), "id")


def sensor_dynamics(ctx, p):
    """Per sensor: change over several short/long lags, and instability (std over the last `std_window` rows)."""
    # Why it may help: short and long changes and how unstable a sensor is, not only its level.
    w = p["std_window"]
    for c in ctx.sensors(p["cols"]):
        x = ctx.df[c]
        for k in p["diff_lags"]:
            ctx.add(f"{c}_diff{k}", (x - ctx.by_seq(x).shift(k)).fillna(0.0), "num")
        n = np.minimum(ctx.pos + 1, w)
        # spread over the last w rows from running sums: (sum of squares - square of sum / n) / (n - 1)
        var = (_window_sum(ctx, x ** 2, w) - _window_sum(ctx, x, w) ** 2 / n) / (n - 1).replace(0, np.nan)
        ctx.add(f"{c}_roll_std{w}", np.sqrt(var.clip(lower=0)).fillna(0.0), "num")


def time_gap_dynamics(ctx, p):
    """The two gaps before the previous one, and whether events are speeding up (recent mean gap / longer mean gap)."""
    # Why it may help: events may speed up or slow down before something happens.
    for k in p["lags"]:
        gap = ctx.by_seq(ctx.dt).shift(k).fillna(0.0)
        ctx.add(f"time_gap_lag_{k}", np.log1p(gap) if p["log1p"] else gap, "num")
    s_win, l_win = p["short_window"], p["long_window"]
    mean_short = _window_sum(ctx, ctx.dt, s_win) / np.minimum(ctx.pos + 1, s_win)
    mean_long = _window_sum(ctx, ctx.dt, l_win) / np.minimum(ctx.pos + 1, l_win)
    ratio = (mean_short / mean_long.where(mean_long > 0)).fillna(1.0)  # above 1: gaps are getting longer
    ctx.add("gap_ratio", np.log(ratio.clip(lower=1e-6)) if p["log_ratio"] else ratio, "num")


# name -> (function, default parameters). Order = column order in the output.
# The default parameters are used when the config does not give them.
GROUPS = {
    "categorical": (categorical, {"cols": []}),
    "sensors_current": (sensors_current, {}),
    "event_lags": (event_lags, {"lags": [1, 2, 3, 4]}),
    "time_gap": (time_gap, {"log1p": True}),
    "since_event_type": (since_event_type, {"clip": 100, "log1p": True}),
    "window_counts": (window_counts, {"window": 20}),
    "sensor_diff": (sensor_diff, {"lag": 3, "cols": None}),
    "trouble_stats": (trouble_stats, {"window": 10}),
    "since_repair_problem": (since_repair_problem, {"clip": 100, "log1p": True}),
    "sensor_deviation": (sensor_deviation, {"cols": None}),
    "clock_since_repair_problem": (clock_since_repair_problem, {"log1p": True}),
    "position": (position, {"log1p": True}),
    "smoothed_shares": (smoothed_shares, {"alpha": 0.3}),
    "cleaning_flags": (cleaning_flags, {"suffixes": []}),
    "streaks": (streaks, {"clip": 100, "log1p": True}),
    "machine_profile": (machine_profile, {}),
    "severity_history": (severity_history, {"col": None, "lags": [1, 2], "window": 10}),
    "pattern_ids": (pattern_ids, {"sizes": [2, 3], "min_count": 50}),
    "sensor_dynamics": (sensor_dynamics, {"cols": None, "diff_lags": [1, 10], "std_window": 10}),
    "time_gap_dynamics": (time_gap_dynamics, {"lags": [1, 2], "log1p": True, "short_window": 3,
                                              "long_window": 10, "log_ratio": True}),
}


# build and run
def build_features(df, cfg, state):
    """Unscaled featurized frame for one split (sorted by sequence, then order) and its column metadata."""
    ctx = Ctx(df, cfg, state)
    # run every group that the config switches on; each one adds its columns through ctx.add
    for name, (fn, defaults) in GROUPS.items():
        group_cfg = cfg["features"].get(name)
        if not group_cfg or not group_cfg.get("enabled", False):
            continue
        ctx.group = name
        fn(ctx, {**defaults, **group_cfg})

    class_index = {name: i for i, name in enumerate(state["classes"])}
    # THE ANSWER: the event on the NEXT row of the same machine. This is the only place that looks forward,
    # and it is a label for training and scoring, never an input feature.
    next_event = ctx.by_seq(ctx.ev_names).shift(-1)
    head = {
        cfg["id_col"]: df[cfg["id_col"]],
        cfg["order_col"]: df[cfg["order_col"]],
        "next_event": next_event,
        "target": next_event.map(class_index).astype("Int64"),  # the same answer as a class number 0..K-1
    }
    # optional second answer: the time until the next event (never used as a feature)
    gap_cfg = cfg["targets"].get("next_gap", {})
    if gap_cfg.get("enabled", False):
        gap = ctx.by_seq(ctx.ts).shift(-1) - ctx.ts
        head["next_gap"] = np.log1p(gap) if gap_cfg.get("log1p", True) else gap
    return pd.concat([pd.DataFrame(head), pd.DataFrame(ctx.cols)], axis=1), ctx.meta


def embedding_sizes(meta, state):
    """For every integer-id column, the size of its embedding table: number of ids plus 1 (id 0 = none/unknown)."""
    event_size = len(state["classes"]) + 1
    rows = []
    for m in meta:
        if m["kind"] != "id":
            continue
        col, group = m["column"], m["group"]
        if group == "categorical":
            size = len(state["vocab"][col[: -len("_id")]]) + 1
        elif group in ("event_lags", "streaks"):
            size = event_size  # these columns hold event codes
        elif group == "pattern_ids":
            size = len(state["patterns"][int(col[len("pattern"): -len("_id")])]) + 1
        else:
            raise ValueError(f"no embedding size rule for id column {col} (group {group})")
        rows.append({"column": col, "embedding_table_size": size, "group": group})
    return pd.DataFrame(rows)


def save_artifacts(path, cfg, state, stats, meta, config_path):
    # the lists learned from the train file and the description of the columns, saved next to the data
    path.mkdir(parents=True, exist_ok=True)
    # classes.csv: class index -> event name
    pd.DataFrame({"class_index": range(len(state["classes"])), "event": state["classes"]}).to_csv(
        path / "classes.csv", index=False)
    base = len(state["classes"]) + 1
    # vocab.csv: category value -> code (and event patterns -> code)
    rows = [{"column": c, "value": v, "id": i} for c, m in state["vocab"].items() for v, i in m.items()]
    rows += [{"column": f"pattern{size}_id", "value": _pattern_name(code, size, base, state["classes"]), "id": i}
             for size, m in state["patterns"].items() for code, i in m.items()]
    pd.DataFrame(rows).to_csv(path / "vocab.csv", index=False)
    stats.to_csv(path / "scaler_stats.csv", index=False)  # mean and spread used for scaling
    pd.DataFrame(meta).to_csv(path / "feature_columns.csv", index=False)  # every feature column: kind and group
    embedding_sizes(meta, state).to_csv(path / "embedding_sizes.csv", index=False)  # table size per id column
    pd.DataFrame({"key": ["seed", "config_path", "scaling", "n_feature_columns"],
                  "value": [cfg["seed"], str(config_path), cfg["scaling"], len(meta)]}
                 ).to_csv(path / "run_info.csv", index=False)


def main(data_root_path, config_path, output_path):
    cfg = load_config(config_path)  # 1. read the config
    validate_config(cfg)
    inputs = find_cleaned_inputs(data_root_path)  # find the cleaned train / val / test files
    if "train" not in inputs:
        raise FileNotFoundError(f"no *_{CLEANED_TOKEN}_train.csv in {data_root_path} (needed to fit the encoders)")

    # 2. read and sort every file
    raw = {split: sort_sequences(pd.read_csv(p), cfg) for split, (_, p) in inputs.items()}
    state = fit_state(raw["train"], cfg)  # 3. learn the lists from the TRAIN file only
    # 4-5. build the columns and the answer for every file
    built = {split: build_features(df, cfg, state) for split, df in raw.items()}
    meta = built["train"][1]
    stats = fit_scaler(built["train"][0], meta)  # 6. learn the scaling from the TRAIN file only

    # 7. scale and write: the same train numbers for every file, and the output name gets "DLfeaturized" before the split
    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    for split, (frame, _) in built.items():
        stem = inputs[split][0]
        name = f"{stem}_{OUTPUT_TOKEN}_{split}.csv"
        apply_scaler(frame, stats, cfg).to_csv(out / name, index=False, float_format=cfg.get("float_format"))
    save_artifacts(out / "featurize_artifacts", cfg, state, stats, meta, config_path)
    print(f"{len(meta)} feature columns -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root_path", required=True, help="folder with *_cleaned_{train,val,test}.csv")
    ap.add_argument("--config_path", required=True)
    ap.add_argument("--output_path", required=True)
    main(**vars(ap.parse_args()))
