import numpy as np
import pandas as pd
from scipy import stats


def summarize_missing(df: pd.DataFrame) -> pd.DataFrame:
    n_missing = df.isna().sum()
    return pd.DataFrame({"n_missing": n_missing, "pct_missing": 100 * n_missing / len(df)})


def count_missing_per_row(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df[cols].isna().sum(axis=1).value_counts().sort_index()


def expected_missing_per_row(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    # exact distribution if every column were missing independently at its own rate
    dist = np.array([1.0])
    for rate in df[cols].isna().mean():
        dist = np.convolve(dist, [1 - rate, rate])
    return pd.Series(dist * len(df), index=range(len(dist)))


def missing_run_lengths(df: pd.DataFrame, col: str) -> pd.Series:
    is_missing = df[col].isna()
    prev_missing = is_missing.groupby(df["sequence_id"]).shift(1, fill_value=False)
    run_id = (is_missing & ~prev_missing).cumsum()
    return run_id[is_missing].value_counts().value_counts().sort_index()


def expected_run_lengths(df: pd.DataFrame, col: str, max_len: int) -> pd.Series:
    # geometric run lengths follow if cells go missing independently
    rate = df[col].isna().mean()
    n_runs = missing_run_lengths(df, col).sum()
    lengths = np.arange(1, max_len + 1)
    return pd.Series(n_runs * (1 - rate) * rate ** (lengths - 1), index=lengths)


def missing_jaccard(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    mask = df[cols].isna().astype(float).to_numpy()
    both = mask.T @ mask
    either = mask.sum(axis=0)[:, None] + mask.sum(axis=0)[None, :] - both
    return pd.DataFrame(both / either, index=cols, columns=cols)


def missing_rate_by(df: pd.DataFrame, cols: list[str], by: str) -> pd.Series:
    any_missing = df[cols].isna().any(axis=1)
    return any_missing.groupby(df[by]).mean().rename("missing_rate")


def cramers_v_missing(df: pd.DataFrame, cols: list[str], by_cols: list[str]) -> pd.DataFrame:
    any_missing = df[cols].isna().any(axis=1)
    rows = []
    for by in by_cols:
        chi2, p_value, _, _ = stats.chi2_contingency(pd.crosstab(df[by], any_missing))
        rows.append({"grouping": by, "cramers_v": np.sqrt(chi2 / len(df)), "p_value": p_value})
    return pd.DataFrame(rows).set_index("grouping")


def per_sequence_missing_dispersion(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    any_missing = df[cols].isna().any(axis=1)
    per_seq = any_missing.groupby(df["sequence_id"]).mean()
    rate, mean_len = any_missing.mean(), df.groupby("sequence_id").size().mean()
    return {"observed_std": per_seq.std(), "binomial_std": np.sqrt(rate * (1 - rate) / mean_len)}


def robust_z(series: pd.Series) -> pd.Series:
    median = series.median()
    mad = (series - median).abs().median() * 1.4826
    return (series - median) / mad


def local_residual(df: pd.DataFrame, col: str) -> pd.Series:
    # deviation from the two neighbouring readings in the same sequence
    grouped = df.groupby("sequence_id")[col]
    return df[col] - (grouped.shift(1) + grouped.shift(-1)) / 2


def flag_local_spikes(df: pd.DataFrame, col: str, mad_threshold: float) -> pd.Series:
    residual = local_residual(df, col)
    return robust_z(residual).abs() > mad_threshold


def summarize_spikes(df: pd.DataFrame, cols: list[str], z_threshold: float,
                     mad_threshold: float) -> pd.DataFrame:
    rows = []
    for col in cols:
        z = robust_z(df[col])
        extreme = z.abs() > z_threshold
        local = flag_local_spikes(df, col, mad_threshold)
        rows.append({
            "column": col,
            "pct_extreme": 100 * extreme.mean(),
            "pct_extreme_high": 100 * (z > z_threshold).mean(),
            "pct_local_spike": 100 * local.mean(),
            "share_extreme_that_are_local_spikes": local[extreme].mean(),
            "kurtosis": df[col].kurt(),
        })
    return pd.DataFrame(rows).set_index("column")


def spike_rate_by(df: pd.DataFrame, col: str, mad_threshold: float, by: str) -> pd.Series:
    return flag_local_spikes(df, col, mad_threshold).groupby(df[by]).mean().rename("spike_rate")


def lag1_autocorrelation(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    grouped = df.groupby("sequence_id")
    return pd.Series({col: df[col].corr(grouped[col].shift(1)) for col in cols}, name="lag1_autocorr")


def next_event_anova_f(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    # how much each reading separates the *next* event class; no future leakage
    next_event = df.groupby("sequence_id")["event_type"].shift(-1)
    scores = {}
    for col in cols:
        valid = df[[col]].assign(next_event=next_event).dropna()
        groups = [group[col].to_numpy() for _, group in valid.groupby("next_event")]
        scores[col] = stats.f_oneway(*groups).statistic
    return pd.Series(scores, name="anova_f_next_event")


def check_structure(df: pd.DataFrame) -> pd.Series:
    grouped = df.groupby("sequence_id")
    time_gap = grouped["timestamp"].diff()
    return pd.Series({
        "n_rows": len(df),
        "n_sequences": grouped.ngroups,
        "duplicate_rows": int(df.duplicated().sum()),
        "event_index_contiguous": bool((grouped.cumcount() == df["event_index"]).all()),
        "timestamps_strictly_increasing": bool((time_gap.dropna() > 0).all()),
        "min_time_gap": time_gap.min(),
        "max_time_gap": time_gap.max(),
        "event_type_to_subsystem_one_to_one": bool((df.groupby("event_type")["subsystem"].nunique() == 1).all()),
        "device_family_static_per_sequence": bool((grouped["device_family"].nunique() == 1).all()),
        "firmware_static_per_sequence": bool((grouped["firmware_channel"].nunique() == 1).all()),
        "stuck_sensor_repeats": int(sum((df[c] == grouped[c].shift(1)).sum() for c in df.select_dtypes("float"))),
    })
