import numpy as np
import pandas as pd

from src.Data_Quality_EDA.data import PROBE_PAIRS


def mask_observed_cells(series: pd.Series, fraction: float, seed: int) -> tuple[pd.Series, np.ndarray]:
    observed = np.flatnonzero(series.notna().to_numpy())
    rng = np.random.default_rng(seed)
    hidden = rng.choice(observed, size=int(fraction * len(observed)), replace=False)
    masked = series.copy()
    masked.iloc[hidden] = np.nan
    return masked, hidden


def impute_global_mean(x: pd.Series, seq: pd.Series) -> pd.Series:
    return pd.Series(x.mean(), index=x.index)


def impute_running_mean(x: pd.Series, seq: pd.Series) -> pd.Series:
    # mean of all earlier observed values in the sequence
    return x.groupby(seq).transform(lambda s: s.expanding().mean().shift(1))


def impute_ffill(x: pd.Series, seq: pd.Series) -> pd.Series:
    return x.groupby(seq).transform(lambda s: s.shift(1).ffill())


def impute_rolling_median(x: pd.Series, seq: pd.Series, window: int) -> pd.Series:
    # median of the last `window` events, so a single spike cannot propagate
    return x.groupby(seq).transform(lambda s: s.rolling(window, min_periods=1).median().shift(1))


def impute_interpolate(x: pd.Series, seq: pd.Series) -> pd.Series:
    # uses the next event too, so only valid offline, never at prediction time
    return x.groupby(seq).transform(lambda s: s.interpolate(limit_direction="both"))


def impute_from_probe(x: pd.Series, probe: pd.Series) -> pd.Series:
    valid = x.notna() & probe.notna()
    slope, intercept = np.polyfit(probe[valid], x[valid], 1)
    return slope * probe + intercept


def normalized_rmse(pred: pd.Series, truth: np.ndarray, hidden: np.ndarray, scale: float) -> float:
    return float(np.sqrt(np.nanmean((pred.iloc[hidden].to_numpy() - truth) ** 2)) / scale)


def benchmark_column(df: pd.DataFrame, col: str, fraction: float, window: int, seed: int) -> dict[str, float]:
    masked, hidden = mask_observed_cells(df[col], fraction, seed)
    truth, seq = df[col].iloc[hidden].to_numpy(), df["sequence_id"]
    candidates = {
        "global_mean": impute_global_mean(masked, seq),
        "running_mean": impute_running_mean(masked, seq),
        "ffill": impute_ffill(masked, seq),
        f"rolling_median_{window}": impute_rolling_median(masked, seq, window),
        "interpolate (non-causal)": impute_interpolate(masked, seq),
    }
    if col in PROBE_PAIRS:
        candidates["probe_pair_regression"] = impute_from_probe(masked, df[PROBE_PAIRS[col]])
    scale = df[col].std()
    return {name: normalized_rmse(pred, truth, hidden, scale) for name, pred in candidates.items()}


def benchmark_imputers(df: pd.DataFrame, cols: list[str], fraction: float, window: int, seed: int) -> pd.DataFrame:
    # RMSE divided by column std: 1.0 means no better than the mean
    return pd.DataFrame({col: benchmark_column(df, col, fraction, window, seed) for col in cols}).T
