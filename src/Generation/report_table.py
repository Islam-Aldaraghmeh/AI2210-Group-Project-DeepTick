import numpy as np
import pandas as pd
from src.Generation.diagnostics import compare_sequences, get_rollout_codes
from src.Generation.experiments import compute_nearest_similarity


def describe_set(reference: pd.DataFrame, candidate: pd.DataFrame, windows: np.ndarray, config: dict,
                 sample_size: int, rng: np.random.Generator) -> pd.Series:
    """one column of the report table: how the candidate rollouts compare with the reference and with training"""
    diagnostics = compare_sequences(reference, candidate, config).set_index("diagnostic")
    codes, _ = get_rollout_codes(candidate, config)
    return pd.Series({
        "Number of rollouts": candidate.groupby(["sequence_id", "sample_id"]).ngroups,
        "Rollout length": config["n_steps"],
        "JS divergence of event shares": diagnostics.loc["Jensen-Shannon divergence", "distance"],
        "Bigram share difference": diagnostics.loc["bigram total variation", "distance"],
        "Trigram share difference": diagnostics.loc["trigram total variation", "distance"],
        "Unique trigram ratio": diagnostics.loc["unique trigram ratio", "generated"],
        "Duplicate rollouts": diagnostics.loc["duplicate rollout share", "generated"],
        "Nearest training sequence": compute_nearest_similarity(codes, windows, sample_size, rng).mean(),
        "Gap distribution (if gaps are generated)": np.nan,
    })


def build_report_table(real: pd.DataFrame, real_train: pd.DataFrame, generated: pd.DataFrame, shares_only: pd.DataFrame,
                       windows: np.ndarray, config: dict, sample_size: int, split: str = "test") -> pd.DataFrame:
    """the report's diagnostics table: generated, the real held-out continuations against train, and a sampler of event shares only"""
    rng = np.random.default_rng(config["seed"])
    # the real held-out continuations (split: "test" or "val") play the generator in their column, and train is the reference, the best case
    return pd.DataFrame({
        "Generated": describe_set(real, generated, windows, config, sample_size, rng),
        f"Real {split} vs train": describe_set(real_train, real, windows, config, sample_size, rng),
        "Shares only": describe_set(real, shares_only, windows, config, sample_size, rng),
    })
