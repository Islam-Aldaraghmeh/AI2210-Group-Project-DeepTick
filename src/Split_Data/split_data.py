# Splits the machines of the raw train file into train and validation ids, whole machines only.
# Run from the repo root:
# python -m src.Split_Data.split_data --data_root_path AI2210_EventFlow_Dataset
#     --config_path configs/split_data.json --output_path <folder>
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import load_config, parse_paths


def split_machines(ids: np.ndarray, val_share: float, seed: int) -> tuple:
    """Hold out whole machines for validation, the rest are for training."""
    ids = np.array(sorted(ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = int(len(ids) * val_share)
    return ids[n_val:], ids[:n_val]


def main():
    args = parse_paths("Split the machines into train and validation.")
    cfg = load_config(args.config_path)
    raw = pd.read_csv(Path(args.data_root_path) / "eventflow_train.csv", usecols=["sequence_id"])
    train_ids, val_ids = split_machines(raw["sequence_id"].unique(), cfg["val_share"], cfg["seed"])
    output = Path(args.output_path)
    pd.DataFrame({"sequence_id": train_ids}).to_csv(output / "train_ids.csv", index=False)
    pd.DataFrame({"sequence_id": val_ids}).to_csv(output / "val_ids.csv", index=False)
    print("train machines:", len(train_ids), "val machines:", len(val_ids))


if __name__ == "__main__":
    main()
