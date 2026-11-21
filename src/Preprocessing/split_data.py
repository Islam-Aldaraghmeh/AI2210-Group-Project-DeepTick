import argparse
import pandas as pd
import json
import numpy as np
from pathlib import Path


def split_data(data, config):
    """splits data by sequence_id, can return empty dataframes if the share was 0"""
    
    # Read config
    seed = config["seed"]
    shuffle = config["shuffle"]
    train_share = config["train_share"]
    val_share = config["val_share"]
    # test_share is derivable
    
    # check shares make sense
    if train_share + val_share > 1:
        raise ValueError("train_share + val_share must be <= 1")
    
    
    if shuffle:
        codes, uniques = pd.factorize(data["sequence_id"])
        rng = np.random.default_rng(seed)  
        groups = [g for _, g in data.groupby(codes, sort=False)]
        rng.shuffle(groups)
        data = pd.concat(groups, ignore_index=True)


    # splitting by sequence_id and NOT event_id
    # this is so events in the same sequence stay together
    codes, uniques = pd.factorize(data["sequence_id"])
    n = len(uniques)

    train_threshold = round(n * train_share)
    val_threshold = round(n * (train_share + val_share))

    train = data[(codes < train_threshold)]
    val = data[(codes >= train_threshold) & (codes < val_threshold)]
    test = data[(codes >= val_threshold)]
    
    out = {
        "train": train,
        "val": val,
        "test": test
        }

    return out
        
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    
    data_path = Path(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data = pd.read_csv(data_path)
    with open(args.config, "r") as f:
        config = json.load(f)
    
    out = split_data(data, config)
    
    for name, df in out.items():
        df.to_csv(output_dir / f"{data_path.stem}_split_{name}.csv", index=False)