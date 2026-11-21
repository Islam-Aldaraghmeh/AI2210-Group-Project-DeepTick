import pandas as pd
import json
from collections import namedtuple
import numpy as np
from pathlib import Path
from src.utils import rename


def split_data(data_root_path, config_path, output_dir, save_output = True):
    """splits data by sequenc_id, can return empty dataframes if the share was 0"""
    
    data_root_path = Path(data_root_path)
    config_path = Path(config_path)
    output_dir = Path(output_dir)
    
    output_dir.mkdir(exist_ok=True)
    
    # load stuff
    data = pd.read_csv(data_root_path)
    with open(config_path, "r") as f:
        config = json.load(f)


    train_share = config["train_share"]
    val_share = config["val_share"]
    # test share is derivable
    
    # preparing to split by sequence_id and NOT event_id
    # this is so events in the same sequence stay together
    codes, uniques = pd.factorize(data["sequence_id"])

    n = len(uniques)

    train_threshold = int(np.floor(n * train_share))
    val_threshold = train_threshold + int(np.floor(n * val_share))

    train = data[(codes < train_threshold)]
    val = data[(codes >= train_threshold) & (codes < val_threshold)]
    test = data[(codes >= val_threshold)]
    
    name = data_root_path.name
    
    new_name_train = rename(name, "train_splitted")
    new_name_val = rename(name, "val_splitted")
    new_name_test = rename(name, "test_splitted")
    
    
    if save_output:
        train.to_csv(output_dir / new_name_train)
        val.to_csv(output_dir / new_name_val)
        test.to_csv(output_dir / new_name_test)
    
    out = {
        "train": train,
        "val": val,
        "test": test
        }
    return out
        
        
if __name__ == "__main__":
    pass