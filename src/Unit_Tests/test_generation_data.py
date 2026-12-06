import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from src.Generation.data import load_cleaned_splits

SENSORS = ["load_reading", "temperature_reading", "temp_probe_b", "vibration_reading", "vibration_probe_b", "pressure_reading",
           "power_draw", "coolant_flow", "control_signal", "ambient_index", "efficiency_estimate", "acoustic_level"]


def make_raw(n_machines: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frames = []
    for i in range(n_machines):
        n = 12
        frame = pd.DataFrame({"sequence_id": f"M{i:03d}", "event_index": np.arange(n), "timestamp": np.arange(n) * 1.0,
                              "event_type": rng.choice(["A", "B", "C"], n), "severity": 1, "subsystem": "S", "shift_code": 0,
                              "operator_group": "G", "device_family": "F", "firmware_channel": "W",
                              "telemetry_ch_1": 0.0, "telemetry_ch_2": 0.0, "telemetry_ch_3": 0.0, "telemetry_ch_4": 0.0})
        for sensor in SENSORS:
            frame[sensor] = rng.normal(size=n)
        frame.loc[2, "load_reading"] = np.nan
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_splits_are_cleaned_like_the_pipeline_and_need_no_cache_file():
    with tempfile.TemporaryDirectory() as folder:
        raw_path = Path(folder) / "raw.csv"
        make_raw(20).to_csv(raw_path, index=False)
        experiment = {"data_path": str(raw_path), "stage_configs": {"split": "configs/data_split_config.json", "clean": "configs/data_cleaning_config.json"}}
        splits = load_cleaned_splits(experiment)
        # 20 machines split 70/20/10 by the team's rule, and the dropped columns are gone
        assert {name: df["sequence_id"].nunique() for name, df in splits.items()} == {"train": 14, "val": 4, "test": 2}
        assert "telemetry_ch_1" not in splits["train"].columns and not splits["val"]["load_reading"].isna().any()


def test_splits_equal_what_the_command_line_scripts_write():
    with tempfile.TemporaryDirectory() as folder:
        raw_path = Path(folder) / "raw.csv"
        make_raw(20).to_csv(raw_path, index=False)
        for module, args in (("split_data", ["--data", str(raw_path), "--config", "configs/data_split_config.json"]),
                             ("clean_data", ["--train_path", str(Path(folder) / "raw_split_train.csv"), "--config", "configs/data_cleaning_config.json"])):
            subprocess.run([sys.executable, "-m", f"src.Preprocessing.{module}", *args, "--output_dir", folder], check=True, capture_output=True)
        experiment = {"data_path": str(raw_path), "stage_configs": {"split": "configs/data_split_config.json", "clean": "configs/data_cleaning_config.json"}}
        for name, frame in load_cleaned_splits(experiment).items():
            written = pd.read_csv(Path(folder) / f"raw_split_cleaned_{name}.csv")
            # the same rows, in the same order, with the same values
            assert np.allclose(frame.reset_index(drop=True)[SENSORS].to_numpy(), written[SENSORS].to_numpy(), atol=1e-9)
            assert frame["event_type"].tolist() == written["event_type"].tolist()
