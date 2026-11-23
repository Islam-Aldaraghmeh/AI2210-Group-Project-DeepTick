from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "AI2210_EventFlow_Dataset"

READING_COLS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading",
    "vibration_probe_b", "pressure_reading", "power_draw", "coolant_flow", "control_signal",
]
DERIVED_COLS = ["efficiency_estimate", "acoustic_level"]
TELEMETRY_COLS = ["telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4"]
SENSOR_COLS = READING_COLS + DERIVED_COLS + TELEMETRY_COLS
NUMERIC_COLS = SENSOR_COLS + ["ambient_index"]
CATEGORICAL_COLS = [
    "event_type", "subsystem", "severity", "shift_code",
    "operator_group", "device_family", "firmware_channel",
]
PROBE_PAIRS = {
    "temperature_reading": "temp_probe_b",
    "temp_probe_b": "temperature_reading",
    "vibration_reading": "vibration_probe_b",
    "vibration_probe_b": "vibration_reading",
}


def load_events(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / f"eventflow_{name}.csv")
