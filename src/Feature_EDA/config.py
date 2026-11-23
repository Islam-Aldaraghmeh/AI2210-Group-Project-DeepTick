from pathlib import Path

SEED = 1

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "AI2210_EventFlow_Dataset"
RESULTS_DIR = ROOT / "results"

TRAIN_FILE = DATA_DIR / "eventflow_train.csv"
TEST_FILE = DATA_DIR / "eventflow_test.csv"
LABELS_FILE = DATA_DIR / "eventflow_test_labels.csv"

CAT_COLS = ["event_type", "subsystem", "shift_code", "operator_group", "device_family", "firmware_channel"]

SENSOR_COLS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading",
    "vibration_probe_b", "pressure_reading", "power_draw", "coolant_flow",
    "control_signal", "ambient_index", "efficiency_estimate", "acoustic_level",
    "telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4",
]
