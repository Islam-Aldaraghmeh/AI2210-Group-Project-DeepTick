from pathlib import Path

SEED = 2210

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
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
