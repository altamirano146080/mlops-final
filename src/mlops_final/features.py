"""Feature selection and loading for the earthquake classification model."""

import csv
import os
from pathlib import Path

import numpy as np

FEATURE_COLUMNS = (
    "latitude",
    "longitude",
    "depth",
    "nst",
    "gap",
    "dmin",
    "rms",
)

INPUT_FIELDS = FEATURE_COLUMNS
MAGNITUDE_THRESHOLD = 5.0
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "earthquakes.csv"


def load_dataset(data_path: str | Path | None = None):
    """Return earthquake seismic features and binary significant-event labels (mag >= 5.0)."""
    path = Path(data_path or os.environ.get("DATA_PATH", DEFAULT_DATA_PATH))
    rows = []
    targets = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if any(row[col] == "" for col in (*FEATURE_COLUMNS, "mag")):
                continue
            rows.append([float(row[col]) for col in FEATURE_COLUMNS])
            targets.append(1 if float(row["mag"]) >= MAGNITUDE_THRESHOLD else 0)
    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=int)
