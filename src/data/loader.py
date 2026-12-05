from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import resolve_path
from src.data.synthetic import generate_synthetic_transactions
from src.features.schema import INPUT_FEATURES, TARGET

REFERENCE_ROWS = 284807
REFERENCE_FRAUDS = 492

SOURCE_LABELS = {
    "european": "European Credit Card Fraud dataset (matches published row and fraud counts)",
    "unverified": "User-supplied CSV (does not match the published European dataset counts)",
    "synthetic": "SYNTHETIC demonstration data (not real transactions)",
}


@dataclass
class Dataset:
    frame: pd.DataFrame
    source: str
    path: Path

    @property
    def description(self) -> str:
        return SOURCE_LABELS[self.source]

    @property
    def is_synthetic(self) -> bool:
        return self.source == "synthetic"


def read_transactions(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    frame = pd.read_csv(path)
    missing = [column for column in [*INPUT_FEATURES, TARGET] if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(missing)}")
    frame = frame[[*INPUT_FEATURES, TARGET]].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=[TARGET])
    if not set(frame[TARGET].unique()) <= {0, 1}:
        raise ValueError("Class must contain only 0 and 1.")
    frame[TARGET] = frame[TARGET].astype(int)
    return frame.reset_index(drop=True)


def classify_source(frame: pd.DataFrame) -> str:
    matches = len(frame) == REFERENCE_ROWS and int(frame[TARGET].sum()) == REFERENCE_FRAUDS
    return "european" if matches else "unverified"


def load_dataset(config: dict, source: str = "auto") -> Dataset:
    if source not in {"auto", "real", "synthetic"}:
        raise ValueError("source must be auto, real or synthetic.")
    raw_path = resolve_path(config["paths"]["raw_dataset"])
    if source in {"auto", "real"} and raw_path.is_file():
        frame = read_transactions(raw_path)
        return Dataset(frame, classify_source(frame), raw_path)
    if source == "real":
        raise FileNotFoundError(
            f"{raw_path} not found. Run 'python -m scripts.download_data' for instructions."
        )
    settings = config["synthetic"]
    frame = generate_synthetic_transactions(
        settings["rows"], settings["fraud_rate"], settings["duplicate_rate"], config["seed"]
    )
    path = resolve_path(config["paths"]["synthetic_dataset"])
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return Dataset(frame, "synthetic", path)
