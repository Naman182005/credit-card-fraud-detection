import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


@lru_cache(maxsize=4)
def _read_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(path: str | None = None) -> dict:
    chosen = path or os.getenv("FRAUD_CONFIG") or str(PROJECT_ROOT / "configs" / "config.yaml")
    return _read_config(str(chosen))


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def model_directory(config: dict) -> Path:
    return resolve_path(os.getenv("FRAUD_MODEL_DIR") or config["paths"]["model_directory"])


def sample_directory(config: dict, data_source: str) -> Path:
    base = resolve_path(config["paths"]["sample_directory"])
    return base if data_source == "synthetic" else base / "local_only"


def database_path(config: dict) -> Path:
    return resolve_path(os.getenv("FRAUD_DATABASE") or config["paths"]["database"])
