import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.features.schema import INPUT_FEATURES

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    transaction_time REAL NOT NULL,
    amount REAL NOT NULL,
    features_json TEXT NOT NULL,
    fraud_probability REAL NOT NULL CHECK (fraud_probability BETWEEN 0 AND 1),
    predicted_class INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
    risk_level TEXT NOT NULL,
    threshold REAL NOT NULL,
    model_name TEXT NOT NULL,
    actual_class INTEGER CHECK (actual_class IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions (created_at);
"""

COLUMNS = (
    "created_at", "source", "transaction_time", "amount", "features_json", "fraud_probability",
    "predicted_class", "risk_level", "threshold", "model_name", "actual_class",
)


class PredictionRepository:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.initialise()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

    def initialise(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.executescript(SCHEMA)

    def add_many(self, records: list[dict]) -> list[int]:
        placeholders = ", ".join("?" for _ in COLUMNS)
        statement = f"INSERT INTO predictions ({', '.join(COLUMNS)}) VALUES ({placeholders})"
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        identifiers = []
        with closing(self._connect()) as connection, connection:
            for record in records:
                features = {name: float(record["features"][name]) for name in INPUT_FEATURES}
                values = {
                    **record,
                    "created_at": now,
                    "transaction_time": features["Time"],
                    "amount": features["Amount"],
                    "features_json": json.dumps(features),
                    "actual_class": record.get("actual_class"),
                }
                cursor = connection.execute(statement, [values[column] for column in COLUMNS])
                identifiers.append(cursor.lastrowid)
        return identifiers

    def history(self, limit: int = 100, offset: int = 0) -> list[dict]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT id, created_at, source, transaction_time, amount, fraud_probability, "
                "predicted_class, risk_level, threshold, model_name, actual_class "
                "FROM predictions ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def frame(self, limit: int = 5000) -> pd.DataFrame:
        with closing(self._connect()) as connection:
            return pd.read_sql_query(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", connection, params=(limit,)
            )

    def count(self) -> int:
        with closing(self._connect()) as connection:
            return int(connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])

    def set_actual_class(self, identifier: int, actual_class: int) -> bool:
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "UPDATE predictions SET actual_class = ? WHERE id = ?", (actual_class, identifier)
            )
            return cursor.rowcount == 1
