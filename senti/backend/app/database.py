import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class AnalysisStore:
    def __init__(self, path: Path):
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY, target TEXT NOT NULL, mode TEXT NOT NULL,
                created_at TEXT NOT NULL, payload TEXT NOT NULL
            )""")

    def save(self, analysis: dict) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO analyses(id,target,mode,created_at,payload) VALUES(?,?,?,?,?)",
                (analysis["analysis_id"], analysis["target"], analysis["mode"],
                 analysis["created_at"], json.dumps(analysis)),
            )

    def get(self, analysis_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT payload FROM analyses WHERE id=?", (analysis_id,)).fetchone()
        return json.loads(row["payload"]) if row else None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
