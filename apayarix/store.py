"""Analyst decisions, kept in a small SQLite database.

Decisions belong to the contents of a file, not to its name. Two different files both called
transactions.csv never share decisions, and a renamed copy of the same file keeps its own.
"""

import hashlib
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import RAW_COLUMNS

STATUSES = ["Open", "Under review", "Confirmed fraud", "Cleared"]


def database_path():
    """storage/decisions.db in the project folder, unless APAYARIX_DB names another file."""
    default = Path(__file__).parent.parent / "storage" / "decisions.db"
    return Path(os.environ.get("APAYARIX_DB", default))


def fingerprint(df):
    """An ID made from the transactions themselves, in order."""
    values = np.ascontiguousarray(df[RAW_COLUMNS].to_numpy(dtype="<f8"))
    return hashlib.sha256(values.tobytes()).hexdigest()


def _connect():
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute(
        """CREATE TABLE IF NOT EXISTS decisions (
            dataset TEXT NOT NULL,
            transaction_id TEXT NOT NULL,
            status TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (dataset, transaction_id)
        )"""
    )
    return db


def save_decision(dataset, transaction_id, status, note=""):
    """Add or replace the decision for one transaction."""
    if status not in STATUSES:
        raise ValueError(f"Status must be one of: {', '.join(STATUSES)}")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as db, db:
        db.execute(
            "INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?, ?)",
            (dataset, transaction_id, status, note, now),
        )
    return {"status": status, "note": note, "updated_at": now}


def load_decisions(dataset):
    """Every decision for one set of transactions, by transaction ID."""
    if not database_path().exists():
        return {}
    with closing(_connect()) as db:
        rows = db.execute(
            "SELECT transaction_id, status, note, updated_at FROM decisions WHERE dataset = ?", (dataset,)
        ).fetchall()
    return {r["transaction_id"]: {k: r[k] for k in ("status", "note", "updated_at")} for r in rows}
