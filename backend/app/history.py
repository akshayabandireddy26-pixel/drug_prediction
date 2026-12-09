import os
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
DB_DIR = Path(os.environ.get("PATHDSP_DATA_DIR", str(ROOT / "data" / "processed")))
DB_FILE = DB_DIR / "prediction_history.sqlite3"


def connect():
    DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def initialise_history():
    with connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                created_at TEXT NOT NULL,
                drug TEXT NOT NULL,
                cell_line TEXT NOT NULL,
                predicted_ln_ic50 REAL NOT NULL,
                actual_ln_ic50 REAL,
                model_name TEXT NOT NULL,
                note TEXT
            )
        """)

        columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(prediction_history)"
            ).fetchall()
        }

        if "user_id" not in columns:
            conn.execute(
                "ALTER TABLE prediction_history ADD COLUMN user_id TEXT"
            )

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_history_user_created
            ON prediction_history(user_id, created_at)
        """)


def save_prediction(user_id, drug, cell_line, predicted, actual):
    record = {
        "id": str(uuid.uuid4()),
        "user_id": str(user_id),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "drug": str(drug),
        "cell_line": str(cell_line),
        "predicted_ln_ic50": float(predicted),
        "actual_ln_ic50": float(actual) if actual is not None else None,
        "model_name": "PathDSP FNN",
        "note": "Research cohort pair; may have been included in model training."
    }

    with connect() as conn:
        conn.execute("""
            INSERT INTO prediction_history
            (id, user_id, created_at, drug, cell_line, predicted_ln_ic50,
             actual_ln_ic50, model_name, note)
            VALUES (:id, :user_id, :created_at, :drug, :cell_line,
                    :predicted_ln_ic50, :actual_ln_ic50, :model_name, :note)
        """, record)

    return record


def list_predictions(user_id, search=""):
    with connect() as conn:
        if search:
            term = f"%{search}%"
            rows = conn.execute("""
                SELECT * FROM prediction_history
                WHERE user_id = ?
                  AND (drug LIKE ? OR cell_line LIKE ?)
                ORDER BY created_at DESC
            """, (str(user_id), term, term)).fetchall()
        else:
            rows = conn.execute("""
                SELECT * FROM prediction_history
                WHERE user_id = ?
                ORDER BY created_at DESC
            """, (str(user_id),)).fetchall()

    return [dict(row) for row in rows]


def get_prediction(record_id, user_id):
    with connect() as conn:
        row = conn.execute("""
            SELECT * FROM prediction_history
            WHERE id = ? AND user_id = ?
        """, (record_id, str(user_id))).fetchone()

    return dict(row) if row else None
