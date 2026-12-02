"""SQLite prediction history. Standard library only; no server or setup needed.

The database file is created automatically at data/app.db (override with the
APP_DB environment variable). Users (src/auth.py) live in the same file. Nothing here touches models or predictions.
"""
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from .config import DATA_DIR

SCHEMA = """CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    disease TEXT NOT NULL,
    label TEXT,
    probability REAL NOT NULL,
    risk TEXT NOT NULL,
    inputs TEXT NOT NULL,
    top_factors TEXT NOT NULL
)"""


def db_path(path=None) -> Path:
    return Path(path or os.getenv("APP_DB") or os.getenv("HISTORY_DB") or Path(DATA_DIR) / "app.db")


def _connect(path=None):
    p = db_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.row_factory = sqlite3.Row
    con.execute(SCHEMA)
    if "user_id" not in {r[1] for r in con.execute("PRAGMA table_info(predictions)")}:
        con.execute("ALTER TABLE predictions ADD COLUMN user_id INTEGER")  # migrate older databases
    return con


def _json(obj):
    return json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def save_prediction(disease, features, result, label="", path=None, user_id=None) -> int:
    with _connect(path) as con:
        cur = con.execute(
            "INSERT INTO predictions (created_at, disease, label, probability, risk, inputs, top_factors, user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), disease, (label or "").strip()[:60],
             float(result["probability"]), result["risk"], _json(features), _json(result.get("top_factors", [])), user_id))
        return cur.lastrowid


def list_predictions(disease=None, path=None, user_id=None) -> list:
    where, args = [], []
    if disease:
        where.append("disease = ?"); args.append(disease)
    if user_id is not None:
        where.append("user_id = ?"); args.append(int(user_id))
    sql = "SELECT * FROM predictions" + (" WHERE " + " AND ".join(where) if where else "")
    with _connect(path) as con:
        rows = con.execute(sql + " ORDER BY id DESC", args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["inputs"], d["top_factors"] = json.loads(d["inputs"]), json.loads(d["top_factors"])
        out.append(d)
    return out


def delete_predictions(ids, path=None, user_id=None) -> int:
    ids = [int(i) for i in ids]
    if not ids:
        return 0
    sql, args = f"DELETE FROM predictions WHERE id IN ({','.join('?' * len(ids))})", ids
    if user_id is not None:  # a user can only delete their own records
        sql, args = sql + " AND user_id = ?", ids + [int(user_id)]
    with _connect(path) as con:
        return con.execute(sql, args).rowcount


def clear_all(path=None, user_id=None) -> int:
    with _connect(path) as con:
        if user_id is not None:
            return con.execute("DELETE FROM predictions WHERE user_id = ?", (int(user_id),)).rowcount
        return con.execute("DELETE FROM predictions").rowcount
