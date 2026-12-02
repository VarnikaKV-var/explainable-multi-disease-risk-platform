"""User accounts (sign up / log in) backed by SQLite. Standard library only.

Passwords are never stored: each one is salted and hashed with PBKDF2-HMAC-SHA256
(200,000 iterations) and compared in constant time.
"""
import hashlib
import hmac
import re
import secrets
import sqlite3
from datetime import datetime

from .history_db import db_path

SCHEMA = """CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    created_at TEXT NOT NULL
)"""
ITERATIONS = 200_000
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _connect(path=None):
    p = db_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.row_factory = sqlite3.Row
    con.execute(SCHEMA)
    return con


def hash_password(password: str, salt_hex: str = None):
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    return digest.hex(), salt.hex()


def validate(name: str, email: str, password: str):
    """Return an error message, or None when the details are acceptable."""
    if not 2 <= len((name or "").strip()) <= 60:
        return "Please enter your name (2 to 60 characters)."
    if not EMAIL_RE.match((email or "").strip()):
        return "Please enter a valid email address."
    if len(password or "") < 8:
        return "Password must be at least 8 characters."
    if len(password) > 128:
        return "Password is too long (max 128 characters)."
    if not (re.search(r"[A-Za-z]", password) and re.search(r"\d", password)):
        return "Password must contain at least one letter and one number."
    return None


def create_user(name, email, password, path=None):
    """Returns (True, user_dict) or (False, error_message)."""
    err = validate(name, email, password)
    if err:
        return False, err
    email = email.strip().lower()
    pw_hash, salt = hash_password(password)
    try:
        with _connect(path) as con:
            cur = con.execute("INSERT INTO users (name, email, password_hash, salt, created_at) VALUES (?, ?, ?, ?, ?)",
                              (name.strip(), email, pw_hash, salt, datetime.now().isoformat(timespec="seconds")))
            return True, {"id": cur.lastrowid, "name": name.strip(), "email": email}
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists. Please log in."


def authenticate(email, password, path=None):
    """Returns the user dict if the credentials are right, otherwise None."""
    with _connect(path) as con:
        row = con.execute("SELECT * FROM users WHERE email = ?", ((email or "").strip().lower(),)).fetchone()
    if row is None:
        hash_password(password or "")  # same work as a real check, so timing doesn't reveal valid emails
        return None
    candidate, _ = hash_password(password or "", row["salt"])
    if hmac.compare_digest(candidate, row["password_hash"]):
        return {"id": row["id"], "name": row["name"], "email": row["email"]}
    return None
