from pathlib import Path
import os
import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import time

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("PATHDSP_DATA_DIR", str(ROOT / "data" / "processed")))
DB_PATH = DATA_DIR / "users.sqlite3"
SECRET_PATH = DATA_DIR / ".pathdsp_auth_secret"

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def get_secret():
    # First use the permanent secret stored in Streamlit Cloud.
    secret = os.environ.get("PATHDSP_AUTH_SECRET")

    if not secret:
        try:
            import streamlit as st
            secret = st.secrets.get("PATHDSP_AUTH_SECRET")
        except Exception:
            secret = None

    if secret:
        return str(secret).encode("utf-8")

    # Local development fallback.
    SECRET_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not SECRET_PATH.exists():
        SECRET_PATH.write_text(secrets.token_urlsafe(48))
        SECRET_PATH.chmod(0o600)

    return SECRET_PATH.read_text().strip().encode("utf-8")

def initialise_auth():
    with connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
    get_secret()

def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt, 310000
    ).hex()

def create_user(full_name, email, password):
    full_name = full_name.strip()
    email = email.strip().lower()

    if len(full_name) < 2:
        raise ValueError("Please enter your full name.")
    if "@" not in email or len(email) > 254:
        raise ValueError("Please enter a valid email address.")
    if len(password) < 10:
        raise ValueError("Password must contain at least 10 characters.")

    salt = secrets.token_bytes(16)
    password_hash = hash_password(password, salt)
    user_id = secrets.token_hex(16)

    try:
        with connect() as con:
            con.execute(
                """INSERT INTO users
                (id, full_name, email, password_hash, password_salt, created_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    user_id, full_name, email, password_hash,
                    salt.hex(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                )
            )
    except sqlite3.IntegrityError:
        raise ValueError("An account with this email already exists.")

    return {"id": user_id, "full_name": full_name, "email": email}

def authenticate_user(email, password):
    with connect() as con:
        row = con.execute(
            "SELECT * FROM users WHERE email = ?",
            (email.strip().lower(),)
        ).fetchone()

    if row is None:
        return None

    salt = bytes.fromhex(row["password_salt"])
    candidate = hash_password(password, salt)

    if not hmac.compare_digest(candidate, row["password_hash"]):
        return None

    return {
        "id": row["id"],
        "full_name": row["full_name"],
        "email": row["email"]
    }


def issue_token(user, remember=False):
    expiry_seconds = (
        60 * 60 * 24 * 30 if remember
        else 60 * 60 * 12
    )

    payload = {
        "sub": user["id"],
        "email": user["email"],
        "exp": int(time.time()) + expiry_seconds
    }

    body = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode()
    ).rstrip(b"=")

    signature = hmac.new(
        get_secret(), body, hashlib.sha256
    ).digest()

    signed = base64.urlsafe_b64encode(
        signature
    ).rstrip(b"=")

    return (body + b"." + signed).decode()


def verify_token(token):
    try:
        body, supplied_signature = token.encode().split(b".", 1)
        expected = base64.urlsafe_b64encode(
            hmac.new(get_secret(), body, hashlib.sha256).digest()
        ).rstrip(b"=")

        if not hmac.compare_digest(supplied_signature, expected):
            return None

        padded = body + b"=" * (-len(body) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded))

        if payload.get("exp", 0) < int(time.time()):
            return None

        with connect() as con:
            row = con.execute(
                "SELECT id, full_name, email FROM users WHERE id = ?",
                (payload["sub"],)
            ).fetchone()

        return dict(row) if row else None
    except Exception:
        return None
