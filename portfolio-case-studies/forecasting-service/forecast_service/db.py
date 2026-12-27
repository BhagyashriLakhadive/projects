"""Database adapter: SQLite for quick local runs, PostgreSQL for Compose."""
import os
import sqlite3
from contextlib import contextmanager

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS stores (
        store_id TEXT PRIMARY KEY, region TEXT NOT NULL, capacity INTEGER NOT NULL CHECK(capacity > 0))""",
    """CREATE TABLE IF NOT EXISTS weekly_sales (
        store_id TEXT NOT NULL REFERENCES stores(store_id), week TEXT NOT NULL,
        units INTEGER NOT NULL CHECK(units >= 0), PRIMARY KEY(store_id, week))""",
    """CREATE TABLE IF NOT EXISTS forecast_log (
        store_id TEXT NOT NULL REFERENCES stores(store_id), target_week TEXT NOT NULL,
        model_version TEXT NOT NULL, predicted_units DOUBLE PRECISION NOT NULL,
        created_at TEXT NOT NULL, PRIMARY KEY(store_id, target_week, model_version))""",
]

@contextmanager
def connect(database_url=None):
    url = database_url or os.getenv("DATABASE_URL", "sqlite:///forecast.db")
    postgres = url.startswith(("postgresql://", "postgres://"))
    if postgres:
        import psycopg
        con = psycopg.connect(url)
    elif url.startswith("sqlite:///"):
        con = sqlite3.connect(url.removeprefix("sqlite:///"))
        con.execute("PRAGMA foreign_keys = ON")
    else:
        raise ValueError("Use sqlite:///path or postgresql://...")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()

def sql(con, statement, params=()):
    return con.execute(statement.replace("?", "%s") if not isinstance(con, sqlite3.Connection)
                       else statement, params)

def initialize(con):
    for statement in SCHEMA:
        sql(con, statement)
