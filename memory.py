"""SQLite-backed conversation memory.

Stores every turn forever (so Ordis can recall old conversations later via
search), but only the most recent N turns are sent in each LLM call to keep
context small.
"""
import sqlite3
from datetime import datetime, timezone

from config import MEMORY_DB, HISTORY_TURNS


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(MEMORY_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL
        )
    """)
    return conn


def append(role: str, content: str) -> None:
    with _conn() as c:
        c.execute(
            "INSERT INTO turns (ts, role, content) VALUES (?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), role, content),
        )


def recent_history(turns: int = HISTORY_TURNS) -> list[dict]:
    """Last N user+assistant pairs as a chat-format list."""
    with _conn() as c:
        rows = c.execute(
            "SELECT role, content FROM turns ORDER BY id DESC LIMIT ?",
            (turns * 2,),
        ).fetchall()
    return [{"role": r, "content": ct} for r, ct in reversed(rows)]


def search(needle: str, limit: int = 5) -> list[tuple[str, str, str]]:
    """Naive substring search; returns (ts, role, content) matches."""
    with _conn() as c:
        rows = c.execute(
            "SELECT ts, role, content FROM turns WHERE content LIKE ? "
            "ORDER BY id DESC LIMIT ?",
            (f"%{needle}%", limit),
        ).fetchall()
    return rows
