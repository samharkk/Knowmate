from pathlib import Path
from typing import Callable

from app.agent.schemas import SessionSummary
from app.memory.db import connect, init_db, utc_now


class ShortTermMemory:
    def __init__(self, db_path: Path, window: int = 6):
        self.db_path = Path(db_path)
        self.window = window
        init_db(self.db_path)

    def ensure_session(self, session_id: str, user_id: str) -> None:
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, user_id, summary, created_at) VALUES (?, ?, '', ?)",
                (session_id, user_id, utc_now()),
            )
            conn.commit()
        finally:
            conn.close()

    def add_message(self, session_id: str, role: str, content: str) -> None:
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, summarized, created_at) VALUES (?, ?, ?, 0, ?)",
                (session_id, role, content, utc_now()),
            )
            conn.commit()
        finally:
            conn.close()

    def recent_messages(self, session_id: str, limit: int | None = None) -> list[dict]:
        limit = limit or self.window * 2
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages "
                "WHERE session_id = ? AND summarized = 0 ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]
        finally:
            conn.close()

    def get_summary(self, session_id: str) -> str:
        conn = connect(self.db_path)
        try:
            row = conn.execute("SELECT summary FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return row["summary"] if row else ""
        finally:
            conn.close()

    def maybe_summarize(
        self,
        session_id: str,
        summarize_fn: Callable[[str, list[dict]], SessionSummary],
    ) -> SessionSummary | None:
        limit = self.window * 2
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT id, role, content FROM messages WHERE session_id = ? AND summarized = 0 ORDER BY id",
                (session_id,),
            ).fetchall()
            if len(rows) <= limit:
                return None
            to_summarize = [dict(r) for r in rows[: len(rows) - limit]]
            current = conn.execute("SELECT summary FROM sessions WHERE id = ?", (session_id,)).fetchone()
            previous = current["summary"] if current else ""
        finally:
            conn.close()

        result = summarize_fn(previous, [{"role": m["role"], "content": m["content"]} for m in to_summarize])

        conn = connect(self.db_path)
        try:
            conn.execute("UPDATE sessions SET summary = ? WHERE id = ?", (result.summary, session_id))
            conn.executemany("UPDATE messages SET summarized = 1 WHERE id = ?", [(m["id"],) for m in to_summarize])
            conn.commit()
        finally:
            conn.close()
        return result
