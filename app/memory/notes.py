from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from app.memory.db import connect, init_db, utc_now


@dataclass
class Note:
    id: str
    title: str
    content: str
    tags: list[str]
    created_at: str


class NoteStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def add(self, title: str, content: str, tags: list[str] | None = None) -> Note:
        note = Note(
            id=uuid.uuid4().hex[:12],
            title=title.strip(),
            content=content.strip(),
            tags=tags or [],
            created_at=utc_now(),
        )
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO notes (id, title, content, tags, created_at) VALUES (?, ?, ?, ?, ?)",
                (note.id, note.title, note.content, ",".join(note.tags), note.created_at),
            )
            conn.commit()
        finally:
            conn.close()
        return note

    def search(self, keyword: str) -> list[Note]:
        like = f"%{keyword.strip()}%"
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM notes WHERE title LIKE ? OR content LIKE ? OR tags LIKE ? ORDER BY created_at DESC",
                (like, like, like),
            ).fetchall()
            return [self._to_note(r) for r in rows]
        finally:
            conn.close()

    def list(self) -> list[Note]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute("SELECT * FROM notes ORDER BY created_at DESC").fetchall()
            return [self._to_note(r) for r in rows]
        finally:
            conn.close()

    def delete(self, note_id: str) -> bool:
        conn = connect(self.db_path)
        try:
            cur = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    @staticmethod
    def _to_note(row) -> Note:
        tags = [t for t in row["tags"].split(",") if t]
        return Note(id=row["id"], title=row["title"], content=row["content"], tags=tags, created_at=row["created_at"])
