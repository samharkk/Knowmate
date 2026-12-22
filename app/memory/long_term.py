from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from app.agent.schemas import MemoryExtraction
from app.memory.db import connect, init_db, utc_now
from app.memory.vector_index import MemoryIndex

VALID_CATEGORIES = {"preference", "interest", "goal", "fact"}


@dataclass
class MemoryRecord:
    id: str
    user_id: str
    category: str
    content: str
    importance: int
    created_at: str
    last_used_at: str | None = None


class LongTermMemory:
    def __init__(self, db_path: Path, index: MemoryIndex | None = None, min_importance: int = 2):
        self.db_path = Path(db_path)
        self.index = index
        self.min_importance = min_importance
        init_db(self.db_path)

    def add(self, user_id: str, content: str, category: str, importance: int = 3) -> MemoryRecord | None:
        content = content.strip()
        if not content or importance < self.min_importance:
            return None
        if category not in VALID_CATEGORIES:
            raise ValueError(f"invalid category: {category}")
        rec = MemoryRecord(
            id=uuid.uuid4().hex[:12],
            user_id=user_id,
            category=category,
            content=content,
            importance=importance,
            created_at=utc_now(),
        )
        conn = connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO memories (id, user_id, category, content, importance, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (rec.id, rec.user_id, rec.category, rec.content, rec.importance, rec.created_at),
            )
            conn.commit()
        finally:
            conn.close()
        if self.index is not None:
            self.index.add(rec.id, rec.content)
        return rec

    def list(self, user_id: str) -> list[MemoryRecord]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM memories WHERE user_id = ? ORDER BY importance DESC, created_at DESC",
                (user_id,),
            ).fetchall()
            return [self._to_record(r) for r in rows]
        finally:
            conn.close()

    def delete(self, memory_id: str) -> bool:
        conn = connect(self.db_path)
        try:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
            deleted = cur.rowcount > 0
        finally:
            conn.close()
        if deleted and self.index is not None:
            self.index.delete(memory_id)
        return deleted

    def clear(self, user_id: str) -> int:
        ids = [m.id for m in self.list(user_id)]
        conn = connect(self.db_path)
        try:
            cur = conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
            conn.commit()
            n = cur.rowcount
        finally:
            conn.close()
        if self.index is not None:
            for mid in ids:
                self.index.delete(mid)
        return n

    def recall(self, user_id: str, query: str, k: int = 3) -> list[MemoryRecord]:
        owned = self.list(user_id)
        if self.index is None or not owned:
            return owned[:k]
        by_id = {m.id: m for m in owned}
        recalled: list[MemoryRecord] = []
        for mid, _score in self.index.search(query, k * 3):
            rec = by_id.get(mid)
            if rec is not None and rec not in recalled:
                recalled.append(rec)
            if len(recalled) >= k:
                break
        if recalled:
            ts = utc_now()
            conn = connect(self.db_path)
            try:
                conn.executemany(
                    "UPDATE memories SET last_used_at = ? WHERE id = ?",
                    [(ts, r.id) for r in recalled],
                )
                conn.commit()
            finally:
                conn.close()
            for r in recalled:
                r.last_used_at = ts
        return recalled

    def store_extraction(self, user_id: str, extraction: MemoryExtraction) -> list[MemoryRecord]:
        existing = {m.content for m in self.list(user_id)}
        stored: list[MemoryRecord] = []
        for fact in extraction.facts:
            if fact.content.strip() in existing:
                continue
            rec = self.add(user_id, fact.content, fact.category, fact.importance)
            if rec is not None:
                stored.append(rec)
                existing.add(rec.content)
        return stored

    @staticmethod
    def _to_record(row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            user_id=row["user_id"],
            category=row["category"],
            content=row["content"],
            importance=row["importance"],
            created_at=row["created_at"],
            last_used_at=row["last_used_at"],
        )
