"""Локальный журнал сообщений и очередь индексации в Pinecone."""

import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from haystack import Document


class History:
    """Хранит сообщения по порядку получения и состояние записи каждой темы."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS listening (
                scope TEXT PRIMARY KEY,
                session_id TEXT NOT NULL UNIQUE,
                active INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                seq INTEGER PRIMARY KEY,
                id TEXT NOT NULL UNIQUE,
                scope TEXT NOT NULL,
                session_id TEXT,
                content TEXT NOT NULL,
                meta TEXT NOT NULL,
                indexed INTEGER NOT NULL DEFAULT 0,
                retry_after INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS recent ON messages(scope, seq);
            CREATE INDEX IF NOT EXISTS by_session ON messages(session_id, seq);
            CREATE INDEX IF NOT EXISTS pending ON messages(seq) WHERE indexed = 0;
        """)

    def close(self) -> None:
        self._db.close()

    def start(self, scope: str) -> bool | None:
        """True — начато, False — уже идёт, None — ждёт отправки предыдущий итог."""
        with self._db:
            result = self._db.execute(
                """INSERT INTO listening VALUES (?, ?, 1)
                   ON CONFLICT(scope) DO NOTHING""",
                (scope, uuid4().hex),
            )
            if result.rowcount == 1:
                return True
            return False if self._active(scope) else None

    def stop(self, scope: str) -> str | None:
        """До успешной отправки итога повторная остановка возвращает тот же ID."""
        with self._db:
            row = self._db.execute(
                "UPDATE listening SET active = 0 WHERE scope = ? RETURNING session_id",
                (scope,),
            ).fetchone()
            return row[0] if row else None

    def complete(self, session_id: str) -> None:
        with self._db:
            self._db.execute(
                "DELETE FROM listening WHERE session_id = ? AND active = 0",
                (session_id,),
            )

    def _active(self, scope: str) -> str | None:
        row = self._db.execute(
            "SELECT session_id FROM listening WHERE scope = ? AND active = 1",
            (scope,),
        ).fetchone()
        return row[0] if row else None

    def record(self, doc: Document) -> bool:
        """Сохраняет сообщение до сетевых вызовов. Повторный ID пропускается."""
        meta = doc.meta.copy()
        scope = meta["scope"]
        meta.pop("session_id", None)
        with self._db:
            session_id = self._active(scope)
            if session_id:
                meta["session_id"] = session_id
            result = self._db.execute(
                """INSERT INTO messages (id, scope, session_id, content, meta)
                   VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING""",
                (
                    doc.id,
                    scope,
                    session_id,
                    doc.content,
                    json.dumps(meta, ensure_ascii=False),
                ),
            )
            return result.rowcount == 1

    def _documents(self, sql: str, params: tuple) -> list[Document]:
        return [
            Document(id=key, content=content, meta=json.loads(meta))
            for key, content, meta in self._db.execute(sql, params)
        ]

    def pending(self, limit: int = 32, *, ready_at: int | None = None) -> list[Document]:
        return self._documents(
            """SELECT id, content, meta FROM messages
               WHERE indexed = 0 AND (? IS NULL OR retry_after <= ?) ORDER BY seq LIMIT ?""",
            (ready_at, ready_at, limit),
        )

    def defer(self, key: str, retry_after: int) -> None:
        with self._db:
            self._db.execute("UPDATE messages SET retry_after = ? WHERE id = ?", (retry_after, key))

    def lookup(self, scope: str, message_id: int) -> Document | None:
        found = self._documents(
            "SELECT id, content, meta FROM messages WHERE scope = ? AND id = ?",
            (scope, f"{scope}:{message_id}"),
        )
        return found[0] if found else None

    def mark_indexed(self, ids: list[str]) -> None:
        with self._db:
            self._db.executemany(
                "UPDATE messages SET indexed = 1 WHERE id = ?",
                ((key,) for key in ids),
            )

    def context(self, scope: str, limit: int = 15) -> list[Document]:
        """Во время обсуждения учитываем все реплики с момента старта."""
        session_id = self._active(scope)
        if session_id and (messages := self.session(scope, session_id)):
            return messages
        return self._documents(
            """SELECT id, content, meta FROM messages
               WHERE scope = ? ORDER BY seq DESC LIMIT ?""",
            (scope, limit),
        )[::-1]

    def session(self, scope: str, session_id: str) -> list[Document]:
        return self._documents(
            """SELECT id, content, meta FROM messages
               WHERE scope = ? AND session_id = ? ORDER BY seq""",
            (scope, session_id),
        )
