"""SQLite conversation storage. Records are JSON text, never pickle."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from robotutor.formulation import ProblemState


class ConversationError(ValueError):
    pass


class ConversationStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.isolation_level = None
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                model TEXT,
                mode TEXT,
                problem_json TEXT NOT NULL,
                settings_json TEXT
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                position INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                meta_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def create(self, model: str, mode: str) -> str:
        identifier = str(uuid.uuid4())
        now = _now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conversations(id, title, created_at, updated_at, model, mode, problem_json, settings_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (identifier, "New conversation", now, now, model, mode, json.dumps(ProblemState().to_dict()), "{}"),
            )
            self._conn.commit()
        return identifier

    def list_conversations(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT id, title, updated_at, model, mode FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    def load(self, identifier: str) -> dict:
        row = self._conn.execute("SELECT * FROM conversations WHERE id = ?", (identifier,)).fetchone()
        if row is None:
            raise ConversationError(f"No conversation with id {identifier}")
        messages = self._conn.execute(
            "SELECT role, content, meta_json, created_at FROM messages WHERE conversation_id = ? ORDER BY position",
            (identifier,),
        ).fetchall()
        return {
            "id": row["id"],
            "title": row["title"],
            "model": row["model"],
            "mode": row["mode"],
            "problem": json.loads(row["problem_json"]),
            "messages": [
                {
                    "role": item["role"],
                    "content": item["content"],
                    "meta": json.loads(item["meta_json"]) if item["meta_json"] else {},
                    "created_at": item["created_at"],
                }
                for item in messages
            ],
        }

    def save_problem(self, identifier: str, problem: dict, model: str, mode: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE conversations
                SET problem_json = ?, model = ?, mode = ?, updated_at = ?
                WHERE id = ?
                """,
                (json.dumps(problem), model, mode, _now(), identifier),
            )
            self._conn.commit()

    def append_message(self, identifier: str, role: str, content: str, meta: dict | None = None) -> None:
        with self._lock:
            position = self._conn.execute(
                "SELECT COALESCE(MAX(position), 0) + 1 AS n FROM messages WHERE conversation_id = ?",
                (identifier,),
            ).fetchone()["n"]
            self._conn.execute(
                """
                INSERT INTO messages(conversation_id, position, role, content, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (identifier, position, role, content, json.dumps(meta or {}), _now()),
            )
            if role == "user" and position == 1:
                title = " ".join(content.split())[:60] or "New conversation"
                self._conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, identifier))
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (_now(), identifier),
            )
            self._conn.commit()

    def rename(self, identifier: str, title: str) -> None:
        cleaned = title.strip()
        if not cleaned:
            raise ConversationError("A conversation title cannot be empty.")
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (cleaned[:80], _now(), identifier),
            )
            self._conn.commit()
        if cursor.rowcount == 0:
            raise ConversationError(f"No conversation with id {identifier}")

    def clear(self, identifier: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE conversation_id = ?", (identifier,))
            self._conn.execute(
                "UPDATE conversations SET problem_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(ProblemState().to_dict()), _now(), identifier),
            )
            self._conn.commit()

    def delete(self, identifier: str, confirm: bool = False) -> None:
        if not confirm:
            raise ConversationError("Deleting a conversation requires confirm=True.")
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE conversation_id = ?", (identifier,))
            cursor = self._conn.execute("DELETE FROM conversations WHERE id = ?", (identifier,))
            self._conn.commit()
        if cursor.rowcount == 0:
            raise ConversationError(f"No conversation with id {identifier}")

    def export_markdown(self, identifier: str) -> str:
        record = self.load(identifier)
        lines = [
            f"# {record['title']}",
            "",
            f"- model: {record['model']}",
            f"- mode: {record['mode']}",
            "",
            "## Problem",
            "",
            "```json",
            json.dumps(record["problem"], indent=2),
            "```",
            "",
        ]
        for message in record["messages"]:
            lines.extend([f"## {message['role']}", "", message["content"], ""])
            if message["meta"]:
                lines.extend(["```json", json.dumps(message["meta"], indent=2), "```", ""])
        return "\n".join(lines)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
