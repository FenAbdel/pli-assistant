import json
import sqlite3
from contextlib import contextmanager
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from shutil import rmtree
from threading import Lock
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError


class TopicStore:
    """Local storage for topics, PDFs, and conversations in the web app."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self._document_lock = Lock()
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS topics (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL COLLATE NOCASE UNIQUE
                );
                CREATE TABLE IF NOT EXISTS documents (
                    topic_id TEXT NOT NULL REFERENCES topics(id),
                    id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    PRIMARY KEY (topic_id, id)
                );
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    topic_id TEXT NOT NULL REFERENCES topics(id),
                    title TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY,
                    chat_id TEXT NOT NULL REFERENCES chats(id),
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_by_chat ON messages (chat_id);
                CREATE INDEX IF NOT EXISTS chats_by_topic ON chats (topic_id);
                """
            )

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.directory / "topics.sqlite3")
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    @cached_property
    def _chroma(self):
        return chromadb.PersistentClient(
            path=str(self.directory / "index"),
            settings=Settings(anonymized_telemetry=False),
        )

    def collection(self, topic_id):
        return self._chroma.get_or_create_collection(
            name=f"topic-{topic_id}", metadata={"hnsw:space": "cosine"}
        )

    def list_topics(self):
        with self._connect() as db:
            return db.execute("""
                SELECT id, name,
                    (SELECT COUNT(*) FROM chats WHERE topic_id = topics.id) AS chat_count,
                    (SELECT COUNT(*) FROM documents WHERE topic_id = topics.id) AS pdf_count
                FROM topics ORDER BY rowid
            """).fetchall()

    def delete_topic(self, topic_id):
        """Remove one topic and its local files, including any partially indexed uploads."""
        if not isinstance(topic_id, str) or len(topic_id) != 32 or any(
            char not in "0123456789abcdef" for char in topic_id
        ):
            raise ValueError("Invalid topic ID")
        with self._document_lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM topics WHERE id = ?", (topic_id,)).fetchone():
                return
            db.execute(
                "DELETE FROM messages WHERE chat_id IN (SELECT id FROM chats WHERE topic_id = ?)",
                (topic_id,),
            )
            for table in ("chats", "documents"):
                db.execute(f"DELETE FROM {table} WHERE topic_id = ?", (topic_id,))
            db.execute("DELETE FROM topics WHERE id = ?", (topic_id,))

            if (self.directory / "index").exists():
                try:
                    self._chroma.delete_collection(name=f"topic-{topic_id}")
                except NotFoundError:
                    pass
            folder = self.directory / "pdfs" / topic_id
            if folder.exists():
                rmtree(folder)

    def create_topic(self, name):
        topic_id = uuid4().hex
        with self._connect() as db:
            db.execute("INSERT INTO topics VALUES (?, ?)", (topic_id, name))
            db.execute("INSERT INTO chats VALUES (?, ?, ?)", (uuid4().hex, topic_id, "Chat 1"))
        return topic_id

    def list_chats(self, topic_id):
        with self._connect() as db:
            return db.execute(
                """
                SELECT chats.id, chats.title, (
                    SELECT content FROM messages
                    WHERE chat_id = chats.id AND role = 'user'
                    ORDER BY id LIMIT 1
                ) AS first_question
                FROM chats WHERE topic_id = ? ORDER BY chats.rowid
                """,
                (topic_id,),
            ).fetchall()

    def create_chat(self, topic_id):
        chat_id = uuid4().hex
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO chats
                SELECT ?, ?, 'Chat ' || (COALESCE(MAX(CAST(SUBSTR(title, 6) AS INTEGER)), 0) + 1)
                FROM chats WHERE topic_id = ?
                """,
                (chat_id, topic_id, topic_id),
            )
        return chat_id

    def delete_chat(self, topic_id, chat_id):
        with self._connect() as db:
            db.execute(
                """
                DELETE FROM messages WHERE chat_id IN (
                    SELECT id FROM chats WHERE topic_id = ? AND id = ?
                )
                """,
                (topic_id, chat_id),
            )
            db.execute(
                "DELETE FROM chats WHERE topic_id = ? AND id = ?", (topic_id, chat_id)
            )

    def list_documents(self, topic_id):
        with self._connect() as db:
            return db.execute(
                "SELECT id, name FROM documents WHERE topic_id = ? ORDER BY rowid",
                (topic_id,),
            ).fetchall()

    def add_document(self, topic_id, name, content, index_upload):
        """Index and save a new PDF. Identical bytes within a topic reuse its index."""
        document_id = sha256(content).hexdigest()
        with self._document_lock, self._connect() as db:
            if not db.execute("SELECT 1 FROM topics WHERE id = ?", (topic_id,)).fetchone():
                raise ValueError("Topic no longer exists")
            if db.execute(
                "SELECT 1 FROM documents WHERE topic_id = ? AND id = ?",
                (topic_id, document_id),
            ).fetchone():
                return False

            index_upload(content, name, document_id, self.collection(topic_id))
            path = self._pdf_path(topic_id, document_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = path.with_suffix(".part")
            try:
                temporary_path.write_bytes(content)
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)
            db.execute("INSERT INTO documents VALUES (?, ?, ?)", (topic_id, document_id, name))
        return True

    def remove_document(self, topic_id, document_id):
        with self._document_lock:
            with self._connect() as db:
                removed = db.execute(
                    "DELETE FROM documents WHERE topic_id = ? AND id = ?",
                    (topic_id, document_id),
                ).rowcount
            if removed:
                self._pdf_path(topic_id, document_id).unlink(missing_ok=True)
                self.collection(topic_id).delete(where={"document_id": document_id})

    def _pdf_path(self, topic_id, document_id):
        return self.directory / "pdfs" / topic_id / f"{document_id}.pdf"

    def load_messages(self, chat_id):
        with self._connect() as db:
            return [
                {"role": row["role"], "content": row["content"], "sources": json.loads(row["sources"])}
                for row in db.execute(
                    "SELECT role, content, sources FROM messages WHERE chat_id = ? ORDER BY id",
                    (chat_id,),
                )
            ]

    def save_turn(self, chat_id, question, answer, sources):
        with self._connect() as db:
            db.executemany(
                "INSERT INTO messages (chat_id, role, content, sources) VALUES (?, ?, ?, ?)",
                [
                    (chat_id, "user", question, "[]"),
                    (chat_id, "assistant", answer, json.dumps(sources)),
                ],
            )
