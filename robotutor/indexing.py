"""SQLite FTS5 index with optional float32 embeddings.

Writes happen inside a transaction. Chunk configuration and embedding-model
identity are stored so incompatible vectors are not mixed.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from robotutor.chunking import chunk_id, chunk_text
from robotutor.extract import extract_document, file_sha256

ALLOWED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}
CATEGORY_PRIORITY = {
    "templates": 0.95,
    "notes": 0.90,
    "lectures": 0.85,
    "textbooks": 0.60,
    "homework": 0.50,
    "solutions": 0.45,
    "exams": 0.40,
}


class IndexError_(RuntimeError):
    pass


class IndexCompatibilityError(IndexError_):
    pass


@dataclass
class Hit:
    chunk_id: str
    relative_path: str
    filename: str
    category: str
    page: int | None
    text: str
    method: str
    ocr: bool
    score: float
    warnings: str
    verified: bool

    def citation(self) -> str:
        if self.page:
            return f"{self.relative_path} p.{self.page}"
        return self.relative_path


def priority_adjustment(score: float, category: str, ocr: bool, verified: bool) -> float:
    """Break near-ties only. A clearly better rank is not overturned."""

    bonus = CATEGORY_PRIORITY.get(category, 0.3)
    if verified:
        bonus += 0.2
    if ocr:
        bonus -= 0.5
    return score + 1e-4 * bonus


def reciprocal_rank_fusion(rankings: dict[str, list[str]], weights: dict[str, float], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for name, identifiers in rankings.items():
        weight = weights.get(name, 0.0)
        for rank, identifier in enumerate(identifiers, start=1):
            scores[identifier] = scores.get(identifier, 0.0) + weight / (k + rank)
    return scores


def format_conflict_note(hits: list[Hit]) -> str | None:
    categories = {hit.category for hit in hits}
    if len(categories) >= 2:
        return (
            "Retrieved passages come from more than one source category ("
            + ", ".join(sorted(categories))
            + "). Course conventions may differ from the textbook. Relevance is not a probability of correctness."
        )
    return None


class DocumentIndex:
    def __init__(
        self,
        db_path: Path,
        data_dir: Path,
        chunk_size: int = 1200,
        overlap: int = 160,
        enable_ocr: bool = True,
        ocr_language: str = "eng",
        ocr_runner=None,
    ):
        self.db_path = Path(db_path)
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.enable_ocr = enable_ocr
        self.ocr_language = ocr_language
        self.ocr_runner = ocr_runner
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.isolation_level = None
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._create_schema()

    def close(self) -> None:
        self._conn.close()

    def _create_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                relative_path TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                category TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                byte_size INTEGER NOT NULL,
                suffix TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 0,
                indexed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pages (
                relative_path TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                method TEXT NOT NULL,
                native_text TEXT,
                ocr_text TEXT,
                warnings TEXT,
                failed INTEGER NOT NULL,
                PRIMARY KEY (relative_path, page_number)
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                relative_path TEXT NOT NULL,
                page_number INTEGER,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                method TEXT NOT NULL,
                ocr INTEGER NOT NULL,
                warnings TEXT,
                category TEXT NOT NULL,
                verified INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vector BLOB NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text,
                chunk_id UNINDEXED,
                tokenize = 'unicode61'
            );
            """
        )
        self._conn.commit()

    def _meta(self) -> dict[str, str]:
        rows = self._conn.execute("SELECT key, value FROM meta").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def build(self, rebuild: bool = False, semantic: bool = False, embedder=None, embedding_model: str | None = None, progress=None) -> dict:
        signature = f"{self.chunk_size}:{self.overlap}:{int(self.enable_ocr)}"
        with self._lock:
            meta = self._meta()
            if meta.get("chunk_signature") and meta["chunk_signature"] != signature and not rebuild:
                raise IndexCompatibilityError(
                    "Chunk settings changed. Rebuild the index before mixing old and new chunks."
                )
            if semantic and embedder is None:
                raise IndexError_("Semantic indexing needs an embedding function.")
            stored_model = meta.get("embedding_model")
            if semantic and stored_model and embedding_model and stored_model != embedding_model:
                self._conn.execute("DELETE FROM embeddings")
                stored_model = None
            try:
                self._conn.execute("BEGIN")
                if rebuild:
                    self._clear_documents()
                summary = self._sync_files(progress)
                self._set_meta("chunk_signature", signature)
                self._set_meta("updated_at", _now())
                if semantic:
                    self._embed_missing(embedder, embedding_model or stored_model or "")
                    self._set_meta("embedding_model", embedding_model or "")
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            return self.summary()

    def _clear_documents(self) -> None:
        self._conn.execute("DELETE FROM embeddings")
        self._conn.execute("DELETE FROM chunks")
        self._conn.execute("DELETE FROM pages")
        self._conn.execute("DELETE FROM documents")
        self._conn.execute("DELETE FROM chunks_fts")

    def _sync_files(self, progress) -> None:
        files = list(self._iter_files())
        seen = set()
        for index, path in enumerate(files, start=1):
            relative = path.relative_to(self.data_dir.resolve()).as_posix()
            seen.add(relative)
            digest = file_sha256(path)
            existing = self._conn.execute(
                "SELECT content_hash FROM documents WHERE relative_path = ?",
                (relative,),
            ).fetchone()
            if existing and existing["content_hash"] == digest:
                if progress:
                    progress(relative, index, len(files), "unchanged")
                continue
            self._remove_document(relative)
            self._insert_document(path, relative, digest)
            if progress:
                progress(relative, index, len(files), "indexed")
        stale = [
            row["relative_path"]
            for row in self._conn.execute("SELECT relative_path FROM documents")
            if row["relative_path"] not in seen
        ]
        for relative in stale:
            self._remove_document(relative)

    def _iter_files(self) -> list[Path]:
        root = self.data_dir.resolve()
        found = []
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            if path.suffix.lower() not in ALLOWED_SUFFIXES:
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                continue
            found.append(resolved)
        return found

    def _remove_document(self, relative: str) -> None:
        ids = [
            row["chunk_id"]
            for row in self._conn.execute("SELECT chunk_id FROM chunks WHERE relative_path = ?", (relative,))
        ]
        for chunk in ids:
            self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk,))
            self._conn.execute("DELETE FROM embeddings WHERE chunk_id = ?", (chunk,))
        self._conn.execute("DELETE FROM chunks WHERE relative_path = ?", (relative,))
        self._conn.execute("DELETE FROM pages WHERE relative_path = ?", (relative,))
        self._conn.execute("DELETE FROM documents WHERE relative_path = ?", (relative,))

    def _insert_document(self, path: Path, relative: str, digest: str) -> None:
        category = relative.split("/", 1)[0] if "/" in relative else "uncategorized"
        pages = extract_document(
            path,
            enable_ocr=self.enable_ocr,
            ocr_language=self.ocr_language,
            ocr_runner=self.ocr_runner,
            cache_dir=self.db_path.parent / "ocr_cache",
        )
        verified = category == "templates"
        if path.suffix.lower() in {".md", ".markdown", ".txt"}:
            head = path.read_text(encoding="utf-8", errors="replace")[:400]
            verified = verified or "<!-- robotutor-verified -->" in head
        self._conn.execute(
            """
            INSERT INTO documents(relative_path, filename, category, content_hash, byte_size, suffix, verified, indexed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (relative, path.name, category, digest, path.stat().st_size, path.suffix.lower(), int(verified), _now()),
        )
        for page in pages:
            self._conn.execute(
                """
                INSERT INTO pages(relative_path, page_number, method, native_text, ocr_text, warnings, failed)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    relative,
                    page.page_number,
                    page.method,
                    page.native_text,
                    page.ocr_text,
                    json.dumps(page.warnings),
                    int(page.failed),
                ),
            )
            text = page.preferred_text
            for chunk_index, piece in enumerate(chunk_text(text, self.chunk_size, self.overlap)):
                identifier = chunk_id(relative, page.page_number, chunk_index, piece)
                ocr = page.method in {"ocr", "mixed"}
                self._conn.execute(
                    """
                    INSERT INTO chunks(chunk_id, relative_path, page_number, chunk_index, text, method, ocr, warnings, category, verified)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        identifier,
                        relative,
                        page.page_number,
                        chunk_index,
                        piece,
                        page.method,
                        int(ocr),
                        json.dumps(page.warnings),
                        category,
                        int(verified),
                    ),
                )
                self._conn.execute(
                    "INSERT INTO chunks_fts(text, chunk_id) VALUES (?, ?)",
                    (piece, identifier),
                )

    def _embed_missing(self, embedder, model_name: str) -> None:
        rows = self._conn.execute(
            """
            SELECT chunks.chunk_id, chunks.text
            FROM chunks
            LEFT JOIN embeddings ON embeddings.chunk_id = chunks.chunk_id
            WHERE embeddings.chunk_id IS NULL
            """
        ).fetchall()
        batch: list[sqlite3.Row] = []
        for row in rows:
            batch.append(row)
            if len(batch) == 8:
                self._embed_batch(batch, embedder, model_name)
                batch = []
        if batch:
            self._embed_batch(batch, embedder, model_name)

    def _embed_batch(self, rows, embedder, model_name: str) -> None:
        texts = [embed_prefix(row["text"], kind="document", model_name=model_name) for row in rows]
        vectors = embedder(texts)
        if len(vectors) != len(rows):
            raise IndexError_("Embedder returned the wrong number of vectors.")
        for row, vector in zip(rows, vectors):
            array = np.asarray(vector, dtype=np.float32)
            norm = float(np.linalg.norm(array))
            if norm > 0:
                array = array / norm
            self._conn.execute(
                "INSERT OR REPLACE INTO embeddings(chunk_id, model, dim, vector) VALUES (?, ?, ?, ?)",
                (row["chunk_id"], model_name, int(array.size), array.astype(np.float32).tobytes()),
            )

    def summary(self) -> dict:
        meta = self._meta()
        documents = self._conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"]
        pages = self._conn.execute("SELECT COUNT(*) AS n FROM pages").fetchone()["n"]
        chunks = self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        fts = self._conn.execute("SELECT COUNT(*) AS n FROM chunks_fts").fetchone()["n"]
        ocr_pages = self._conn.execute(
            "SELECT COUNT(*) AS n FROM pages WHERE method IN ('ocr', 'mixed')"
        ).fetchone()["n"]
        failed_pages = self._conn.execute("SELECT COUNT(*) AS n FROM pages WHERE failed = 1").fetchone()["n"]
        embedded = self._conn.execute("SELECT COUNT(*) AS n FROM embeddings").fetchone()["n"]
        duplicate_text = self._conn.execute(
            """
            SELECT COUNT(*) AS n FROM (
                SELECT relative_path, page_number, text, COUNT(*) AS c
                FROM chunks GROUP BY relative_path, page_number, text HAVING c > 1
            )
            """
        ).fetchone()["n"]
        return {
            "documents": documents,
            "pages": pages,
            "chunks": chunks,
            "fts_rows": fts,
            "ocr_pages": ocr_pages,
            "failed_pages": failed_pages,
            "embedded_chunks": embedded,
            "embedding_model": meta.get("embedding_model"),
            "updated_at": meta.get("updated_at"),
            "chunk_signature": meta.get("chunk_signature"),
            "duplicate_chunk_groups": duplicate_text,
            "consistent": chunks == fts,
            "disk_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
        }

    def keyword_search(self, query: str, limit: int = 4, categories: list[str] | None = None, exclude: list[str] | None = None) -> list[Hit]:
        matches = [item for item in (fts_query(query), distinctive_query(query)) if item]
        if not matches:
            return []
        found: dict[str, float] = {}
        for match in dict.fromkeys(matches):
            rows = self._conn.execute(
                """
                SELECT chunk_id, bm25(chunks_fts) AS rank
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (match, max(limit * 10, 40)),
            ).fetchall()
            for row in rows:
                score = -float(row["rank"])
                previous = found.get(row["chunk_id"])
                if previous is None or score > previous:
                    found[row["chunk_id"]] = score
        hits = []
        for chunk_id_value, score in found.items():
            hit = self._hit(chunk_id_value, score=score)
            if hit and _allowed(hit, categories, exclude):
                hits.append(
                    Hit(
                        chunk_id=hit.chunk_id,
                        relative_path=hit.relative_path,
                        filename=hit.filename,
                        category=hit.category,
                        page=hit.page,
                        text=hit.text,
                        method=hit.method,
                        ocr=hit.ocr,
                        score=priority_adjustment(hit.score, hit.category, hit.ocr, hit.verified),
                        warnings=hit.warnings,
                        verified=hit.verified,
                    )
                )
        return order_hits(hits, query, limit)

    def semantic_search(self, query: str, embedder, embedding_model: str, limit: int = 4, categories: list[str] | None = None, exclude: list[str] | None = None) -> list[Hit]:
        meta_model = self._meta().get("embedding_model")
        if not meta_model:
            raise IndexCompatibilityError("No embeddings are stored. Build the index with semantic embeddings first.")
        if meta_model != embedding_model:
            raise IndexCompatibilityError(
                f"Stored embeddings were produced by {meta_model}, not {embedding_model}. They will not be mixed."
            )
        vector = np.asarray(embedder([embed_prefix(query, kind="query", model_name=embedding_model)])[0], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            return []
        vector = vector / norm
        rows = self._conn.execute(
            """
            SELECT embeddings.chunk_id, embeddings.dim, embeddings.vector
            FROM embeddings
            JOIN chunks ON chunks.chunk_id = embeddings.chunk_id
            """
        ).fetchall()
        scored = []
        for row in rows:
            stored = np.frombuffer(row["vector"], dtype=np.float32)
            if stored.size != vector.size:
                raise IndexCompatibilityError("An embedding has an unexpected dimension and was not used.")
            hit = self._hit(row["chunk_id"], score=float(np.dot(vector, stored)))
            if hit and _allowed(hit, categories, exclude):
                scored.append(hit)
        scored.sort(key=lambda item: item.score, reverse=True)
        return order_hits(scored, query, limit)

    def hybrid_search(self, query: str, embedder, embedding_model: str, limit: int = 4, categories: list[str] | None = None, exclude: list[str] | None = None, semantic_weight: float = 0.65, keyword_weight: float = 0.35) -> list[Hit]:
        keyword_hits = self.keyword_search(query, limit=max(limit * 4, 12), categories=categories, exclude=exclude)
        semantic_hits = self.semantic_search(
            query, embedder, embedding_model, limit=max(limit * 4, 12), categories=categories, exclude=exclude
        )
        fused = reciprocal_rank_fusion(
            {
                "keyword": [hit.chunk_id for hit in keyword_hits],
                "semantic": [hit.chunk_id for hit in semantic_hits],
            },
            {"keyword": keyword_weight, "semantic": semantic_weight},
        )
        by_id = {hit.chunk_id: hit for hit in keyword_hits + semantic_hits}
        ordered = sorted(fused, key=fused.get, reverse=True)
        results = []
        for identifier in ordered:
            hit = by_id[identifier]
            adjusted = priority_adjustment(fused[identifier], hit.category, hit.ocr, hit.verified)
            results.append(
                Hit(
                    chunk_id=hit.chunk_id,
                    relative_path=hit.relative_path,
                    filename=hit.filename,
                    category=hit.category,
                    page=hit.page,
                    text=hit.text,
                    method=hit.method,
                    ocr=hit.ocr,
                    score=adjusted,
                    warnings=hit.warnings,
                    verified=hit.verified,
                )
            )
        return order_hits(results, query, limit)

    def _hit(self, chunk_id_value: str, score: float) -> Hit | None:
        row = self._conn.execute(
            """
            SELECT chunks.*, documents.filename
            FROM chunks JOIN documents ON documents.relative_path = chunks.relative_path
            WHERE chunks.chunk_id = ?
            """,
            (chunk_id_value,),
        ).fetchone()
        if row is None:
            return None
        return Hit(
            chunk_id=row["chunk_id"],
            relative_path=row["relative_path"],
            filename=row["filename"],
            category=row["category"],
            page=row["page_number"],
            text=row["text"],
            method=row["method"],
            ocr=bool(row["ocr"]),
            score=score,
            warnings=row["warnings"] or "",
            verified=bool(row["verified"]),
        )


def _allowed(hit: Hit, categories: list[str] | None, exclude: list[str] | None) -> bool:
    if categories and hit.category not in categories:
        return False
    if not exclude:
        return True
    banned = {item.casefold() for item in exclude}
    return hit.filename.casefold() not in banned and hit.relative_path.casefold() not in banned and hit.chunk_id.casefold() not in banned


# Terms that identify a modeling template. Generic words such as "state" are
# excluded so a template is promoted only when the question actually matches it.
DISTINCTIVE_TERMS = {
    "accelerometer",
    "angle",
    "angular",
    "bearing",
    "bellman",
    "covariance",
    "correlation",
    "ekf",
    "gravity",
    "gyro",
    "gyroscope",
    "imu",
    "jacobian",
    "jacobians",
    "kalman",
    "landmark",
    "landmarks",
    "occupancy",
    "odometry",
    "omega",
    "particle",
    "projection",
    "resampling",
    "slam",
    "theta",
    "ukf",
    "velocity",
}


def fts_query(text: str) -> str:
    terms = significant_terms(text)
    if not terms:
        return ""
    return " OR ".join('"' + term.replace('"', "") + '"' for term in terms)


def distinctive_query(text: str) -> str:
    terms = [term for term in significant_terms(text, limit=32) if term in DISTINCTIVE_TERMS]
    if not terms:
        return ""
    return " OR ".join('"' + term + '"' for term in terms)


_STOP = {
    "why", "how", "what", "when", "where", "which", "who", "the", "and", "or", "not", "near",
    "a", "an", "of", "to", "in", "on", "for", "is", "are", "was", "be", "this", "that", "it",
    "with", "from", "as", "by", "at", "do", "does", "did", "can", "i", "my", "me", "we", "you",
    "if", "into", "about", "than", "then", "so", "but",
}


def significant_terms(text: str, limit: int = 24) -> list[str]:
    """Content words from the whole question.

    Distinctive robotics terms are kept even when they occur after the opening
    scene description. A 16-word prefix dropped "gyroscope" from the IMU question.
    """

    cleaned = "".join(character.lower() if character.isalnum() else " " for character in text)
    distinctive: list[str] = []
    other: list[str] = []
    for token in cleaned.split():
        if len(token) < 2 or token in _STOP:
            continue
        bucket = distinctive if token in DISTINCTIVE_TERMS else other
        if token not in bucket and token not in distinctive and token not in other:
            bucket.append(token)
    return (distinctive + other)[:limit]


def template_relevance(hit: Hit, query_terms: set[str]) -> int:
    if hit.category != "templates":
        return 0
    words = {token for token in "".join(character.lower() if character.isalnum() else " " for character in hit.text).split()}
    return len(query_terms & DISTINCTIVE_TERMS & words)


def order_hits(hits: list[Hit], query: str, limit: int) -> list[Hit]:
    """Keep a relevant template without replacing lecture and textbook hits.

    A template is reserved only when at least two of its distinctive terms
    occur in the query. The remaining slots stay in ordinary rank order, so a
    lecture or textbook that actually matches is not pushed out.
    """

    if limit <= 0 or not hits:
        return []
    query_terms = set(significant_terms(query, limit=32))
    ranked = sorted(hits, key=lambda item: item.score, reverse=True)
    templates = sorted(
        (hit for hit in ranked if hit.category == "templates"),
        key=lambda hit: (template_relevance(hit, query_terms), hit.score),
        reverse=True,
    )
    others = [hit for hit in ranked if hit.category != "templates"]
    chosen: list[Hit] = []
    seen: set[str] = set()

    def add(hit: Hit) -> None:
        if hit.chunk_id in seen:
            return
        seen.add(hit.chunk_id)
        chosen.append(hit)

    if templates and template_relevance(templates[0], query_terms) >= 2 and others:
        slots = 1
        best_file = templates[0].filename
        for hit in templates:
            if hit.filename != best_file or template_relevance(hit, query_terms) < 2:
                continue
            add(hit)
            if sum(1 for item in chosen if item.category == "templates") >= slots:
                break
    for hit in others:
        if len(chosen) >= limit:
            break
        add(hit)
    for hit in ranked:
        if len(chosen) >= limit:
            break
        add(hit)
    return chosen[:limit]


def embed_prefix(text: str, kind: str, model_name: str) -> str:
    if "nomic" in (model_name or "").lower():
        prefix = "search_query: " if kind == "query" else "search_document: "
        return prefix + text
    return text


def build_retrieval_query(statement: str, topic: str, state_variables: list[str], user_text: str) -> str:
    parts = [topic, " ".join(state_variables), statement[:400], user_text]
    return " ".join(part for part in parts if part).strip()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
