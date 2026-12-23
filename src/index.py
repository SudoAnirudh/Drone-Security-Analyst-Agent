from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
from typing import Iterable, Iterator

from src.schemas import AlertEvent, FrameRecord, TrackedEntity, normalize_zone

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "many",
    "of",
    "on",
    "or",
    "saw",
    "seen",
    "show",
    "tell",
    "the",
    "there",
    "times",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS frames (
    rowid         INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id      TEXT NOT NULL UNIQUE,
    timestamp     TEXT NOT NULL,
    description   TEXT NOT NULL,
    lat           REAL,
    lon           REAL,
    altitude_m    REAL,
    zone          TEXT NOT NULL,
    sync_status   TEXT NOT NULL,
    sync_delta_s  REAL NOT NULL DEFAULT 0.0,
    entities_text TEXT NOT NULL DEFAULT '',
    raw_json      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames(timestamp);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);

CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
    frame_id,
    zone,
    description,
    entities_text,
    content='frames',
    content_rowid='rowid',
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS frames_ai AFTER INSERT ON frames BEGIN
    INSERT INTO frames_fts(rowid, frame_id, zone, description, entities_text)
    VALUES (new.rowid, new.frame_id, new.zone, new.description, new.entities_text);
END;

CREATE TRIGGER IF NOT EXISTS frames_ad AFTER DELETE ON frames BEGIN
    INSERT INTO frames_fts(frames_fts, rowid, frame_id, zone, description, entities_text)
    VALUES ('delete', old.rowid, old.frame_id, old.zone, old.description, old.entities_text);
END;

CREATE TRIGGER IF NOT EXISTS frames_au AFTER UPDATE ON frames BEGIN
    INSERT INTO frames_fts(frames_fts, rowid, frame_id, zone, description, entities_text)
    VALUES ('delete', old.rowid, old.frame_id, old.zone, old.description, old.entities_text);
    INSERT INTO frames_fts(rowid, frame_id, zone, description, entities_text)
    VALUES (new.rowid, new.frame_id, new.zone, new.description, new.entities_text);
END;

CREATE TABLE IF NOT EXISTS entities (
    track_id        TEXT PRIMARY KEY,
    entity_type     TEXT NOT NULL,
    canonical_label TEXT NOT NULL,
    attributes_json TEXT NOT NULL,
    first_seen      TEXT NOT NULL,
    last_seen       TEXT NOT NULL,
    seen_count      INTEGER NOT NULL,
    zones_json      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id         TEXT PRIMARY KEY,
    rule_id          TEXT NOT NULL,
    severity         TEXT NOT NULL,
    title            TEXT NOT NULL,
    reason           TEXT NOT NULL,
    zone             TEXT NOT NULL,
    entity_key       TEXT NOT NULL,
    first_seen       TEXT NOT NULL,
    last_seen        TEXT NOT NULL,
    occurrence_count INTEGER NOT NULL,
    frame_ids_json   TEXT NOT NULL,
    evidence_json    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
"""


def sanitize_fts_query(raw_query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 MATCH query string."""
    tokens = re.findall(r"[A-Za-z0-9]+", raw_query.lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) >= 2]
    if not filtered:
        filtered = [tok for tok in tokens if len(tok) >= 1]
    if not filtered:
        return ""
    # Prefix-quoted OR tokens avoid FTS5 syntax errors on operators like AND/OR/NOT/()/-
    return " OR ".join(f'"{tok}"*' for tok in filtered[:12])


def _flatten_entities(frame: FrameRecord) -> str:
    parts: list[str] = []
    for ent in frame.entities:
        parts.append(ent.track_id)
        parts.append(ent.entity_type)
        parts.append(ent.canonical_label)
        parts.extend(ent.attributes)
    return " ".join(parts)


class DroneIndex:
    """File-backed SQLite + FTS5 store safe for Streamlit reruns."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Manage transaction commit/rollback AND ensure connection close."""
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.executescript(_SCHEMA_SQL)

    def clear(self) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM frames")
            conn.execute("DELETE FROM entities")
            conn.execute("DELETE FROM alerts")

    def index_all(
        self,
        frames: Iterable[FrameRecord],
        entities: Iterable[TrackedEntity],
        alerts: Iterable[AlertEvent],
    ) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM frames")
            conn.execute("DELETE FROM entities")
            conn.execute("DELETE FROM alerts")

            for frame in frames:
                tel = frame.telemetry
                conn.execute(
                    """
                    INSERT OR REPLACE INTO frames (
                        frame_id, timestamp, description, lat, lon, altitude_m,
                        zone, sync_status, sync_delta_s, entities_text, raw_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        frame.frame_id,
                        frame.timestamp.isoformat(),
                        frame.description,
                        tel.lat if tel else None,
                        tel.lon if tel else None,
                        tel.altitude_m if tel else None,
                        normalize_zone(tel.zone) if tel else "unknown",
                        frame.sync_status,
                        frame.sync_delta_s,
                        _flatten_entities(frame),
                        frame.model_dump_json(),
                    ),
                )

            for ent in entities:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO entities (
                        track_id, entity_type, canonical_label, attributes_json,
                        first_seen, last_seen, seen_count, zones_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ent.track_id,
                        ent.entity_type,
                        ent.canonical_label,
                        json.dumps(ent.attributes),
                        ent.first_seen.isoformat(),
                        ent.last_seen.isoformat(),
                        ent.seen_count,
                        json.dumps(ent.zones_visited),
                    ),
                )

            for alert in alerts:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO alerts (
                        alert_id, rule_id, severity, title, reason, zone,
                        entity_key, first_seen, last_seen, occurrence_count,
                        frame_ids_json, evidence_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        alert.alert_id,
                        alert.rule_id.value,
                        alert.severity.value,
                        alert.title,
                        alert.reason,
                        alert.zone,
                        alert.entity_key,
                        alert.first_seen.isoformat(),
                        alert.last_seen.isoformat(),
                        alert.occurrence_count,
                        json.dumps(alert.frame_ids),
                        json.dumps(alert.evidence),
                    ),
                )

    def search_frames(
        self,
        query: str = "",
        zone: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 8,
    ) -> list[FrameRecord]:
        """Search indexed frames using BM25 FTS5 with safe query sanitization and optional filters."""
        clauses: list[str] = []
        params: list[object] = []

        if zone and zone.strip().lower() != "all":
            clauses.append("f.zone = ?")
            params.append(normalize_zone(zone))
        if start_time is not None:
            clauses.append("f.timestamp >= ?")
            params.append(start_time.isoformat())
        if end_time is not None:
            clauses.append("f.timestamp <= ?")
            params.append(end_time.isoformat())

        sanitized = sanitize_fts_query(query)
        with self._connection() as conn:
            if sanitized:
                where_extra = (" AND " + " AND ".join(clauses)) if clauses else ""
                sql = f"""
                    SELECT f.raw_json, bm25(frames_fts, 1.0, 2.0, 3.0, 2.5) AS score
                    FROM frames_fts
                    JOIN frames f ON f.rowid = frames_fts.rowid
                    WHERE frames_fts MATCH ?{where_extra}
                    ORDER BY score ASC, f.timestamp ASC
                    LIMIT ?
                """
                rows = conn.execute(sql, [sanitized, *params, limit]).fetchall()
                if rows:
                    return [FrameRecord.model_validate_json(row["raw_json"]) for row in rows]

                # Fallback substring search when porter/FTS returns 0 hits
                like_term = f"%{query.strip().lower()}%"
                where_like = " AND ".join(
                    [
                        "(LOWER(f.description) LIKE ? OR LOWER(f.entities_text) LIKE ? OR LOWER(f.zone) LIKE ? OR LOWER(f.frame_id) LIKE ?)",
                        *clauses,
                    ]
                )
                sql_like = f"""
                    SELECT f.raw_json
                    FROM frames f
                    WHERE {where_like}
                    ORDER BY f.timestamp ASC
                    LIMIT ?
                """
                rows = conn.execute(sql_like, [like_term, like_term, like_term, like_term, *params, limit]).fetchall()
                return [FrameRecord.model_validate_json(row["raw_json"]) for row in rows]

            where_clause = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            sql = f"""
                SELECT f.raw_json
                FROM frames f
                {where_clause}
                ORDER BY f.timestamp ASC
                LIMIT ?
            """
            rows = conn.execute(sql, [*params, limit]).fetchall()
            return [FrameRecord.model_validate_json(row["raw_json"]) for row in rows]

    def get_frames_by_ids(self, frame_ids: Iterable[str]) -> list[FrameRecord]:
        ids = list(dict.fromkeys(frame_ids))
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT raw_json FROM frames WHERE frame_id IN ({placeholders}) ORDER BY timestamp ASC",
                ids,
            ).fetchall()
        return [FrameRecord.model_validate_json(row["raw_json"]) for row in rows]

    def get_all_zones(self) -> list[str]:
        with self._connection() as conn:
            rows = conn.execute("SELECT DISTINCT zone FROM frames ORDER BY zone ASC").fetchall()
        return [str(row["zone"]) for row in rows]

    def count_frames(self) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM frames").fetchone()
        return int(row["cnt"]) if row else 0
