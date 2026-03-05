from __future__ import annotations

import json
import logging
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import aiosqlite

from .config import Settings
from .models import PageSnapshot

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS monitors (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id          INTEGER NOT NULL,
    url              TEXT    NOT NULL,
    interval_minutes INTEGER NOT NULL DEFAULT 30,
    description      TEXT    NOT NULL DEFAULT '',
    last_hash        TEXT,
    last_text        TEXT,
    last_check_ts    REAL,
    active           INTEGER NOT NULL DEFAULT 1,
    created_ts       REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshot_cache (
    url         TEXT    PRIMARY KEY,
    data        BLOB    NOT NULL,
    cached_ts   REAL    NOT NULL
);
"""


@dataclass
class Monitor:
    id: int
    chat_id: int
    url: str
    interval_minutes: int
    description: str
    last_hash: str | None
    last_text: str | None
    last_check_ts: float | None
    active: bool


class SQLiteStorage:
    """
    Persistent storage via SQLite (aiosqlite):
      • monitors table  — user-defined URL watchers
      • snapshot_cache  — short-lived page snapshot cache (avoids re-fetch)
    """

    def __init__(self, settings: Settings) -> None:
        self._db_path = settings.monitor_db_path
        self._ttl = settings.snapshot_cache_ttl_sec
        self._conn: aiosqlite.Connection | None = None

    async def start(self) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(_SCHEMA)
        await self._conn.commit()
        logger.info("SQLiteStorage opened db=%s", self._db_path)

    async def stop(self) -> None:
        if self._conn:
            await self._conn.close()
            self._conn = None
        logger.info("SQLiteStorage closed")

    # ── Monitors ──────────────────────────────────────────────────────────────

    async def add_monitor(
        self,
        chat_id: int,
        url: str,
        interval_minutes: int,
        description: str,
    ) -> int:
        assert self._conn
        cur = await self._conn.execute(
            "INSERT INTO monitors (chat_id, url, interval_minutes, description, active, created_ts) "
            "VALUES (?, ?, ?, ?, 1, ?)",
            (chat_id, url, interval_minutes, description, time.time()),
        )
        await self._conn.commit()
        monitor_id = cur.lastrowid
        logger.info(
            "Monitor added id=%s chat_id=%s url=%s interval=%sm",
            monitor_id, chat_id, url, interval_minutes,
        )
        return monitor_id  # type: ignore[return-value]

    async def list_monitors(self, chat_id: int) -> list[Monitor]:
        assert self._conn
        async with self._conn.execute(
            "SELECT * FROM monitors WHERE chat_id=? AND active=1 ORDER BY id",
            (chat_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_monitor(row) for row in rows]

    async def list_all_active(self) -> list[Monitor]:
        """Return all active monitors (used by MonitorScheduler on startup)."""
        assert self._conn
        async with self._conn.execute(
            "SELECT * FROM monitors WHERE active=1 ORDER BY id"
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_monitor(row) for row in rows]

    async def delete_monitor(self, monitor_id: int, chat_id: int) -> bool:
        """Soft-delete (set active=0). Returns True if found."""
        assert self._conn
        cur = await self._conn.execute(
            "UPDATE monitors SET active=0 WHERE id=? AND chat_id=?",
            (monitor_id, chat_id),
        )
        await self._conn.commit()
        deleted = cur.rowcount > 0
        if deleted:
            logger.info("Monitor deleted id=%s chat_id=%s", monitor_id, chat_id)
        return deleted

    async def update_monitor_check(
        self,
        monitor_id: int,
        new_hash: str,
        new_text: str,
    ) -> None:
        assert self._conn
        await self._conn.execute(
            "UPDATE monitors SET last_hash=?, last_text=?, last_check_ts=? WHERE id=?",
            (new_hash, new_text[:4000], time.time(), monitor_id),
        )
        await self._conn.commit()

    async def get_monitor(self, monitor_id: int) -> Monitor | None:
        assert self._conn
        async with self._conn.execute(
            "SELECT * FROM monitors WHERE id=?", (monitor_id,)
        ) as cur:
            row = await cur.fetchone()
        return _row_to_monitor(row) if row else None

    # ── Snapshot cache ────────────────────────────────────────────────────────

    async def get_cached(self, url: str) -> PageSnapshot | None:
        assert self._conn
        async with self._conn.execute(
            "SELECT data, cached_ts FROM snapshot_cache WHERE url=?", (url,)
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return None
        age = time.time() - row["cached_ts"]
        if age > self._ttl:
            logger.debug("Snapshot cache expired url=%s age=%.0fs", url, age)
            return None
        try:
            snapshot = pickle.loads(row["data"])  # noqa: S301
            logger.debug("Snapshot cache hit url=%s age=%.0fs", url, age)
            return snapshot
        except Exception as exc:  # noqa: BLE001
            logger.warning("Snapshot cache deserialize error url=%s: %s", url, exc)
            return None

    async def cache_snapshot(self, url: str, snapshot: PageSnapshot) -> None:
        assert self._conn
        data = pickle.dumps(snapshot)
        await self._conn.execute(
            "INSERT OR REPLACE INTO snapshot_cache (url, data, cached_ts) VALUES (?, ?, ?)",
            (url, data, time.time()),
        )
        await self._conn.commit()
        logger.debug("Snapshot cached url=%s bytes=%s", url, len(data))

    async def evict_expired_cache(self) -> None:
        """Remove expired snapshot cache entries."""
        assert self._conn
        threshold = time.time() - self._ttl
        await self._conn.execute(
            "DELETE FROM snapshot_cache WHERE cached_ts < ?", (threshold,)
        )
        await self._conn.commit()


def _row_to_monitor(row: aiosqlite.Row) -> Monitor:
    return Monitor(
        id=row["id"],
        chat_id=row["chat_id"],
        url=row["url"],
        interval_minutes=row["interval_minutes"],
        description=row["description"],
        last_hash=row["last_hash"],
        last_text=row["last_text"],
        last_check_ts=row["last_check_ts"],
        active=bool(row["active"]),
    )
