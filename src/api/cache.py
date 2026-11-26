"""The Spotify API response cache: one SQLite file instead of one file per ID.

The cache used to be a directory of JSON files, one per track, artist and
album -- 7.9 GB across ~620k files on the live data. Every lookup globbed the
whole directory first, and the inode count alone made backups and `git status`
on a parent directory slow. Now every response lives in `cache.sqlite` under
the cache root, zlib-compressed (5-16x smaller than the JSON), with:

- atomic writes and multi-process safety from SQLite transactions, replacing
  the temp-file-and-rename scheme;
- the negative cache (IDs Spotify cannot resolve) as a table, kept disjoint
  from the items: storing an item clears its dead row;
- a one-time import of an existing per-file cache the first time a category
  is used. The old files are read, never modified or deleted; once the import
  has run they can be removed by hand.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CATEGORIES = ("tracks", "artists", "albums")
DB_NAME = "cache.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    category TEXT NOT NULL,
    id       TEXT NOT NULL,
    payload  BLOB NOT NULL,          -- zlib-compressed JSON
    PRIMARY KEY (category, id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS dead (    -- IDs the API returned as null
    category TEXT NOT NULL,
    id       TEXT NOT NULL,
    PRIMARY KEY (category, id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS imported (  -- categories whose legacy files are in
    category TEXT PRIMARY KEY
);
"""

# Rows per IN (...) lookup and per insert transaction.
_CHUNK = 900
_IMPORT_BATCH = 5000


def default_cache_root(cache_dir: str | os.PathLike[str] | None = None) -> Path:
    """The cache root: the argument, else `SPOTIFY_API_CACHE_DIR`, else data/api/cache."""
    return Path(cache_dir or os.getenv("SPOTIFY_API_CACHE_DIR") or "data/api/cache")


def iter_cached(
    category: str,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream every cached item in a category, opening and closing the cache around it.

    For the populate commands, which read the whole category once; streaming
    keeps ~70k decoded albums from being held in memory at the same time.
    """
    with ApiCache(default_cache_root(cache_dir)) as cache:
        yield from cache.iter_items(category, limit)


def _encode(item: dict[str, Any]) -> bytes:
    return zlib.compress(json.dumps(item, sort_keys=True, separators=(",", ":")).encode(), 6)


def _decode(payload: bytes) -> dict[str, Any]:
    """Decode one payload, raising ValueError for anything that is not a JSON object.

    Valid JSON that is not an object (`null`, a list, a string) used to be
    returned as if it were an item, and the caller's `.get()` then crashed.
    """
    val = json.loads(zlib.decompress(payload))
    if not isinstance(val, dict):
        raise ValueError(f"cached payload is a {type(val).__name__}, not an object")
    return val


class ApiCache:
    """Cached Spotify API responses keyed by (category, id).

    Safe to share between threads (one connection behind a lock) and between
    processes (SQLite locking; WAL mode lets readers proceed during a write).

    Args:
        root: Cache root directory; `cache.sqlite` is created inside it, and
            legacy `<root>/<category>/*.json` files are imported from it.
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / DB_NAME
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)
        self._imported: set[str] = {
            row[0] for row in self._conn.execute("SELECT category FROM imported")
        }

    def close(self) -> None:
        """Close the underlying connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> ApiCache:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- reads ---------------------------------------------------------------

    def ids(self, category: str) -> set[str]:
        """Every cached ID in a category."""
        self._ensure_imported(category)
        with self._lock:
            rows = self._conn.execute("SELECT id FROM items WHERE category = ?", (category,))
            return {row[0] for row in rows}

    def dead_ids(self, category: str) -> set[str]:
        """IDs in a category the API has already failed to resolve."""
        self._ensure_imported(category)
        with self._lock:
            rows = self._conn.execute("SELECT id FROM dead WHERE category = ?", (category,))
            return {row[0] for row in rows}

    def count(self, category: str) -> int:
        """Number of cached items in a category."""
        self._ensure_imported(category)
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM items WHERE category = ?", (category,)
            ).fetchall()[0][0]

    def get(self, category: str, item_id: str) -> dict[str, Any] | None:
        """One cached item, or None when absent or unreadable."""
        return self.get_many(category, [item_id]).get(item_id)

    def get_many(self, category: str, item_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """The cached items among `item_ids`, by ID.

        An entry that fails to decode is dropped and deleted, so it counts as
        a miss and is refetched rather than failing every later run.
        """
        self._ensure_imported(category)
        wanted = list(dict.fromkeys(item_ids))
        found: dict[str, dict[str, Any]] = {}
        corrupt: list[str] = []
        for start in range(0, len(wanted), _CHUNK):
            chunk = wanted[start : start + _CHUNK]
            placeholders = ",".join("?" * len(chunk))
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT id, payload FROM items WHERE category = ? AND id IN ({placeholders})",
                    (category, *chunk),
                ).fetchall()
            for item_id, payload in rows:
                try:
                    found[item_id] = _decode(payload)
                except (zlib.error, ValueError) as e:
                    logger.warning("Discarding unreadable cached %s %s: %s", category, item_id, e)
                    corrupt.append(item_id)
        if corrupt:
            self._delete(category, corrupt)
        return found

    def iter_items(self, category: str, limit: int | None = None) -> Iterator[dict[str, Any]]:
        """Every cached item in a category, in ID order, decoded lazily.

        Args:
            category: Cache category.
            limit: Stop after this many items.

        Yields:
            Item payloads; unreadable entries are skipped with a warning.
        """
        self._ensure_imported(category)
        last_id = ""
        remaining = None if limit is None else max(0, int(limit))
        # Page by key rather than holding a cursor open across yields, so the
        # lock is never held while the caller works on an item.
        while remaining is None or remaining > 0:
            page_size = _CHUNK if remaining is None else min(_CHUNK, remaining)
            with self._lock:
                rows = self._conn.execute(
                    "SELECT id, payload FROM items WHERE category = ? AND id > ? "
                    "ORDER BY id LIMIT ?",
                    (category, last_id, page_size),
                ).fetchall()
            if not rows:
                return
            for item_id, payload in rows:
                last_id = item_id
                try:
                    yield _decode(payload)
                except (zlib.error, ValueError) as e:
                    logger.warning("Skipping unreadable cached %s %s: %s", category, item_id, e)
            if remaining is not None:
                remaining -= len(rows)

    # -- writes --------------------------------------------------------------

    def put_many(self, category: str, items: Iterable[Any]) -> int:
        """Store items, replacing any earlier copy. Nulls and ID-less items are skipped.

        Returns:
            The number of items stored.
        """
        self._ensure_imported(category)
        rows = [
            (category, str(item["id"]), _encode(item))
            for item in items
            if isinstance(item, dict) and item.get("id")
        ]
        if rows:
            with self._lock, self._conn:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO items (category, id, payload) VALUES (?, ?, ?)", rows
                )
                # An ID that now resolves is no longer dead. Left in place, a
                # stale `dead` row hid the freshly stored item from every
                # reader that consults the negative cache.
                self._conn.executemany(
                    "DELETE FROM dead WHERE category = ? AND id = ?",
                    [(row[0], row[1]) for row in rows],
                )
        return len(rows)

    def mark_dead(self, category: str, item_ids: Iterable[str]) -> None:
        """Record IDs the API could not resolve, so they are not requested again.

        An ID that has a cached item is left alone: the item is the stronger
        evidence, and the two tables must not disagree.
        """
        self._ensure_imported(category)
        rows = [(category, str(i)) for i in item_ids]
        if rows:
            with self._lock, self._conn:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO dead (category, id) "
                    "SELECT ?1, ?2 WHERE NOT EXISTS "
                    "(SELECT 1 FROM items WHERE category = ?1 AND id = ?2)",
                    rows,
                )

    def _delete(self, category: str, item_ids: list[str]) -> None:
        with self._lock, self._conn:
            self._conn.executemany(
                "DELETE FROM items WHERE category = ? AND id = ?",
                [(category, i) for i in item_ids],
            )

    # -- legacy import -------------------------------------------------------

    def _ensure_imported(self, category: str) -> None:
        """Import `<root>/<category>/` from the old one-file-per-ID layout, once.

        The check and the import run inside one `BEGIN IMMEDIATE` transaction.
        The in-memory `_imported` set is only this process's view: two
        processes started together both saw the category as not imported and
        both ran the import, the slower one re-reading every legacy file and
        re-adding legacy dead markers over what the faster one had since
        fetched. Holding the write lock makes the second process wait, then
        find the `imported` row and skip.
        """
        if category not in CATEGORIES:
            raise ValueError(f"Unknown cache category {category!r}")
        if category in self._imported:
            return
        items = dead = unreadable = 0
        legacy = self.root / category
        with self._lock:
            if category in self._imported:
                return
            self._begin_immediate()
            try:
                done = self._conn.execute(
                    "SELECT 1 FROM imported WHERE category = ?", (category,)
                ).fetchone()
                if done is None:
                    if legacy.is_dir():
                        items, dead, unreadable = self._import_dir(legacy)
                    self._conn.execute(
                        "INSERT OR IGNORE INTO imported (category) VALUES (?)", (category,)
                    )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            self._imported.add(category)
        if items or dead:
            logger.warning(
                "Imported %d cached %s (and %d unresolvable ids) from %s into %s. "
                "The old files are no longer read and can be deleted.",
                items,
                category,
                dead,
                legacy,
                self.path,
            )
        if unreadable:
            logger.warning(
                "Skipped %d unreadable %s cache file(s); they will be refetched",
                unreadable,
                category,
            )

    def _begin_immediate(self) -> None:
        """Take the write lock now, waiting out another process's import (lock held)."""
        while True:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                return
            except sqlite3.OperationalError as e:
                # The busy timeout (60s) expired; a large legacy import in
                # another process can legitimately hold the lock for longer.
                if "locked" not in str(e).lower() and "busy" not in str(e).lower():
                    raise
                logger.info("Cache is locked by another process; still waiting")

    def _import_dir(self, legacy: Path) -> tuple[int, int, int]:
        """Copy one legacy category directory into the database.

        Runs inside the caller's transaction (thread lock and SQLite write
        lock both held), so it must not commit.
        """
        category = legacy.name
        items = unreadable = 0
        batch: list[tuple[str, str, bytes]] = []

        def flush() -> None:
            self._conn.executemany(
                "INSERT OR IGNORE INTO items (category, id, payload) VALUES (?, ?, ?)", batch
            )
            batch.clear()

        with os.scandir(legacy) as entries:
            for entry in entries:
                if not entry.name.endswith(".json") or entry.name.startswith("."):
                    continue
                try:
                    with open(entry.path, encoding="utf-8") as f:
                        item = json.load(f)
                except (OSError, ValueError):
                    unreadable += 1
                    continue
                item_id = item.get("id") if isinstance(item, dict) else None
                if not item_id:
                    unreadable += 1
                    continue
                batch.append((category, str(item_id), _encode(item)))
                items += 1
                if len(batch) >= _IMPORT_BATCH:
                    flush()
                    logger.info("Imported %d %s so far", items, category)
        if batch:
            flush()

        dead_dir = legacy / "_dead"
        dead_ids = (
            [p.stem for p in dead_dir.iterdir() if p.suffix == ".marker"]
            if dead_dir.is_dir()
            else []
        )
        if dead_ids:
            # A marker for an ID that also has a cached item is stale.
            self._conn.executemany(
                "INSERT OR IGNORE INTO dead (category, id) "
                "SELECT ?1, ?2 WHERE NOT EXISTS "
                "(SELECT 1 FROM items WHERE category = ?1 AND id = ?2)",
                [(category, i) for i in dead_ids],
            )
        return items, len(dead_ids), unreadable
