"""In-process caches for the dashboard's expensive, DuckDB-backed queries.

Shared by the Wrapped and Trends callbacks, which is why these live apart from
either module.

Every cache key carries the database's signature (path, modification time and
size, see `db_signature`), so results computed before a re-ingest are never
served afterwards. The caches are per-process and bounded: an entry can be
evicted, or simply absent in another worker, so every reader must be able to
recompute on a miss.
"""

from __future__ import annotations

import hashlib
import os
import threading
import weakref
from collections import OrderedDict
from typing import Any

import pandas as pd

from dashboard.conn import get_db_path

# Every cache created in this process, so a database change can empty them all.
_ALL_CACHES: weakref.WeakSet[SimpleLRUCache] = weakref.WeakSet()
_SIGNATURE_LOCK = threading.Lock()
_last_signature: tuple | None = None


def _copy(value: Any) -> Any:
    """A copy of a cached value that the caller may mutate freely.

    DataFrames are copied, as are the DataFrames inside a dict, list or tuple
    of them. Anything else is returned as is, so only immutable values (or
    ones the caller will not mutate) should be cached besides frames.
    """
    if isinstance(value, pd.DataFrame | pd.Series):
        return value.copy()
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_copy(v) for v in value)
    return value


class SimpleLRUCache:
    """Very small, in-process LRU cache keyed by strings.

    Holds DataFrames, or dicts/lists/tuples of them. Values are copied on the
    way in and on the way out: a callback that adds a column to (or filters in
    place) the frame it was handed would otherwise change what every later
    request receives.

    Guarded by a lock: Dash under gunicorn or waitress serves callbacks from a
    thread pool, so two requests can interleave a get and a set and corrupt the
    OrderedDict. The lock is far cheaper than the queries it protects.
    """

    def __init__(self, maxsize: int = 20):
        self.maxsize = maxsize
        self._store: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()
        _ALL_CACHES.add(self)

    def get(self, key: str) -> Any | None:
        """The cached value for `key` (a private copy), or None on a miss."""
        with self._lock:
            if key not in self._store:
                return None
            self._store.move_to_end(key)
            val = self._store[key]
        # Copied outside the lock: the stored object is never mutated, and a
        # large frame should not hold up other threads' lookups.
        return _copy(val)

    def set(self, key: str, value: Any) -> None:
        """Store a private copy of `value`, evicting the least recently used."""
        value = _copy(value)
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self.maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._store


# Lightweight in-process LRU caches for expensive, DuckDB-backed computations.
#
# Trends: one entry per (filters, chart) holding that chart's frames. These
# are the frames that used to be serialized into the browser's `tab-2-data`
# store (up to ~19 MB of JSON for tracks on a full history), so the bound is
# deliberately small.
TRENDS_DATA_CACHE = SimpleLRUCache(maxsize=12)
# Wrapped: the chart's ten albums (never the full frame), and the sunburst rows.
TOP_ALBUMS_CACHE = SimpleLRUCache(maxsize=50)
GENRE_SUNBURST_CACHE = SimpleLRUCache(maxsize=50)


def clear_all_caches() -> None:
    """Empty every cache in this process."""
    for cache in list(_ALL_CACHES):
        cache.clear()


def db_signature() -> tuple[str, int, int, int]:
    """Identify the current contents of the database file.

    Returns:
        (path, mtime_ns, size, WAL mtime_ns). It changes whenever the file is
        rewritten, e.g. by a re-ingest while the dashboard is running. DuckDB
        can hold recent writes in a `.wal` file beside the database, hence the
        last element. An in-memory or missing database gives zeros.

    As a side effect, the first call that sees a new signature empties every
    cache: the old entries can never be hit again (their keys carry the old
    signature) and would only hold memory until evicted.
    """
    global _last_signature
    try:
        path = get_db_path()
    except OSError:
        path = ""
    signature: tuple[str, int, int, int] = (path, 0, 0, 0)
    if path and path != ":memory:":
        try:
            stat = os.stat(path)
            try:
                wal_mtime = os.stat(path + ".wal").st_mtime_ns
            except OSError:
                wal_mtime = 0
            signature = (path, stat.st_mtime_ns, stat.st_size, wal_mtime)
        except OSError:
            pass
    with _SIGNATURE_LOCK:
        changed = _last_signature is not None and _last_signature != signature
        _last_signature = signature
    if changed:
        clear_all_caches()
    return signature


def normalize_date(value: Any) -> str:
    """One spelling for a date, however the control that produced it wrote it.

    The date picker sends "2024-01-01", the preset chips a datetime that Dash
    serializes as "2024-01-01T00:00:00", and a callback may hold a Timestamp.
    All three are the same filter and must give the same cache key.

    Returns:
        An ISO-8601 timestamp ("2024-01-01T00:00:00"), "" for None/NaT, or the
        value's `str()` if it cannot be parsed as a date.
    """
    if value is None or value == "":
        return ""
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return str(value)
    if pd.isna(ts):
        return ""
    return ts.isoformat()


def _to_tuple(x: Any) -> tuple[str, ...]:
    if x is None:
        return ()
    if isinstance(x, list | tuple | set | frozenset):
        return tuple(sorted(map(str, x)))
    return (str(x),)


def _digest(parts: tuple) -> str:
    # Hash a repr of the whole tuple rather than joining on "|" and ";": a
    # track actually named "a;b" could otherwise collide with two tracks named
    # "a" and "b", silently serving one filter's results for another.
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def make_filter_cache_key(
    user_id,
    start_date,
    end_date,
    exclude_december,
    remove_incognito,
    excluded_tracks,
    excluded_genres,
    excluded_artists,
    excluded_albums,
) -> str:
    """Create a stable cache key from filter inputs and the database signature."""
    parts = (
        db_signature(),
        _to_tuple(user_id),
        normalize_date(start_date),
        normalize_date(end_date),
        bool(exclude_december),
        bool(remove_incognito),
        _to_tuple(excluded_tracks),
        _to_tuple(excluded_genres),
        _to_tuple(excluded_artists),
        _to_tuple(excluded_albums),
    )
    return _digest(parts)


def make_wrapped_cache_key(
    user_id,
    selected_year,
    exclude_december,
    remove_incognito,
    excluded_tracks,
    excluded_artists,
    excluded_albums,
    excluded_genres,
) -> str:
    """Cache key for one Wrapped selection, including the database signature."""
    parts = (
        db_signature(),
        str(user_id or ""),
        selected_year,
        bool(exclude_december),
        bool(remove_incognito),
        _to_tuple(excluded_tracks),
        _to_tuple(excluded_artists),
        _to_tuple(excluded_albums),
        _to_tuple(excluded_genres),
    )
    return _digest(parts)
