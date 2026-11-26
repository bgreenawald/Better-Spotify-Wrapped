"""Tests for the dashboard's in-process caches (dashboard/callbacks/cache.py)."""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from dashboard.callbacks import cache
from dashboard.callbacks.cache import (
    SimpleLRUCache,
    clear_all_caches,
    db_signature,
    make_filter_cache_key,
    make_wrapped_cache_key,
    normalize_date,
)


@pytest.fixture
def db_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in database file behind `MUSIC_DB` (only its stat is read)."""
    path = tmp_path / "music.db"
    path.write_bytes(b"one")
    monkeypatch.setenv("MUSIC_DB", str(path))
    return path


def _filter_key(start="2024-01-01", end="2024-12-31", **overrides) -> str:
    args = {
        "user_id": "alice",
        "start_date": start,
        "end_date": end,
        "exclude_december": True,
        "remove_incognito": False,
        "excluded_tracks": [],
        "excluded_genres": [],
        "excluded_artists": [],
        "excluded_albums": [],
    }
    args.update(overrides)
    return make_filter_cache_key(**args)


# --------------------------------------------------------------------------
# SimpleLRUCache
# --------------------------------------------------------------------------


def test_a_miss_is_none_and_a_hit_returns_the_value() -> None:
    lru = SimpleLRUCache(maxsize=2)
    assert lru.get("k") is None
    lru.set("k", "v")
    assert lru.get("k") == "v"
    assert "k" in lru
    assert len(lru) == 1


def test_the_least_recently_used_entry_is_evicted() -> None:
    lru = SimpleLRUCache(maxsize=2)
    lru.set("a", 1)
    lru.set("b", 2)
    assert lru.get("a") == 1  # "a" is now the most recently used
    lru.set("c", 3)

    assert lru.get("b") is None
    assert lru.get("a") == 1
    assert lru.get("c") == 3
    assert len(lru) == 2


def test_a_hit_is_a_copy_the_caller_may_mutate() -> None:
    """A callback adding a column must not change what the next request gets."""
    lru = SimpleLRUCache()
    lru.set("k", pd.DataFrame({"a": [1, 2]}))

    first = lru.get("k")
    first["b"] = 0
    first.loc[0, "a"] = 99

    assert lru.get("k").to_dict("list") == {"a": [1, 2]}


def test_the_stored_value_is_detached_from_the_callers_frame() -> None:
    lru = SimpleLRUCache()
    frame = pd.DataFrame({"a": [1, 2]})
    lru.set("k", frame)
    frame.loc[0, "a"] = 99

    assert lru.get("k")["a"].tolist() == [1, 2]


def test_frames_inside_containers_are_copied_too() -> None:
    """The Trends cache stores a dict of frames plus plain values."""
    lru = SimpleLRUCache()
    lru.set("k", {"frame": pd.DataFrame({"a": [1]}), "names": ["x"], "n": 3})

    got = lru.get("k")
    got["frame"]["a"] = 5
    got["names"].append("y")

    again = lru.get("k")
    assert again["frame"]["a"].tolist() == [1]
    assert again["names"] == ["x"]
    assert again["n"] == 3


def test_clear_all_caches_empties_every_cache() -> None:
    mine = SimpleLRUCache()
    mine.set("k", 1)
    cache.TRENDS_DATA_CACHE.set("k", 1)
    cache.TOP_ALBUMS_CACHE.set("k", 1)
    cache.GENRE_SUNBURST_CACHE.set("k", 1)

    clear_all_caches()

    assert len(mine) == 0
    assert len(cache.TRENDS_DATA_CACHE) == 0
    assert len(cache.TOP_ALBUMS_CACHE) == 0
    assert len(cache.GENRE_SUNBURST_CACHE) == 0


# --------------------------------------------------------------------------
# Dates in keys
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "2024-01-01",
        "2024-01-01T00:00:00",
        "2024-01-01 00:00:00",
        date(2024, 1, 1),
        datetime(2024, 1, 1),
        pd.Timestamp("2024-01-01"),
    ],
)
def test_every_spelling_of_a_date_normalizes_to_one(value) -> None:
    assert normalize_date(value) == "2024-01-01T00:00:00"


@pytest.mark.parametrize("value", [None, "", pd.NaT])
def test_a_missing_date_normalizes_to_empty(value) -> None:
    assert normalize_date(value) == ""


def test_an_unparseable_date_is_kept_as_text() -> None:
    assert normalize_date("not a date") == "not a date"


@pytest.mark.usefixtures("db_file")
def test_the_picker_and_the_presets_share_a_cache_key() -> None:
    """The picker sends "2024-01-01"; a preset's datetime arrives with a time."""
    from_picker = _filter_key("2024-01-01", "2024-12-31")
    from_preset = _filter_key("2024-01-01T00:00:00", datetime(2024, 12, 31))
    assert from_picker == from_preset
    assert from_picker != _filter_key("2024-01-02", "2024-12-31")


# --------------------------------------------------------------------------
# Keys
# --------------------------------------------------------------------------


@pytest.mark.usefixtures("db_file")
def test_exclusion_order_does_not_change_the_key() -> None:
    assert _filter_key(excluded_tracks=["a", "b"]) == _filter_key(excluded_tracks=["b", "a"])
    assert _filter_key(excluded_tracks=None) == _filter_key(excluded_tracks=[])


@pytest.mark.usefixtures("db_file")
def test_names_containing_separators_do_not_collide() -> None:
    """One track named "a;b" is not the two tracks "a" and "b"."""
    assert _filter_key(excluded_tracks=["a;b"]) != _filter_key(excluded_tracks=["a", "b"])
    # Nor is an excluded track the same filter as an excluded artist.
    assert _filter_key(excluded_tracks=["x"]) != _filter_key(excluded_artists=["x"])


@pytest.mark.usefixtures("db_file")
def test_each_filter_changes_the_key() -> None:
    base = _filter_key()
    assert _filter_key(user_id="bob") != base
    assert _filter_key(exclude_december=False) != base
    assert _filter_key(remove_incognito=True) != base
    assert _filter_key(excluded_genres=["rock"]) != base
    assert _filter_key(excluded_albums=["x"]) != base


@pytest.mark.usefixtures("db_file")
def test_wrapped_keys_differ_by_year_and_user() -> None:
    def key(user="alice", year=2024, tracks=()):
        return make_wrapped_cache_key(user, year, True, False, list(tracks), [], [], [])

    assert key() == key()
    assert key(year=2023) != key()
    assert key(user="bob") != key()
    assert key(tracks=["a", "b"]) == key(tracks=["b", "a"])
    assert key(tracks=["a"]) != key()


# --------------------------------------------------------------------------
# Database signature
# --------------------------------------------------------------------------


def test_the_signature_names_the_file_and_changes_when_it_is_rewritten(db_file: Path) -> None:
    before = db_signature()
    assert before[0] == str(db_file)
    assert db_signature() == before

    db_file.write_bytes(b"rewritten, and longer")

    assert db_signature() != before


def test_a_changed_write_ahead_log_changes_the_signature(db_file: Path) -> None:
    before = db_signature()
    Path(str(db_file) + ".wal").write_bytes(b"pending writes")
    assert db_signature() != before


def test_a_touched_file_changes_the_signature(db_file: Path) -> None:
    """Same size, new modification time: still a different database."""
    before = db_signature()
    stat = db_file.stat()
    os.utime(db_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    assert db_signature() != before


def test_a_missing_database_gives_a_stable_empty_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUSIC_DB", str(tmp_path / "absent.db"))
    assert db_signature() == ("", 0, 0, 0)
    # Keys can still be built; nothing raises for want of a database.
    assert _filter_key() == _filter_key()


def test_an_in_memory_database_has_no_file_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUSIC_DB", ":memory:")
    assert db_signature() == (":memory:", 0, 0, 0)


def test_a_reingest_changes_every_key_and_empties_the_caches(db_file: Path) -> None:
    """Results computed before a re-ingest must not be served after it."""
    lru = SimpleLRUCache()
    key = _filter_key()
    wrapped_key = make_wrapped_cache_key("alice", 2024, True, False, [], [], [], [])
    lru.set(key, pd.DataFrame({"a": [1]}))

    db_file.write_bytes(b"a re-ingested database")

    assert _filter_key() != key
    assert make_wrapped_cache_key("alice", 2024, True, False, [], [], [], []) != wrapped_key
    # The old entry could never be hit again; it is dropped, not left to age out.
    assert len(lru) == 0


@pytest.mark.usefixtures("db_file")
def test_an_unchanged_database_keeps_its_cache_entries() -> None:
    lru = SimpleLRUCache()
    key = _filter_key()
    lru.set(key, 1)

    assert _filter_key() == key
    assert lru.get(key) == 1
