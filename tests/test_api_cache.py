"""Tests for the Spotify API cache layer: null handling, atomicity, recovery."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from spotipy.exceptions import SpotifyException

from src.api.api import SpotifyDataCollector
from src.api.cache import ApiCache, iter_cached


@pytest.fixture
def collector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SpotifyDataCollector:
    """A collector with a temp cache dir and no real Spotify client."""
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "test-id")
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "test-secret")
    monkeypatch.delenv("DATA_DIR", raising=False)
    c = SpotifyDataCollector(cache_dir=tmp_path / "cache", rate_limit_delay=0.0)
    # No test here should reach the network.
    c.spotify_client = None  # type: ignore[assignment]
    return c


def test_constructor_does_not_require_data_dir(collector: SpotifyDataCollector) -> None:
    """DB-only commands must not fail on an unset DATA_DIR."""
    assert collector.data_dir is None


def test_null_item_does_not_discard_good_items(collector: SpotifyDataCollector) -> None:
    """A null in the response must not cost the batch its resolved items."""
    requested = ["good1", "dead1", "good2"]

    def api_fn(_batch: list[str]) -> list[Any]:
        return [{"id": "good1", "name": "A"}, None, {"id": "good2", "name": "B"}]

    items = collector._fetch_cached("tracks", requested, 50, api_fn)

    assert sorted(i["id"] for i in items) == ["good1", "good2"]
    assert collector._get_cached_ids("tracks") == {"good1", "good2"}


def test_unresolvable_id_is_negative_cached(collector: SpotifyDataCollector) -> None:
    """A null ID is recorded so later runs stop re-requesting it."""
    calls: list[list[str]] = []

    def api_fn(batch: list[str]) -> list[Any]:
        calls.append(list(batch))
        return [{"id": "good1", "name": "A"}, None]

    collector._fetch_cached("tracks", ["good1", "dead1"], 50, api_fn)
    assert "dead1" in collector._get_dead_ids("tracks")

    # Second run: good1 is cached, dead1 is known-dead, so no request at all.
    collector._fetch_cached("tracks", ["good1", "dead1"], 50, api_fn)
    assert len(calls) == 1


def test_corrupt_cache_entry_is_treated_as_a_miss(collector: SpotifyDataCollector) -> None:
    """An undecodable entry must self-heal by refetching, not crash forever."""
    collector._save_cache("tracks", [{"id": "t1", "name": "original"}])
    with sqlite3.connect(collector.cache.path) as raw:
        raw.execute("UPDATE items SET payload = ? WHERE id = 't1'", (b"not zlib",))

    def api_fn(_batch: list[str]) -> list[Any]:
        return [{"id": "t1", "name": "recovered"}]

    items = collector._fetch_cached("tracks", ["t1"], 50, api_fn)

    assert items == [{"id": "t1", "name": "recovered"}]
    assert collector.cache.get("tracks", "t1") == {"id": "t1", "name": "recovered"}


def test_cache_round_trips_and_replaces(tmp_path: Path) -> None:
    """Saved payloads come back intact; saving an id again replaces it."""
    with ApiCache(tmp_path) as cache:
        cache.put_many("albums", [{"id": "a1", "tracks": {"items": [{"id": "x"}]}}])
        cache.put_many("albums", [{"id": "a1", "name": "second"}])
        assert cache.get("albums", "a1") == {"id": "a1", "name": "second"}
        assert cache.count("albums") == 1
    assert (tmp_path / "cache.sqlite").exists()


def test_iter_items_is_ordered_and_limited(tmp_path: Path) -> None:
    with ApiCache(tmp_path) as cache:
        cache.put_many("artists", [{"id": f"a{i:04d}"} for i in range(2000)])
    ids = [item["id"] for item in iter_cached("artists", tmp_path, limit=1500)]
    assert len(ids) == 1500
    assert ids == sorted(ids)
    assert len(list(iter_cached("artists", tmp_path))) == 2000


def test_legacy_file_cache_is_imported_once(tmp_path: Path) -> None:
    """An existing one-file-per-id cache is read in, and its files left alone."""
    tracks = tmp_path / "tracks"
    (tracks / "_dead").mkdir(parents=True)
    (tracks / "t1.json").write_text(json.dumps({"id": "t1", "name": "A"}), encoding="utf-8")
    (tracks / "t2.json").write_text('{"id": "t2", "na', encoding="utf-8")  # truncated
    (tracks / "_dead" / "gone.marker").touch()

    with ApiCache(tmp_path) as cache:
        assert cache.ids("tracks") == {"t1"}  # the truncated file is a miss
        assert cache.dead_ids("tracks") == {"gone"}

    # A file added after the import is not picked up again: the import is once.
    (tracks / "t3.json").write_text(json.dumps({"id": "t3"}), encoding="utf-8")
    with ApiCache(tmp_path) as cache:
        assert cache.ids("tracks") == {"t1"}
    assert (tracks / "t1.json").exists()


def test_save_cache_skips_nulls_and_idless_items(collector: SpotifyDataCollector) -> None:
    """Null and malformed entries are skipped rather than raising."""
    collector._save_cache("artists", [None, {"no_id": 1}, {"id": "a1"}])  # type: ignore[list-item]
    assert collector._get_cached_ids("artists") == {"a1"}


def test_batch_is_bisected_on_400(collector: SpotifyDataCollector) -> None:
    """One malformed ID must not cost the whole batch."""
    attempted: list[list[str]] = []

    def api_fn(batch: list[str]) -> list[Any]:
        attempted.append(list(batch))
        if "bad" in batch and len(batch) > 1:
            raise SpotifyException(400, -1, "invalid id", headers={})
        if batch == ["bad"]:
            raise SpotifyException(400, -1, "invalid id", headers={})
        return [{"id": i} for i in batch]

    items = collector._fetch_cached("tracks", ["g1", "g2", "bad", "g3"], 50, api_fn)

    # The good IDs survive even though one ID poisons any batch containing it.
    assert sorted(i["id"] for i in items) == ["g1", "g2", "g3"]
    assert len(attempted) > 1, "expected the batch to be bisected"


def test_retry_after_is_bounded(collector: SpotifyDataCollector) -> None:
    """An absurd or missing Retry-After must not stall the run."""
    huge = SpotifyException(429, -1, "slow down", headers={"Retry-After": "99999"})
    assert collector._parse_retry_after(huge, 0) == collector._MAX_RETRY_AFTER

    missing = SpotifyException(429, -1, "slow down", headers={})
    assert collector._parse_retry_after(missing, 2) == 4.0

    junk = SpotifyException(429, -1, "slow down", headers={"Retry-After": "soon"})
    assert collector._parse_retry_after(junk, 1) == 2.0


def test_successful_request_decays_adaptive_delay(collector: SpotifyDataCollector) -> None:
    """The delay walks back to baseline instead of staying throttled."""
    collector._rate_limit_delay = 5.0
    collector._baseline_rate_limit_delay = 1.0

    for _ in range(100):
        collector._handle_successful_request()

    assert collector._rate_limit_delay == pytest.approx(1.0)


def test_total_batch_failure_raises_instead_of_returning_empty(
    collector: SpotifyDataCollector,
) -> None:
    """A wholly failed run must not look like 'nothing to do'.

    Returning no items let the CLI print "Updated rows: 0" and exit 0, so a
    wrong secret was indistinguishable from an already-complete database.
    """

    def api_fn(_batch: list[str]) -> list[Any]:
        raise SpotifyException(401, -1, "invalid client", headers={})

    with pytest.raises(RuntimeError, match="SPOTIFY_CLIENT_ID"):
        collector._fetch_cached("tracks", ["t1", "t2"], 50, api_fn)


def test_partial_batch_failure_still_returns_what_succeeded(
    collector: SpotifyDataCollector,
) -> None:
    """One bad batch must not discard the batches that worked."""
    calls: list[list[str]] = []

    def api_fn(batch: list[str]) -> list[Any]:
        calls.append(list(batch))
        if "boom" in batch:
            raise SpotifyException(500, -1, "server error", headers={})
        return [{"id": i} for i in batch]

    # batch_size 1 gives one batch per id, so exactly one of them fails.
    items = collector._fetch_cached("tracks", ["good1", "boom", "good2"], 1, api_fn)

    assert sorted(i["id"] for i in items) == ["good1", "good2"]
