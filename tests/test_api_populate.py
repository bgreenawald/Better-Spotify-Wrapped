"""Tests for the populate / fetch-cache steps against a temp database and cache.

No network and no real sleeping: where a step needs the API it gets a fake
client, and where it must not need it the client factory fails the test.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest
from click.testing import CliRunner
from spotipy.exceptions import SpotifyException

import src.api.api as api
from src.api.api import (
    SpotifyDataCollector,
    SpotifyFetchError,
    fetch_album_cache,
    fetch_artist_cache,
    populate_artist_genre_evidence_from_cache,
    populate_track_albums,
    populate_track_artists,
    populate_track_metadata,
    populate_tracks_from_cached_albums,
)
from src.api.cache import ApiCache
from src.cli import main as cli_main

DDL_PATH = Path(__file__).resolve().parents[1] / "DDL.sql"


class FakeClient:
    """A Spotify client that knows a fixed set of tracks/artists/albums."""

    def __init__(self, known: dict[str, dict[str, Any]], failing: set[str] | None = None) -> None:
        self.known = known
        self.failing = failing or set()
        self.requests: list[tuple[str, list[str]]] = []

    def _get(self, kind: str, batch: list[str]) -> dict[str, Any]:
        self.requests.append((kind, list(batch)))
        if self.failing & set(batch):
            raise SpotifyException(500, -1, "server error", headers={})
        return {kind: [self.known.get(i) for i in batch]}

    def tracks(self, batch: list[str]) -> dict[str, Any]:
        return self._get("tracks", batch)

    def artists(self, batch: list[str]) -> dict[str, Any]:
        return self._get("artists", batch)

    def albums(self, batch: list[str]) -> dict[str, Any]:
        return self._get("albums", batch)

    def requested(self, kind: str) -> list[str]:
        return [i for k, batch in self.requests if k == kind for i in batch]


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """No credentials, no client, no sleeping unless a test opts in."""
    monkeypatch.delenv("SPOTIFY_CLIENT_ID", raising=False)
    monkeypatch.delenv("SPOTIFY_CLIENT_SECRET", raising=False)
    monkeypatch.setenv("SPOTIFY_API_RATE_DELAY", "0")
    monkeypatch.setattr(api, "sleep", lambda _s: None)


@pytest.fixture
def use_client(monkeypatch: pytest.MonkeyPatch):
    def install(client: FakeClient) -> FakeClient:
        monkeypatch.setattr(SpotifyDataCollector, "_build_client", lambda _self: client)
        return client

    return install


@pytest.fixture
def no_api(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_self: SpotifyDataCollector) -> Any:
        raise AssertionError("this step must not need the Spotify API")

    monkeypatch.setattr(SpotifyDataCollector, "_build_client", fail)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "m.db"
    with duckdb.connect(str(path)) as c:
        c.execute(DDL_PATH.read_text(encoding="utf-8"))
    return path


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    return tmp_path / "cache"


def _sql(db: Path, sql: str) -> list[tuple]:
    with duckdb.connect(str(db), read_only=True) as c:
        return c.execute(sql).fetchall()


def _exec(db: Path, sql: str) -> None:
    with duckdb.connect(str(db)) as c:
        c.execute(sql)


def _play(db: Path, *track_ids: str) -> None:
    """Give each (already inserted) track one play; enrichment targets played tracks."""
    with duckdb.connect(str(db)) as c:
        c.execute("INSERT INTO dim_users (user_id) VALUES ('u1') ON CONFLICT DO NOTHING")
        for tid in track_ids:
            c.execute(
                "INSERT INTO fact_plays (play_id, user_id, track_id, played_at) "
                "VALUES (?, 'u1', ?, TIMESTAMP '2024-01-01 10:00:00')",
                [f"p-{tid}", tid],
            )


def _track(tid: str, album: str = "al1", artist: str = "ar1") -> dict[str, Any]:
    return {
        "id": tid,
        "name": f"Song {tid}",
        "duration_ms": 1000,
        "explicit": False,
        "external_ids": {"isrc": f"ISRC-{tid}"},
        "album": {"id": album, "name": f"Album {album}", "release_date": "2020-01-01"},
        "artists": [{"id": artist, "name": f"Artist {artist}"}],
    }


# -- tag_evidence --------------------------------------------------------------


def test_genre_evidence_strips_and_dedups_tags(db: Path, cache_dir: Path) -> None:
    """Duplicate tags (exact, or equal once stripped) used to violate the primary key."""
    with ApiCache(cache_dir) as cache:
        cache.put_many(
            "artists",
            [
                {"id": "ar1", "genres": ["indie", "indie", " indie ", "rock ", "", None, "  "]},
                {"id": "ar2", "genres": ["indie"]},
            ],
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # e.g. pandas' utcnow() deprecation
        counts = populate_artist_genre_evidence_from_cache(db_path=db, cache_dir=cache_dir)

    assert counts == {"artists_scanned": 2, "rows_inserted": 3}
    assert _sql(db, "SELECT entity_key, tag_raw FROM tag_evidence ORDER BY 1, 2") == [
        ("ar1", "indie"),
        ("ar1", "rock"),
        ("ar2", "indie"),
    ]
    age = _sql(
        db, "SELECT max(abs(epoch(now()::TIMESTAMP) - epoch(observed_at))) FROM tag_evidence"
    )
    # observed_at is naive UTC; allow for the session zone being up to 14h off UTC.
    assert age[0][0] < 15 * 3600
    again = populate_artist_genre_evidence_from_cache(db_path=db, cache_dir=cache_dir)
    assert again == {"artists_scanned": 2, "rows_inserted": 0}


# -- populate_track_artists ----------------------------------------------------


@pytest.mark.usefixtures("no_api")
def test_album_sibling_artists_come_from_the_album_cache(db: Path, cache_dir: Path) -> None:
    """Unplayed album siblings are in no track cache; their album names their artists."""
    _exec(
        db,
        "INSERT INTO dim_albums (album_id, album_name) VALUES ('al1', 'A');"
        "INSERT INTO dim_tracks (track_id, track_name, album_id) VALUES "
        "('t1', 'played', 'al1'), ('t2', 'sibling', 'al1'), ('t3', 'sibling', 'al1')",
    )
    with ApiCache(cache_dir) as cache:
        cache.put_many("tracks", [_track("t1")])
        tracklist = [
            {"id": "t1", "artists": [{"id": "ar1", "name": "Artist ar1"}]},
            {"id": "t2", "artists": [{"id": "ar1", "name": "Artist ar1"}]},
            {
                "id": "t3",
                "artists": [{"id": "ar1", "name": "Artist ar1"}, {"id": "ar9", "name": "Guest"}],
            },
        ]
        cache.put_many("albums", [{"id": "al1", "tracks": {"items": tracklist}}])

    counts = populate_track_artists(db_path=db, cache_dir=cache_dir)

    assert counts == {"artists_inserted": 2, "bridges_inserted": 4, "tracks_from_album_cache": 2}
    assert _sql(db, "SELECT track_id, artist_id, role FROM bridge_track_artists ORDER BY 1, 3") == [
        ("t1", "ar1", "primary"),
        ("t2", "ar1", "primary"),
        ("t3", "ar9", "feature"),
        ("t3", "ar1", "primary"),
    ]


def test_tracks_in_neither_cache_still_use_the_api(db: Path, cache_dir: Path, use_client) -> None:
    _exec(
        db,
        "INSERT INTO dim_albums (album_id, album_name) VALUES ('al1', 'A');"
        "INSERT INTO dim_tracks (track_id, track_name, album_id) VALUES "
        "('t2', 'sibling', 'al1'), ('t5', 'lone', NULL)",
    )
    with ApiCache(cache_dir) as cache:
        tracklist = [{"id": "t2", "artists": [{"id": "ar1", "name": "A"}]}]
        cache.put_many("albums", [{"id": "al1", "tracks": {"items": tracklist}}])
    client = use_client(FakeClient({"t5": _track("t5", artist="ar5")}))

    counts = populate_track_artists(db_path=db, cache_dir=cache_dir)

    assert client.requested("tracks") == ["t5"]  # t2 was never asked for
    assert counts["bridges_inserted"] == 2
    assert counts["tracks_from_album_cache"] == 1


class _FailingConn:
    """A DuckDB connection that fails on statements containing a marker."""

    def __init__(self, conn: duckdb.DuckDBPyConnection, marker: str) -> None:
        self._conn = conn
        self._marker = marker

    def execute(self, sql: str, *args: Any) -> Any:
        if self._marker in sql:
            raise duckdb.Error(f"injected failure on {self._marker}")
        return self._conn.execute(sql, *args)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def _index_names(db: Path) -> set[str]:
    return {
        r[0]
        for r in _sql(
            db, "SELECT index_name FROM duckdb_indexes() WHERE table_name = 'bridge_track_artists'"
        )
    }


@pytest.mark.parametrize(
    "marker",
    [
        "DROP INDEX IF EXISTS idx_bridge_artist_role",  # the second drop
        "INSERT INTO bridge_track_artists",
        "CREATE INDEX IF NOT EXISTS idx_bridge_artist_role",
    ],
)
@pytest.mark.usefixtures("no_api")
def test_track_artists_is_atomic_and_keeps_its_indexes(
    db: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch, marker: str
) -> None:
    """A failure mid-write leaves no orphan artists and both bridge indexes in place."""
    _exec(db, "INSERT INTO dim_tracks (track_id, track_name) VALUES ('t1', 'x')")
    with ApiCache(cache_dir) as cache:
        cache.put_many("tracks", [_track("t1")])
    indexes_before = _index_names(db)
    assert {"idx_bridge_track_role", "idx_bridge_artist_role"} <= indexes_before

    real_connect = duckdb.connect
    fake = SimpleNamespace(
        connect=lambda *a, **k: _FailingConn(real_connect(*a, **k), marker),
        DuckDBPyConnection=duckdb.DuckDBPyConnection,
    )
    monkeypatch.setattr(api, "duckdb", fake)
    with pytest.raises(duckdb.Error, match="injected failure"):
        populate_track_artists(db_path=db, cache_dir=cache_dir)
    monkeypatch.undo()

    assert _sql(db, "SELECT count(*) FROM dim_artists") == [(0,)]
    assert _sql(db, "SELECT count(*) FROM bridge_track_artists") == [(0,)]
    assert _index_names(db) == indexes_before
    # And the step still works afterwards.
    monkeypatch.setenv("SPOTIFY_API_RATE_DELAY", "0")
    assert populate_track_artists(db_path=db, cache_dir=cache_dir)["bridges_inserted"] == 1
    assert _index_names(db) == indexes_before


# -- cache-only runs and partial failures ---------------------------------------


@pytest.mark.usefixtures("no_api")
def test_cache_only_populate_needs_no_credentials(db: Path, cache_dir: Path) -> None:
    _exec(db, "INSERT INTO dim_tracks (track_id, track_name) VALUES ('t1', 'x')")
    _play(db, "t1")
    with ApiCache(cache_dir) as cache:
        cache.put_many("tracks", [_track("t1")])

    assert populate_track_metadata(db_path=db, cache_dir=cache_dir)["isrc"] == 1
    assert populate_track_albums(db_path=db, cache_dir=cache_dir)["tracks_updated"] == 1
    assert populate_track_artists(db_path=db, cache_dir=cache_dir)["bridges_inserted"] == 1


def test_track_metadata_skips_unplayed_tracks(db: Path, cache_dir: Path, use_client) -> None:
    """Album siblings from `ingest-tracks-from-albums` have no plays; /tracks is not asked."""
    _exec(db, "INSERT INTO dim_tracks (track_id, track_name) VALUES ('t1', 'x'), ('t2', 'y')")
    _play(db, "t1")
    client = use_client(FakeClient({"t1": _track("t1"), "t2": _track("t2")}))

    assert populate_track_metadata(db_path=db, cache_dir=cache_dir)["isrc"] == 1
    assert client.requested("tracks") == ["t1"]
    assert _sql(db, "SELECT track_isrc FROM dim_tracks WHERE track_id = 't2'") == [(None,)]


def test_partial_failure_applies_what_it_has_then_raises(
    db: Path, cache_dir: Path, use_client
) -> None:
    """A run that could not fetch everything must not print counts and exit 0."""
    _exec(
        db,
        "INSERT INTO dim_tracks (track_id, track_name) VALUES ('t1', 'x'), ('t2', 'y'), ('t3', 'z')",
    )
    _play(db, "t1", "t2", "t3")
    with ApiCache(cache_dir) as cache:
        cache.put_many("tracks", [_track("t1")])
    use_client(FakeClient({"t2": _track("t2"), "t3": _track("t3")}, failing={"t3"}))
    # One id per request, so t2 succeeds and t3 fails.
    orig = SpotifyDataCollector._TRACK_BATCH_SIZE
    SpotifyDataCollector._TRACK_BATCH_SIZE = 1
    try:
        with pytest.raises(SpotifyFetchError) as exc:
            populate_track_metadata(db_path=db, cache_dir=cache_dir)
    finally:
        SpotifyDataCollector._TRACK_BATCH_SIZE = orig

    assert exc.value.failed_ids == {"tracks": ["t3"]}
    assert exc.value.counts == {"isrc": 2, "duration_ms": 2, "explicit": 2}
    assert _sql(db, "SELECT track_id, track_isrc FROM dim_tracks ORDER BY 1") == [
        ("t1", "ISRC-t1"),
        ("t2", "ISRC-t2"),
        ("t3", None),
    ]
    with ApiCache(cache_dir) as cache:
        assert cache.dead_ids("tracks") == set()


def test_missing_credentials_fail_the_step_but_apply_the_cache(db: Path, cache_dir: Path) -> None:
    _exec(db, "INSERT INTO dim_tracks (track_id, track_name) VALUES ('t1', 'x'), ('t2', 'y')")
    _play(db, "t1", "t2")
    with ApiCache(cache_dir) as cache:
        cache.put_many("tracks", [_track("t1")])

    with pytest.raises(SpotifyFetchError, match="SPOTIFY_CLIENT_ID"):
        populate_track_metadata(db_path=db, cache_dir=cache_dir)
    assert _sql(db, "SELECT track_isrc FROM dim_tracks WHERE track_id = 't1'") == [("ISRC-t1",)]


def test_cli_exits_non_zero_on_partial_failure(db: Path, cache_dir: Path, use_client) -> None:
    _exec(db, "INSERT INTO dim_tracks (track_id, track_name) VALUES ('t1', 'x'), ('t2', 'y')")
    _play(db, "t1", "t2")
    with ApiCache(cache_dir) as cache:
        cache.put_many("tracks", [_track("t1")])
    use_client(FakeClient({}, failing={"t2"}))

    result = CliRunner().invoke(
        cli_main, ["ingest-track-metadata", "--db", str(db), "--cache-dir", str(cache_dir)]
    )

    # A clean one-line click error (exit 1), not a traceback.
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Error: " in result.output
    assert "Traceback" not in result.output
    assert _sql(db, "SELECT track_isrc FROM dim_tracks WHERE track_id = 't1'") == [("ISRC-t1",)]


def test_cli_reports_missing_credentials_cleanly(db: Path, cache_dir: Path) -> None:
    _exec(db, "INSERT INTO dim_tracks (track_id, track_name) VALUES ('t1', 'x')")
    _play(db, "t1")

    result = CliRunner().invoke(
        cli_main, ["ingest-track-metadata", "--db", str(db), "--cache-dir", str(cache_dir)]
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "SPOTIFY_CLIENT_ID" in result.output


@pytest.mark.usefixtures("no_api")
def test_cli_prints_the_new_counts(db: Path, cache_dir: Path) -> None:
    with ApiCache(cache_dir) as cache:
        cache.put_many("albums", [{"id": "al1", "tracks": {"items": [], "total": 60}}])

    result = CliRunner().invoke(
        cli_main, ["ingest-tracks-from-albums", "--db", str(db), "--cache-dir", str(cache_dir)]
    )

    assert result.exit_code == 0, result.output
    assert "Albums truncated: 1" in result.output


# -- chunking -------------------------------------------------------------------


def test_populate_steps_fetch_in_bounded_chunks(
    db: Path, cache_dir: Path, use_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Track payloads are resolved a chunk at a time, not all at once."""
    ids = [f"t{n}" for n in range(7)]
    values = ", ".join(f"('{i}', 'x')" for i in ids)
    _exec(db, f"INSERT INTO dim_tracks (track_id, track_name) VALUES {values}")
    _play(db, *ids)
    use_client(FakeClient({i: _track(i) for i in ids}))
    monkeypatch.setattr(api, "_TRACK_CHUNK", 3)
    sizes: list[int] = []
    real = SpotifyDataCollector.fetch_tracks

    def recording(self: SpotifyDataCollector, track_ids: list[str]) -> list[dict[str, Any]]:
        sizes.append(len(track_ids))
        return real(self, track_ids)

    monkeypatch.setattr(SpotifyDataCollector, "fetch_tracks", recording)

    assert populate_track_metadata(db_path=db, cache_dir=cache_dir)["isrc"] == 7
    assert populate_track_albums(db_path=db, cache_dir=cache_dir)["tracks_updated"] == 7
    assert sizes == [3, 3, 1, 3, 3, 1]
    assert populate_track_artists(db_path=db, cache_dir=cache_dir)["bridges_inserted"] == 7


# -- fetch-*-cache --------------------------------------------------------------


def test_fetch_artist_cache_limit_counts_artists_still_to_fetch(
    db: Path, cache_dir: Path, use_client
) -> None:
    """`--limit` used to slice before removing cached/dead IDs, so it re-picked the same prefix."""
    values = ", ".join(f"('a{n}', 'n')" for n in (5, 3, 1, 4, 2))
    _exec(db, f"INSERT INTO dim_artists (artist_id, artist_name) VALUES {values}")
    with ApiCache(cache_dir) as cache:
        cache.put_many("artists", [{"id": "a1"}, {"id": "a2"}])
        cache.mark_dead("artists", ["a3"])
    client = use_client(FakeClient({f"a{n}": {"id": f"a{n}"} for n in range(1, 6)}))

    counts = fetch_artist_cache(db_path=db, cache_dir=cache_dir, limit=1)

    assert client.requested("artists") == ["a4"]  # first uncached id, in id order
    assert counts == {"artists_in_db": 5, "already_cached": 2, "unresolvable": 1, "fetched": 1}
    assert fetch_artist_cache(db_path=db, cache_dir=cache_dir, limit=1)["fetched"] == 1
    assert client.requested("artists") == ["a4", "a5"]
    # Everything is cached or dead now: no API, no credentials needed.
    assert fetch_artist_cache(db_path=db, cache_dir=cache_dir)["fetched"] == 0
    assert client.requested("artists") == ["a4", "a5"]


def test_fetch_artist_cache_reports_partial_failure(db: Path, cache_dir: Path, use_client) -> None:
    _exec(db, "INSERT INTO dim_artists (artist_id, artist_name) VALUES ('a1', 'n'), ('a2', 'n')")
    use_client(FakeClient({"a1": {"id": "a1"}}, failing={"a2"}))
    orig = SpotifyDataCollector._ARTIST_BATCH_SIZE
    SpotifyDataCollector._ARTIST_BATCH_SIZE = 1
    try:
        with pytest.raises(SpotifyFetchError) as exc:
            fetch_artist_cache(db_path=db, cache_dir=cache_dir)
    finally:
        SpotifyDataCollector._ARTIST_BATCH_SIZE = orig
    assert exc.value.failed_ids == {"artists": ["a2"]}
    assert exc.value.counts is not None and exc.value.counts["fetched"] == 1
    with ApiCache(cache_dir) as cache:
        assert cache.ids("artists") == {"a1"}


def test_fetch_album_cache_limit_and_order(db: Path, cache_dir: Path, use_client) -> None:
    values = ", ".join(f"('al{n}', 'n')" for n in (3, 1, 2))
    _exec(db, f"INSERT INTO dim_albums (album_id, album_name) VALUES {values}")
    with ApiCache(cache_dir) as cache:
        cache.put_many("albums", [{"id": "al1", "tracks": {"items": [], "next": None}}])
    known = {f"al{n}": {"id": f"al{n}", "tracks": {"items": [], "next": None}} for n in (2, 3)}
    client = use_client(FakeClient(known))

    counts = fetch_album_cache(db_path=db, cache_dir=cache_dir, limit=1)

    assert client.requested("albums") == ["al2"]
    assert counts["fetched"] == 1 and counts["already_cached"] == 1


# -- tracks from cached albums ----------------------------------------------------


@pytest.mark.usefixtures("no_api")
def test_truncated_cached_albums_are_reported(db: Path, cache_dir: Path) -> None:
    """A tracklist cached with only its first page is counted, not silently accepted."""
    with ApiCache(cache_dir) as cache:
        cache.put_many(
            "albums",
            [
                {"id": "al1", "tracks": {"items": [{"id": "t1", "name": "a"}], "next": None}},
                {
                    "id": "al2",
                    "total_tracks": 60,
                    "tracks": {"items": [{"id": "t2", "name": "b"}], "next": "https://more"},
                },
            ],
        )

    counts = populate_tracks_from_cached_albums(db_path=db, cache_dir=cache_dir)

    assert counts == {
        "albums_scanned": 2,
        "tracks_inserted": 2,
        "tracks_updated": 0,
        "albums_truncated": 1,
    }
