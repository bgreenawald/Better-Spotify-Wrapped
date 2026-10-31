"""Tests for the trend metrics, the daily and sunburst metrics, and the
populate_* functions that build the schema from the API cache.

None of these had tests. The metrics are checked for values, not just column
names; the populate functions run against a pre-filled temp cache with no
network access.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.api.api import (
    populate_artist_genre_evidence_from_cache,
    populate_artist_genres_from_cache,
    populate_track_albums,
    populate_track_artists,
    populate_track_metadata,
    populate_tracks_from_cached_albums,
)
from src.api.cache import ApiCache
from src.metrics.metrics import get_genre_sunburst_rows, get_playcount_by_day
from src.metrics.trends import get_artist_trends, get_genre_trends, get_track_trends

DDL_PATH = Path(__file__).resolve().parents[1] / "DDL.sql"


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture
def con(tmp_path: Path):
    """Three tracks by two artists, with a two-level genre hierarchy.

    ar1 ("Alpha") is tagged Indie (a child of both Rock and Pop) and Rock
    itself; ar2 ("Beta") is tagged Jazz only.
    """
    c = duckdb.connect(str(tmp_path / "t.db"))
    c.execute(DDL_PATH.read_text(encoding="utf-8"))
    c.execute("INSERT INTO dim_artists VALUES ('ar1', 'Alpha'), ('ar2', 'Beta')")
    c.execute(
        "INSERT INTO dim_tracks (track_id, track_name) "
        "VALUES ('t1', 'One'), ('t2', 'Two'), ('t3', 'Three')"
    )
    c.execute(
        "INSERT INTO bridge_track_artists VALUES "
        "('t1', 'ar1', 'primary'), ('t2', 'ar1', 'primary'), ('t3', 'ar2', 'primary')"
    )
    genres = [(1, "rock", "Rock", 0), (2, "pop", "Pop", 0), (3, "indie", "Indie", 1)]
    genres.append((4, "jazz", "Jazz", 0))
    c.executemany(
        "INSERT INTO dim_genres (genre_id, slug, name, level) VALUES (?, ?, ?, ?)", genres
    )
    c.execute("INSERT INTO genre_hierarchy VALUES (1, 3), (2, 3)")
    c.execute("INSERT INTO artist_genres VALUES ('ar1', 3), ('ar1', 1), ('ar2', 4)")
    yield c
    c.close()


def _plays(rows: list[tuple[str, str]]) -> pd.DataFrame:
    """Plays in the shape get_filtered_plays returns, from (timestamp, track_id)."""
    names = {"t1": ("One", "Alpha", "ar1"), "t2": ("Two", "Alpha", "ar1")}
    names["t3"] = ("Three", "Beta", "ar2")
    return pd.DataFrame(
        {
            "ts": pd.to_datetime([ts for ts, _ in rows]),
            "track_id": [t for _, t in rows],
            "master_metadata_track_name": [names[t][0] for _, t in rows],
            "master_metadata_album_artist_name": [names[t][1] for _, t in rows],
            "artist_id": [names[t][2] for _, t in rows],
            "ms_played": [120_000] * len(rows),
        }
    )


# January: t1 x3, t2 x1, t3 x2. February: t3 x1.
PLAYS = _plays(
    [("2024-01-05 10:00", "t1")] * 3
    + [("2024-01-05 11:00", "t2")]
    + [("2024-01-06 09:00", "t3")] * 2
    + [("2024-02-01 09:00", "t3")]
)


# --------------------------------------------------------------------------
# Trends
# --------------------------------------------------------------------------


def test_genre_trends_values_and_shares(con) -> None:
    out = get_genre_trends(PLAYS, con=con)
    jan = out[out["month"] == "2024-01"].set_index("genre")

    # Alpha's 4 plays count under Indie and Rock; Beta's 2 under Jazz.
    assert jan.loc["Indie", "play_count"] == 4
    assert jan.loc["Rock", "play_count"] == 4
    assert jan.loc["Jazz", "play_count"] == 2
    assert jan["month_plays"].iloc[0] == 10
    assert jan["percentage"].sum() == pytest.approx(100.0, abs=0.05)
    # Indie and Rock tie, so they share rank 1 and Jazz is 2.
    assert jan.loc["Indie", "rank"] == jan.loc["Rock", "rank"] == 1
    assert jan.loc["Jazz", "rank"] == 2
    assert jan.loc["Indie", "top_artists"] == "Alpha (4 plays)"


def test_genre_trends_min_month_plays_drops_thin_months(con) -> None:
    out = get_genre_trends(PLAYS, con=con, min_month_plays=5)
    assert set(out["month"]) == {"2024-01"}


def test_genre_trends_resolves_artists_without_artist_id(con) -> None:
    """Frames lacking artist_id fall back to the primary-artist view."""
    with_ids = get_genre_trends(PLAYS, con=con)
    without = get_genre_trends(PLAYS.drop(columns=["artist_id"]), con=con)
    pd.testing.assert_frame_equal(with_ids, without)


def test_artist_trends_values(con) -> None:
    out = get_artist_trends(PLAYS, con=con)
    jan = out[out["month"] == "2024-01"].set_index("artist")

    assert jan.loc["Alpha", "play_count"] == 4
    assert jan.loc["Alpha", "unique_tracks"] == 2
    assert jan.loc["Alpha", "top_tracks"] == "One (3 plays), Two (1 plays)"
    assert jan.loc["Alpha", "rank"] == 1
    assert jan.loc["Beta", "rank"] == 2
    assert jan.loc["Alpha", "percentage"] == pytest.approx(66.67, abs=0.01)
    assert jan.loc["Alpha", "avg_duration_min"] == pytest.approx(2.0)


def test_track_trends_values(con) -> None:
    out = get_track_trends(PLAYS, con=con)
    jan = out[out["month"] == "2024-01"].set_index("track")

    assert jan.loc["One", "play_count"] == 3
    assert jan.loc["One", "track_artist"] == "One - Alpha"
    assert jan.loc["One", "rank"] == 1
    assert jan.loc["Three", "rank"] == 2
    assert jan.loc["Two", "rank"] == 3
    assert jan["percentage"].sum() == pytest.approx(100.0, abs=0.05)


# --------------------------------------------------------------------------
# Daily and sunburst
# --------------------------------------------------------------------------


def test_playcount_by_day_keeps_every_day_and_ties(con) -> None:
    plays = _plays(
        [("2024-03-01 10:00", "t1"), ("2024-03-01 11:00", "t3")]  # a tie at 1 play each
        + [("2024-03-02 10:00", "t2")] * 2
    )
    out = get_playcount_by_day(plays, con=con).set_index("date")

    first = out.loc[pd.Timestamp("2024-03-01")]
    assert first["play_count"] == 2
    # A day whose top song was played once is kept -- the old chart dropped it.
    assert first["top_play_count"] == 1
    assert first["top_songs"] == "One - Alpha, Three - Beta"
    second = out.loc[pd.Timestamp("2024-03-02")]
    assert (second["play_count"], second["top_play_count"]) == (2, 2)


def test_playcount_by_day_caps_long_ties(con) -> None:
    """A quiet day ties every song at one play; name a few, count the rest."""
    plays = _plays([("2024-03-01 10:00", t) for t in ("t1", "t2", "t3")])
    out = get_playcount_by_day(plays, con=con, max_songs=2)
    assert out["top_songs"].iloc[0] == "One - Alpha, Three - Beta and 1 more"


def test_playcount_by_day_empty() -> None:
    out = get_playcount_by_day(PLAYS.iloc[0:0], con=None)
    assert out.empty
    assert list(out.columns) == ["date", "play_count", "top_play_count", "top_songs"]


def test_sunburst_wedges(con) -> None:
    out = get_genre_sunburst_rows(PLAYS, con=con)
    wedges = {(r.parent, r.child): (r.value, r.top_artists) for r in out.itertuples()}

    # Indie has two parents: it appears under each, counted once in each.
    assert wedges[("Rock", "Indie")] == (4, "Alpha (4 plays)")
    assert wedges[("Pop", "Indie")] == (4, "Alpha (4 plays)")
    # A level-0 tag on the artist becomes the parent's "(direct)" wedge.
    assert wedges[("Rock", "Rock (direct)")][0] == 4
    assert wedges[("Jazz", "Jazz (direct)")] == (3, "Beta (3 plays)")


# --------------------------------------------------------------------------
# populate_* from a pre-filled cache (no network)
# --------------------------------------------------------------------------


def _track(tid: str, album: str, artists: list[tuple[str, str]], isrc: str) -> dict:
    return {
        "id": tid,
        "name": f"Song {tid}",
        "duration_ms": 180_000,
        "explicit": False,
        "external_ids": {"isrc": isrc},
        "album": {"id": album, "name": f"Album {album}", "release_date": "2019-05-01"},
        "artists": [{"id": a, "name": n} for a, n in artists],
    }


@pytest.fixture
def cached_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A schema holding two bare tracks, and a cache with their API payloads."""
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "test-id")
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "test-secret")
    db = tmp_path / "m.db"
    cache_dir = tmp_path / "cache"
    with duckdb.connect(str(db)) as c:
        c.execute(DDL_PATH.read_text(encoding="utf-8"))
        c.execute("INSERT INTO dim_tracks (track_id, track_name) VALUES ('t1', 'x'), ('t2', 'y')")
    with ApiCache(cache_dir) as cache:
        cache.put_many(
            "tracks",
            [
                _track("t1", "al1", [("ar1", "Alpha"), ("ar2", "Beta")], "ISRC1"),
                _track("t2", "al1", [("ar1", "Alpha")], "ISRC2"),
            ],
        )
        tracklist = [{"id": t, "name": f"Song {t}", "duration_ms": 1000} for t in ("t1", "t3")]
        cache.put_many("albums", [{"id": "al1", "tracks": {"items": tracklist}}])
        cache.put_many(
            "artists",
            [
                {"id": "ar1", "name": "Alpha", "genres": ["indie", "unknown tag"]},
                {"id": "ar2", "name": "Beta", "genres": []},
            ],
        )
    return db, cache_dir


def _rows(db: Path, sql: str) -> list[tuple]:
    with duckdb.connect(str(db), read_only=True) as c:
        return c.execute(sql).fetchall()


def test_populate_track_metadata_from_cache(cached_db) -> None:
    db, cache_dir = cached_db
    counts = populate_track_metadata(db_path=db, cache_dir=cache_dir)

    assert counts == {"isrc": 2, "duration_ms": 2, "explicit": 2}
    assert _rows(db, "SELECT track_id, track_isrc FROM dim_tracks ORDER BY 1") == [
        ("t1", "ISRC1"),
        ("t2", "ISRC2"),
    ]
    # Idempotent: nothing left to fill.
    assert populate_track_metadata(db_path=db, cache_dir=cache_dir)["isrc"] == 0


def test_populate_track_albums_and_artists_from_cache(cached_db) -> None:
    db, cache_dir = cached_db
    albums = populate_track_albums(db_path=db, cache_dir=cache_dir)
    artists = populate_track_artists(db_path=db, cache_dir=cache_dir)

    assert albums == {"albums_inserted": 1, "tracks_updated": 2}
    assert _rows(db, "SELECT album_id, album_name, release_year FROM dim_albums") == [
        ("al1", "Album al1", 2019)
    ]
    assert artists["artists_inserted"] == 2
    assert _rows(
        db, "SELECT track_id, artist_id, role FROM bridge_track_artists ORDER BY 1, 2"
    ) == [
        ("t1", "ar1", "primary"),
        ("t1", "ar2", "feature"),
        ("t2", "ar1", "primary"),
    ]


def test_populate_tracks_from_cached_albums(cached_db) -> None:
    db, cache_dir = cached_db
    counts = populate_tracks_from_cached_albums(db_path=db, cache_dir=cache_dir)

    assert counts["albums_scanned"] == 1
    assert counts["tracks_inserted"] == 1  # t3 is new; t1 already existed
    assert ("t3",) in _rows(db, "SELECT track_id FROM dim_tracks")


def test_populate_artist_genres_from_cache(cached_db) -> None:
    db, cache_dir = cached_db
    populate_track_artists(db_path=db, cache_dir=cache_dir)
    with duckdb.connect(str(db)) as c:
        c.execute(
            "INSERT INTO dim_genres (genre_id, slug, name, level) VALUES (3, 'indie', 'Indie', 1)"
        )

    evidence = populate_artist_genre_evidence_from_cache(db_path=db, cache_dir=cache_dir)
    links = populate_artist_genres_from_cache(db_path=db, cache_dir=cache_dir)

    assert evidence == {"artists_scanned": 2, "rows_inserted": 2}
    assert links["links_inserted"] == 1
    assert links["unmapped_tags"] == 1
    assert _rows(db, "SELECT artist_id, genre_id FROM artist_genres") == [("ar1", 3)]
