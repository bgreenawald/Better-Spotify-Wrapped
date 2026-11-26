"""Regression tests for the metric queries, the play filter and their helpers.

Each test pins one defect: ISRC spellings splitting a recording, a NULL in an
exclusion list dropping every play, representative names assembled from
different releases, empty results without their columns, and so on.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from dashboard.components.stats import summarize_listening
from src.metrics import metrics, trends
from src.metrics import utils as mutils
from src.metrics.play_filter import build_play_filter, to_datetime
from src.metrics.social import compute_social_regions
from src.preprocessing import get_filtered_plays

DDL_PATH = Path(__file__).resolve().parents[1] / "DDL.sql"


@pytest.fixture(autouse=True)
def _utc_display(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin display time to UTC unless a test sets its own zone."""
    monkeypatch.setenv("DISPLAY_TIMEZONE", "UTC")


@pytest.fixture
def con(tmp_path: Path):
    """The real schema with one recording under three ISRC spellings.

    t1, t2 and t3 are one recording by Alpha (ar1) released three times; t4
    is another song by Beta (ar2). u1 plays t1 twice and t4 once; u2 plays
    t2 and t3 once each.
    """
    c = duckdb.connect(str(tmp_path / "m.db"))
    c.execute(DDL_PATH.read_text(encoding="utf-8"))
    c.execute("INSERT INTO dim_users (user_id, display_name) VALUES ('u1', 'One'), ('u2', 'Two')")
    c.execute("INSERT INTO dim_artists VALUES ('ar1', 'Alpha'), ('ar2', 'Beta')")
    c.execute(
        "INSERT INTO dim_tracks (track_id, track_name, track_isrc, duration_ms) VALUES "
        "('t1', 'Song', 'USCGH0941508', 200000), "
        "('t2', 'Song - Single', 'uscgh0941508', 200000), "
        "('t3', 'Song', ' US-CGH-09-41508 ', 200000), "
        "('t4', 'Other', 'GBAAA0000001', 200000)"
    )
    c.execute(
        "INSERT INTO bridge_track_artists VALUES ('t1', 'ar1', 'primary'), "
        "('t2', 'ar1', 'primary'), ('t3', 'ar1', 'primary'), ('t4', 'ar2', 'primary')"
    )
    genres = [(1, "rock", "Rock", 0), (2, "indie", "Indie", 1), (3, "jazz", "Jazz", 0)]
    c.executemany(
        "INSERT INTO dim_genres (genre_id, slug, name, level) VALUES (?, ?, ?, ?)", genres
    )
    c.execute("INSERT INTO genre_hierarchy VALUES (1, 2)")
    # Alpha carries a subgenre and its parent, as link-artist-genres writes them.
    c.execute("INSERT INTO artist_genres VALUES ('ar1', 2), ('ar1', 1), ('ar2', 3)")
    plays = [
        ("u1", "t1", "2024-03-01 10:00:00"),
        ("u1", "t1", "2024-03-02 10:00:00"),
        ("u1", "t4", "2024-03-02 11:00:00"),
        ("u2", "t2", "2024-03-01 12:00:00"),
        ("u2", "t3", "2024-03-03 12:00:00"),
    ]
    for i, (user, track, ts) in enumerate(plays):
        c.execute(
            "INSERT INTO fact_plays (play_id, user_id, track_id, played_at, duration_ms, "
            "reason_start, reason_end, skipped, incognito_mode) "
            "VALUES (?, ?, ?, ?, 200000, 'clickrow', 'trackdone', false, false)",
            [f"p{i}", user, track, ts],
        )
    yield c
    c.close()


def _frame(rows: list[tuple], columns: tuple[str, ...]) -> pd.DataFrame:
    """A plays frame from rows; `ts` is parsed and `ms_played` defaulted."""
    df = pd.DataFrame(rows, columns=list(columns))
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"])
    if "ms_played" not in df.columns:
        df["ms_played"] = 60_000
    return df


def _all_plays(c: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Both users' plays in the shape `get_filtered_plays` returns."""
    return pd.concat(
        [get_filtered_plays(c, user_id=u, exclude_december=False) for u in ("u1", "u2")],
        ignore_index=True,
    )


# --------------------------------------------------------------------------
# M2: one recording key, with ISRC compared without case or hyphens
# --------------------------------------------------------------------------


def test_isrc_spellings_are_one_recording_in_every_metric(con) -> None:
    plays = _all_plays(con)

    tracks = metrics.get_most_played_tracks(plays, con=con).set_index("recording_key")
    assert tracks.loc["USCGH0941508", "play_count"] == 4
    assert len(tracks) == 2

    artists = metrics.get_most_played_artists(plays, con=con).set_index("artist")
    assert artists.loc["Alpha", "unique_tracks"] == 1

    track_trends = trends.get_track_trends(plays, con=con)
    assert sorted(track_trends["play_count"]) == [1, 4]
    assert trends.get_listening_time_by_month(plays, con=con)["unique_tracks"].iloc[0] == 2
    assert trends.get_artist_trends(plays, con=con).set_index("artist").loc[
        "Alpha", "unique_tracks"
    ] == (1)

    daily = metrics.get_playcount_by_day(plays, con=con).set_index("date")
    # t1 (u1) and t2 (u2) on the same day are the same song played twice.
    assert daily.loc[pd.Timestamp("2024-03-01"), "top_play_count"] == 2


def test_social_shares_a_song_played_from_differently_spelled_isrcs(con) -> None:
    out = compute_social_regions(
        con=con, users=["u1", "u2"], start=None, end=None, mode="tracks", exclude_december=False
    )
    assert out["totals"]["u1_u2"] == 1
    assert out["totals"]["u2_only"] == 0
    assert [item["id"] for item in out["regions"]["u1_u2"]] == ["USCGH0941508"]


def test_recording_key_series_matches_the_sql_key(con) -> None:
    plays = _all_plays(con)
    keys = mutils.recording_key_series(plays)
    assert set(keys) == {"USCGH0941508", "GBAAA0000001"}
    # The Wrapped summary counts by the same identity as the rankings.
    stats = summarize_listening(plays)
    assert stats["Unique Tracks"] == "2"
    assert stats["Unique Artists"] == "2"


def test_normalized_isrc_sql() -> None:
    c = duckdb.connect(":memory:")
    sql = mutils.normalized_isrc_sql("x")
    rows = c.execute(
        f"SELECT {sql} FROM (VALUES ('us-cgh-09-41508'), (' USCGH0941508 '), ('  '), (NULL)) t(x)"
    ).fetchall()
    assert rows == [("USCGH0941508",), ("USCGH0941508",), (None,), (None,)]


# --------------------------------------------------------------------------
# M3: identity keys, atomic display names, fallbacks
# --------------------------------------------------------------------------


def test_trends_and_overall_rankings_share_their_keys(con) -> None:
    plays = _all_plays(con)
    track_keys = set(metrics.get_most_played_tracks(plays, con=con)["recording_key"])
    assert set(trends.get_track_trends(plays, con=con)["recording_key"]) == track_keys
    artist_keys = set(metrics.get_most_played_artists(plays, con=con)["artist_key"])
    assert artist_keys == {"id:ar1", "id:ar2"}
    assert set(trends.get_artist_trends(plays, con=con)["artist_key"]) == artist_keys


def test_displayed_title_and_artist_come_from_one_play() -> None:
    """MODE() per column paired one release's title with another's artist.

    Three plays share a track id: "A"/"Y" twice... but the most common title
    alone is "A" and the most common artist alone is "X". No play was "A - X".
    """
    rows = [
        ("2024-01-01", "id1", "A", "Y", "ay"),
        ("2024-01-01", "id1", "A", "Y", "ay"),
        ("2024-01-01", "id1", "A", "X", "ax"),
        ("2024-01-01", "id1", "B", "X", "bx"),
        ("2024-01-01", "id1", "B", "X", "bx"),
    ]
    df = _frame(
        rows,
        (
            "ts",
            "track_id",
            "master_metadata_track_name",
            "master_metadata_album_artist_name",
            "artist_id",
        ),
    )
    c = duckdb.connect(":memory:")
    seen = {(r[2], r[3], r[4]) for r in rows}

    top = metrics.get_most_played_tracks(df, con=c).iloc[0]
    assert (top["track_name"], top["artist"], top["artist_id"]) in seen
    assert top["play_count"] == 5
    trend = trends.get_track_trends(df, con=c).iloc[0]
    assert (trend["track"], trend["artist"]) in {(t, a) for t, a, _ in seen}
    assert trend["track_artist"] == f"{top['track_name']} - {top['artist']}"


def test_title_only_fallback_keeps_artists_apart() -> None:
    """With no ISRC or track id, "Intro" by two artists is two songs."""
    df = _frame(
        [("2024-01-01", "Intro", "Alpha"), ("2024-01-01", "Intro", "Beta")],
        ("ts", "master_metadata_track_name", "master_metadata_album_artist_name"),
    )
    c = duckdb.connect(":memory:")
    out = metrics.get_most_played_tracks(df, con=c)
    assert sorted(out["track_artist"]) == ["Intro - Alpha", "Intro - Beta"]
    assert len(trends.get_track_trends(df, con=c)) == 2
    assert trends.get_listening_time_by_month(df, con=c)["unique_tracks"].iloc[0] == 2
    assert summarize_listening(df)["Unique Tracks"] == "2"


def test_artist_ids_are_trimmed_and_nameless_plays_are_not_one_artist() -> None:
    df = _frame(
        [
            ("2024-01-01", "a", "Alpha", "ar1"),
            ("2024-01-01", "b", "Alpha", " ar1 "),
            ("2024-01-01", "c", None, None),
            ("2024-01-01", "d", None, ""),
        ],
        ("ts", "master_metadata_track_name", "master_metadata_album_artist_name", "artist_id"),
    )
    c = duckdb.connect(":memory:")
    out = metrics.get_most_played_artists(df, con=c)
    assert out[["artist", "artist_id", "play_count", "artist_key"]].values.tolist() == [
        ["Alpha", "ar1", 2, "id:ar1"]
    ]
    assert out["percentage"].iloc[0] == 100.0
    assert list(trends.get_artist_trends(df, con=c)["artist_key"]) == ["id:ar1"]
    assert mutils.artist_key_series(df).tolist()[:2] == ["id:ar1", "id:ar1"]
    assert mutils.artist_key_series(df).isna().tolist() == [False, False, True, True]


def test_renamed_artist_is_one_line_in_artist_trends() -> None:
    df = _frame(
        [
            ("2024-01-01", "a", "Old Name", "ar1"),
            ("2024-02-01", "a", "New Name", "ar1"),
            ("2024-02-02", "a", "New Name", "ar1"),
        ],
        ("ts", "master_metadata_track_name", "master_metadata_album_artist_name", "artist_id"),
    )
    out = trends.get_artist_trends(df, con=duckdb.connect(":memory:"))
    assert set(out["artist"]) == {"New Name"}
    assert out["play_count"].tolist() == [1, 2]


# --------------------------------------------------------------------------
# M4: exclusion lists
# --------------------------------------------------------------------------


@pytest.mark.parametrize("junk", [None, float("nan"), pd.NA, "", "  "])
def test_a_missing_entry_in_an_exclusion_list_does_not_drop_every_play(con, junk) -> None:
    for arg in ("excluded_tracks", "excluded_artists", "excluded_albums", "excluded_genres"):
        df = get_filtered_plays(con, user_id="u1", exclude_december=False, **{arg: [junk]})
        assert len(df) == 3, arg
    df = get_filtered_plays(
        con, user_id="u1", exclude_december=False, excluded_tracks=["other", junk]
    )
    assert df["track_id"].tolist() == ["t1", "t1"]


def test_exclusion_lists_accept_any_iterable(con) -> None:
    empty = (x for x in ())
    assert len(get_filtered_plays(con, user_id="u1", exclude_december=False, excluded_tracks=empty))
    names = (x for x in ["OTHER"])
    df = get_filtered_plays(con, user_id="u1", exclude_december=False, excluded_artists=None)
    assert len(df) == 3
    df = get_filtered_plays(con, user_id="u1", exclude_december=False, excluded_tracks=names)
    assert len(df) == 2
    assert mutils.register_list_param(con, "x", iter(())) == ""
    assert mutils.register_list_param(con, "x", [None, float("nan")]) == ""


def test_a_play_with_no_artist_or_album_survives_a_name_exclusion(con) -> None:
    """NOT IN was unknown for a NULL name, so the play vanished."""
    con.execute("INSERT INTO dim_tracks (track_id, track_name) VALUES ('t9', 'Loose')")
    con.execute(
        "INSERT INTO fact_plays (play_id, user_id, track_id, played_at, duration_ms, "
        "reason_start, reason_end, skipped, incognito_mode) VALUES "
        "('p9', 'u1', 't9', TIMESTAMP '2024-03-05 10:00:00', 1000, 'a', 'b', false, false)"
    )
    df = get_filtered_plays(
        con,
        user_id="u1",
        exclude_december=False,
        excluded_artists=["beta"],
        excluded_albums=["Nothing"],
    )
    assert sorted(df["track_id"]) == ["t1", "t1", "t9"]


def test_genre_exclusions_warn_when_the_genre_tables_are_absent(con, caplog) -> None:
    con.execute("DROP TABLE artist_genres")
    with caplog.at_level(logging.WARNING, logger="src.metrics.play_filter"):
        play_filter = build_play_filter(con, user_ids=["u1"], excluded_genres=["Rock"])
    assert "Genre exclusions ignored" in caplog.text
    assert "excluded_genres" not in play_filter.where


# --------------------------------------------------------------------------
# M5: stable schemas and typed columns
# --------------------------------------------------------------------------


def test_empty_results_carry_the_populated_schema(con) -> None:
    plays = _all_plays(con)
    empty = plays.iloc[0:0]
    pairs = [
        (metrics.get_most_played_tracks, metrics.TRACK_COLUMNS),
        (metrics.get_most_played_artists, metrics.ARTIST_COLUMNS),
        (metrics.get_top_albums, metrics.ALBUM_COLUMNS),
        (metrics.get_top_artist_genres, metrics.GENRE_COLUMNS),
        (metrics.get_genre_sunburst_rows, metrics.SUNBURST_COLUMNS),
        (metrics.get_playcount_by_day, metrics.DAILY_COLUMNS),
        (trends.get_listening_time_by_month, trends.MONTHLY_COLUMNS),
        (trends.get_genre_trends, trends.GENRE_TREND_COLUMNS),
        (trends.get_artist_trends, trends.ARTIST_TREND_COLUMNS),
        (trends.get_track_trends, trends.TRACK_TREND_COLUMNS),
    ]
    for fn, columns in pairs:
        assert list(fn(empty, con=con).columns) == columns, fn.__name__
        if fn is not metrics.get_top_albums:  # no album-sized release in this fixture
            assert list(fn(plays, con=con).columns) == columns, fn.__name__
    assert list(metrics.get_top_albums(plays, con=con).columns) == metrics.ALBUM_COLUMNS


def test_all_null_and_absent_text_columns_bind_as_text() -> None:
    """An all-None column reaches DuckDB untyped and failed in TRIM()."""
    base = _frame(
        [("2024-01-01", "a", "Alpha"), ("2024-01-02", "b", "Beta")],
        ("ts", "master_metadata_track_name", "master_metadata_album_artist_name"),
    )
    c = duckdb.connect(":memory:")
    for df in (
        base,
        base.assign(artist_id=None, track_id=None),
        base.assign(artist_id=float("nan")),
    ):
        assert metrics.get_most_played_tracks(df, con=c)["play_count"].sum() == 2
        assert metrics.get_most_played_artists(df, con=c)["play_count"].sum() == 2
        assert metrics.get_playcount_by_day(df, con=c)["play_count"].sum() == 2
        assert trends.get_listening_time_by_month(df, con=c)["plays"].sum() == 2
        assert trends.get_artist_trends(df, con=c)["play_count"].sum() == 2
        assert trends.get_track_trends(df, con=c)["play_count"].sum() == 2
    assert str(mutils.with_track_id(base)["track_id"].dtype) == "string"


def test_none_and_blank_artist_ids_do_not_duplicate_rows() -> None:
    df = _frame(
        [
            ("2024-01-01", "a", "Alpha", None, ("pop",)),
            ("2024-01-01", "a", "Alpha", "", ("pop",)),
            ("2024-01-01", "b", "Beta", "ar2", ("jazz",)),
            ("2024-01-01", "b", "Beta", " ar2 ", ()),
        ],
        (
            "ts",
            "master_metadata_track_name",
            "master_metadata_album_artist_name",
            "artist_id",
            "artist_genres",
        ),
    )
    c = duckdb.connect(":memory:")
    tracks = metrics.get_most_played_tracks(df, con=c)
    assert tracks[["track_artist", "play_count"]].values.tolist() == [
        ["a - Alpha", 2],
        ["b - Beta", 2],
    ]
    assert tracks.set_index("track_name").loc["b", "artist_genres"] == ("jazz",)
    artists = metrics.get_most_played_artists(df, con=c)
    assert artists[["artist", "play_count"]].values.tolist() == [["Alpha", 2], ["Beta", 2]]


# --------------------------------------------------------------------------
# H4 / M7: genres as the metrics count them
# --------------------------------------------------------------------------


def test_top_genres_do_not_count_a_parent_alongside_its_child(con) -> None:
    plays = _all_plays(con)
    out = metrics.get_top_artist_genres(plays, con=con).set_index("genre")
    assert out["play_count"].to_dict() == {"Indie": 4, "Jazz": 1}
    assert out["percentage"].sum() == pytest.approx(100.0)
    assert out.loc["Indie", "top_artists"] == "Alpha (4 plays)"
    assert out.loc["Jazz", "top_artists"] == "Beta (1 play)"


def test_inactive_genres_are_ignored_everywhere(con) -> None:
    plays = _all_plays(con)
    con.execute("UPDATE dim_genres SET active = FALSE WHERE name = 'Indie'")
    # With the subgenre gone, the artist's parent tag is what counts.
    out = metrics.get_top_artist_genres(plays, con=con)
    assert dict(zip(out["genre"], out["play_count"], strict=True)) == {"Rock": 4, "Jazz": 1}

    # An inactive genre excludes nothing, by its own name or as a child.
    kept = get_filtered_plays(con, user_id="u1", exclude_december=False, excluded_genres=["Indie"])
    assert len(kept) == 3
    con.execute("UPDATE dim_genres SET active = TRUE WHERE name = 'Indie'")
    con.execute("UPDATE dim_genres SET active = FALSE WHERE name = 'Rock'")
    kept = get_filtered_plays(con, user_id="u1", exclude_december=False, excluded_genres=["Rock"])
    assert len(kept) == 3


def test_genre_exclusion_reaches_children_of_the_named_genre(con) -> None:
    con.execute("DELETE FROM artist_genres WHERE artist_id = 'ar1' AND genre_id = 1")
    kept = get_filtered_plays(con, user_id="u1", exclude_december=False, excluded_genres=["rock"])
    assert kept["track_id"].tolist() == ["t4"]


# --------------------------------------------------------------------------
# M8: date bounds and temp views
# --------------------------------------------------------------------------


def test_date_bounds_are_plain_predicates_on_the_stored_column(con, monkeypatch) -> None:
    monkeypatch.setenv("DISPLAY_TIMEZONE", "America/New_York")
    play_filter = build_play_filter(
        con, user_ids=["u1"], start_date="2024-03-02", end_date="2024-03-02", exclude_december=False
    )
    assert "p.played_at >= ?" in play_filter.where
    assert "p.played_at <= ?" in play_filter.where
    # Local midnight in New York (UTC-5 in early March) as naive UTC.
    assert play_filter.params[1] == pd.Timestamp("2024-03-02 05:00:00").to_pydatetime()
    assert play_filter.params[2] == pd.Timestamp("2024-03-03 04:59:59.999999").to_pydatetime()


def test_local_bounds_select_the_local_day(con, monkeypatch) -> None:
    monkeypatch.setenv("DISPLAY_TIMEZONE", "America/New_York")
    con.execute(
        "INSERT INTO fact_plays (play_id, user_id, track_id, played_at, duration_ms, "
        "reason_start, reason_end, skipped, incognito_mode) VALUES "
        "('late', 'u1', 't4', TIMESTAMP '2024-03-03 03:30:00', 1000, 'a', 'b', false, false)"
    )
    df = get_filtered_plays(con, user_id="u1", start_date="2024-03-02", end_date="2024-03-02")
    # 10:00 and 11:00 UTC on the 2nd, plus 03:30 UTC on the 3rd (22:30 local on the 2nd).
    assert len(df) == 3
    assert set(df["ts"].dt.date.astype(str)) == {"2024-03-02"}


def test_a_tz_aware_bound_is_an_instant(con, monkeypatch) -> None:
    """It used to bind as TIMESTAMPTZ and be read in the session's zone."""
    monkeypatch.setenv("DISPLAY_TIMEZONE", "America/New_York")
    start = pd.Timestamp("2024-03-02 10:30:00", tz="UTC")
    end = pd.Timestamp("2024-03-02 20:00:00+09:00")  # 11:00 UTC
    df = get_filtered_plays(con, user_id="u1", start_date=start, end_date=end)
    assert df["track_id"].tolist() == ["t4"]
    assert mutils.local_bound_to_utc(end) == pd.Timestamp("2024-03-02 11:00:00")


def test_local_bound_to_utc_at_dst_changes() -> None:
    zone = "America/New_York"
    # 02:30 on 2024-03-10 does not exist; 01:30 on 2024-11-03 happens twice.
    assert mutils.local_bound_to_utc("2024-03-10 02:30", tz=zone) == pd.Timestamp(
        "2024-03-10 07:00"
    )
    assert mutils.local_bound_to_utc("2024-11-03 01:30", tz=zone) == pd.Timestamp(
        "2024-11-03 05:30"
    )
    assert mutils.local_bound_to_utc("2024-11-03 01:30", tz=zone, end=True) == pd.Timestamp(
        "2024-11-03 06:30"
    )
    assert mutils.local_bound_to_utc("2024-06-01", tz="UTC") == pd.Timestamp("2024-06-01")


def test_an_invalid_date_bound_is_an_error_not_no_bound(con) -> None:
    with pytest.raises(ValueError, match="Not a valid date"):
        get_filtered_plays(con, user_id="u1", start_date="not-a-date")
    with pytest.raises(ValueError, match="Not a valid date"):
        build_play_filter(con, user_ids=["u1"], end_date="2024-13-45")
    assert to_datetime(None) is None
    assert to_datetime("") is None
    assert to_datetime(pd.NaT) is None


def _registered_views(c: duckdb.DuckDBPyConnection) -> set[str]:
    return {
        r[0] for r in c.execute("SELECT view_name FROM duckdb_views() WHERE temporary").fetchall()
    }


def test_metrics_leave_no_temp_views_registered(con) -> None:
    before = _registered_views(con)
    plays = get_filtered_plays(
        con,
        user_id="u1",
        exclude_december=False,
        excluded_tracks=["x"],
        excluded_artists=["x"],
        excluded_albums=["x"],
        excluded_genres=["x"],
    )
    for fn in (
        metrics.get_most_played_tracks,
        metrics.get_most_played_artists,
        metrics.get_top_albums,
        metrics.get_top_artist_genres,
        metrics.get_genre_sunburst_rows,
        metrics.get_playcount_by_day,
        trends.get_listening_time_by_month,
        trends.get_genre_trends,
        trends.get_artist_trends,
        trends.get_track_trends,
    ):
        fn(plays, con=con)
    assert _registered_views(con) == before


def test_temp_views_unregisters_on_error() -> None:
    c = duckdb.connect(":memory:")
    with pytest.raises(RuntimeError), mutils.temp_views(c) as register:
        register("tmp_probe", pd.DataFrame({"a": [1]}))
        assert c.execute("SELECT COUNT(*) FROM tmp_probe").fetchall() == [(1,)]
        raise RuntimeError
    with pytest.raises(duckdb.CatalogException):
        c.execute("SELECT * FROM tmp_probe")


# --------------------------------------------------------------------------
# M9: missing metadata
# --------------------------------------------------------------------------


def test_a_missing_title_or_artist_does_not_null_the_label() -> None:
    df = _frame(
        [
            ("2024-01-01", "x1", "Solo", None),
            ("2024-01-01", "x1", "Solo", None),
            ("2024-01-02", "x2", None, "Alpha"),
        ],
        ("ts", "track_id", "master_metadata_track_name", "master_metadata_album_artist_name"),
    )
    c = duckdb.connect(":memory:")
    assert metrics.get_most_played_tracks(df, con=c)["track_artist"].tolist() == ["Solo", "Alpha"]
    assert trends.get_track_trends(df, con=c)["track_artist"].tolist() == ["Solo", "Alpha"]
    assert metrics.get_playcount_by_day(df, con=c)["top_songs"].tolist() == ["Solo", "Alpha"]


def test_untitled_tracks_do_not_take_a_top_tracks_slot() -> None:
    """ROW_NUMBER ranked the NULL title into rn <= 2, then it was filtered out."""
    rows = [("2024-01-01", "n", None, "Alpha", "ar1")] * 5
    rows += [("2024-01-01", "a", "A", "Alpha", "ar1")] * 2
    rows += [("2024-01-01", "b", "B", "Alpha", "ar1")]
    df = _frame(
        rows,
        (
            "ts",
            "track_id",
            "master_metadata_track_name",
            "master_metadata_album_artist_name",
            "artist_id",
        ),
    )
    out = trends.get_artist_trends(df, con=duckdb.connect(":memory:")).iloc[0]
    assert out["top_tracks"] == "A (2 plays), B (1 play)"
    assert out["play_count"] == 8


@pytest.mark.parametrize("max_songs", [0, -3])
def test_playcount_by_day_names_at_least_one_song(max_songs: int) -> None:
    df = _frame(
        [("2024-01-01", "a", "Alpha"), ("2024-01-01", "b", "Beta")],
        ("ts", "master_metadata_track_name", "master_metadata_album_artist_name"),
    )
    out = metrics.get_playcount_by_day(df, con=duckdb.connect(":memory:"), max_songs=max_songs)
    assert out["top_songs"].iloc[0] == "a - Alpha and 1 more"


def test_filter_songs_is_gone() -> None:
    import src.preprocessing as preprocessing

    assert not hasattr(preprocessing, "filter_songs")


# --------------------------------------------------------------------------
# L3 / L5: small helpers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("spotify:track:abc", "abc"),
        ("https://open.spotify.com/track/abc?si=1", "abc"),
        ("https://open.spotify.com/intl-en/track/abc", "abc"),
        ("https://open.spotify.com/intl-pt-BR/track/abc#x", "abc"),
        ("spotify:episode:abc", None),
        ("https://open.spotify.com/album/abc", None),
        (None, None),
    ],
)
def test_extract_track_id(uri, expected) -> None:
    assert mutils.extract_track_id(uri) == expected


def test_top_names_sql_uses_the_singular() -> None:
    c = duckdb.connect(":memory:")
    agg = mutils.top_names_sql("name", "plays", "rn")
    row = c.execute(
        f"SELECT {agg} FROM (VALUES ('A', 2, 1), ('B', 1, 2)) t(name, plays, rn)"
    ).fetchone()
    assert row == ("A (2 plays), B (1 play)",)


def test_sunburst_without_a_connection_raises_like_the_other_metrics(con) -> None:
    plays = _all_plays(con)
    with pytest.raises(ValueError, match="connection or db_path"):
        metrics.get_genre_sunburst_rows(plays)
    with pytest.raises(ValueError, match="connection or db_path"):
        metrics.get_top_artist_genres(plays)


def test_duck_connection_opens_files_read_only(tmp_path: Path) -> None:
    db = tmp_path / "ro.db"
    duckdb.connect(str(db)).close()
    with mutils.duck_connection(db_path=db) as c, pytest.raises(duckdb.Error):
        c.execute("CREATE TABLE t (a INT)")
    with mutils.duck_connection(db_path=":memory:") as c:
        c.execute("CREATE TABLE t (a INT)")


@pytest.mark.parametrize(
    "zone", ["x'; DROP TABLE fact_plays; --", "UTC; SELECT 1", "America/New York", "", "../UTC", 5]
)
def test_quote_tz_rejects_anything_but_a_plain_zone_name(zone) -> None:
    with pytest.raises(ValueError, match="Invalid DISPLAY_TIMEZONE"):
        mutils._quote_tz(zone)


@pytest.mark.parametrize("zone", ["UTC", "America/New_York", "Etc/GMT+5", "America/Port-au-Prince"])
def test_quote_tz_accepts_iana_names(zone: str) -> None:
    assert mutils._quote_tz(zone) == zone
