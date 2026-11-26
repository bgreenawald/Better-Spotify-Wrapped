"""Tests for the Wrapped tab's callbacks (dashboard/callbacks/wrapped.py)."""

from __future__ import annotations

import json
import shutil
from io import StringIO
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from dash import Dash
from dash.exceptions import PreventUpdate

from dashboard.callbacks import wrapped
from dashboard.callbacks.cache import (
    GENRE_SUNBURST_CACHE,
    TOP_ALBUMS_CACHE,
    clear_all_caches,
)
from scripts.make_demo_db import build

NO_BOUNDS = pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns]"), "user_id": pd.Series(dtype=str)})

# A name that is markup if anything ever parses it as HTML.
MARKUP = '<img src=x onerror="alert(1)"> & <3'


@pytest.fixture(scope="module")
def demo_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One synthetic year of listening for a few invented users."""
    path = tmp_path_factory.mktemp("wrapped") / "demo.db"
    build(path, years=1)
    return path


@pytest.fixture
def demo_db(demo_db_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MUSIC_DB", str(demo_db_path))
    clear_all_caches()
    return demo_db_path


@pytest.fixture
def user_year(demo_db: Path) -> tuple[str, int]:
    """A user, and the year in which they have the most plays."""
    con = duckdb.connect(str(demo_db), read_only=True)
    try:
        return con.execute(
            "SELECT user_id, CAST(EXTRACT(year FROM played_at) AS INTEGER) AS yr "
            "FROM fact_plays GROUP BY 1, 2 ORDER BY COUNT(*) DESC, 1 LIMIT 1"
        ).fetchone()
    finally:
        con.close()


@pytest.fixture
def app() -> Dash:
    app = Dash(__name__)
    wrapped.register(app, NO_BOUNDS)
    return app


def _fn(app: Dash, name: str):
    for cb in app.callback_map.values():
        fn = getattr(cb.get("callback"), "__wrapped__", None)
        if fn is not None and fn.__name__ == name:
            return fn
    raise LookupError(name)


def _store(app: Dash, user, year, tab="wrapped", current=None, **overrides):
    """Call `update_tab_1_data` with the layout's defaults for everything else."""
    args = {
        "exclude_december": False,
        "remove_incognito": False,
        "excluded_tracks": [],
        "excluded_genres": [],
        "excluded_artists": [],
        "excluded_albums": [],
    }
    args.update(overrides)
    return _fn(app, "update_tab_1_data")(user, year, *args.values(), tab, current)


def _frame(data: dict, key: str) -> pd.DataFrame:
    return pd.read_json(StringIO(data[key]), orient="split")


def _split(frame: pd.DataFrame) -> str:
    return frame.to_json(orient="split")


def _is_empty_chart(options: dict) -> bool:
    return options["series"] == [] and bool(options["title"]["text"])


# --------------------------------------------------------------------------
# Year dropdown
# --------------------------------------------------------------------------


def test_years_by_user() -> None:
    bounds = pd.DataFrame(
        {
            "user_id": ["alice", "alice", "bob"],
            "ts": pd.to_datetime(["2021-05-01", "2023-01-01", "2022-06-01"]),
        }
    )
    assert wrapped.years_by_user(bounds) == (
        {"alice": [2021, 2023], "bob": [2022]},
        [2021, 2022, 2023],
    )
    assert wrapped.years_by_user(NO_BOUNDS) == ({}, [])


YEARS = [2021, 2022, 2023]


@pytest.mark.parametrize(
    ("current", "user", "search", "expected"),
    [
        # No URL: keep a valid year, else the latest.
        (2022, "alice", "", 2022),
        (2019, "alice", None, 2023),
        (None, "alice", "", 2023),
        # A link that names this user, or no user, sets the year.
        (2023, "alice", "?user=alice&year=2021", 2021),
        (2023, "alice", "?year=2021", 2021),
        (2023, None, "?year=2021", 2021),
        # The URL still describes the previous user (it is rewritten after
        # the switch, asynchronously): its year must not override the
        # dropdown's.
        (2022, "alice", "?user=bob&year=2021", 2022),
        (2019, "alice", "?user=bob&year=2021", 2023),
        (2022, None, "?user=bob&year=2021", 2022),
        # A year the user does not have, or junk, is ignored.
        (2022, "alice", "?user=alice&year=1999", 2022),
        (2022, "alice", "?user=alice&year=abc", 2022),
    ],
)
def test_pick_year(current, user, search, expected) -> None:
    assert wrapped.pick_year(YEARS, current, user, search) == expected


def test_pick_year_with_no_years() -> None:
    assert wrapped.pick_year([], 2022, "alice", "?year=2022") is None


def test_the_year_list_follows_a_database_that_changed_under_the_server(
    demo_db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-ingest while the server runs: the startup bounds no longer apply."""
    db = tmp_path / "live.db"
    shutil.copy(demo_db_path, db)
    monkeypatch.setenv("MUSIC_DB", str(db))
    con = duckdb.connect(str(db), read_only=True)
    user, first_year, last_year = con.execute(
        "SELECT user_id, CAST(MIN(EXTRACT(year FROM played_at)) AS INTEGER), "
        "CAST(MAX(EXTRACT(year FROM played_at)) AS INTEGER) FROM fact_plays GROUP BY 1 LIMIT 1"
    ).fetchone()
    con.close()

    # Registered with bounds that know one stale year only.
    stale = pd.DataFrame({"user_id": [user], "ts": pd.to_datetime(["2001-06-01"])})
    app = Dash(__name__)
    wrapped.register(app, stale)
    update = _fn(app, "update_year_options")
    assert [o["value"] for o in update(user, None)[0]] == [2001]

    # The file is rewritten (here: one more play, years later).
    con = duckdb.connect(str(db))
    con.execute(
        "INSERT INTO fact_plays (play_id, user_id, track_id, played_at, duration_ms) "
        "SELECT 'late-play', user_id, track_id, TIMESTAMP '2031-06-15 12:00:00', duration_ms "
        "FROM fact_plays WHERE user_id = ? LIMIT 1",
        [user],
    )
    con.close()

    options, value = update(user, 2001)
    years = [o["value"] for o in options]
    assert years[0] == first_year
    assert last_year in years
    assert years[-1] == 2031
    assert 2001 not in years
    assert value == 2031


# --------------------------------------------------------------------------
# Sunburst points
# --------------------------------------------------------------------------


def test_sunburst_ids_are_unique_for_names_that_slug_alike() -> None:
    """ "hip hop" and "hip-hop" shared an id, which Highcharts rejects (#31)."""
    rows = pd.DataFrame(
        {
            "parent": ["Hip hop", "Hip-hop", "Hip hop", "Rock"],
            "child": ["hip hop", "hip-hop", "hip-hop", "hip hop"],
            "value": [5, 4, 3, 2],
            "top_artists": ["A (5 plays)", None, "", "B (2 plays)"],
        }
    )
    points = wrapped.sunburst_points(rows)

    ids = [p["id"] for p in points]
    assert len(ids) == len(set(ids)) == 8  # root, three parents, four children
    by_id = {p["id"]: p for p in points}
    assert all(p["parent"] in by_id for p in points if "parent" in p)
    children = [p for p in points if "value" in p]
    assert [(by_id[p["parent"]]["name"], p["name"], p["value"]) for p in children] == [
        ("Hip hop", "hip hop", 5),
        ("Hip-hop", "hip-hop", 4),
        ("Hip hop", "hip-hop", 3),
        ("Rock", "hip hop", 2),
    ]
    assert children[0]["custom"] == {"top_artists": "A (5 plays)"}
    assert "custom" not in children[1]
    assert "custom" not in children[2]


def test_sunburst_skips_rows_that_cannot_be_drawn() -> None:
    rows = pd.DataFrame(
        {
            "parent": ["Rock", None, "Pop", "Jazz", ""],
            "child": ["Shoegaze", "x", None, "Bebop", "y"],
            "value": [3, 1, 1, 0, 1],
        }
    )
    points = wrapped.sunburst_points(rows)
    assert [p["name"] for p in points] == ["Genres", "Rock", "Shoegaze"]


def test_sunburst_with_nothing_to_draw_is_empty() -> None:
    rows = pd.DataFrame({"parent": ["Rock"], "child": ["Shoegaze"], "value": [0]})
    assert wrapped.sunburst_points(rows) == []
    assert wrapped.sunburst_points(rows.head(0)) == []


# --------------------------------------------------------------------------
# The data store: small, gated on the tab, cached
# --------------------------------------------------------------------------


def test_the_store_is_small_and_says_whose_year_it_is(app: Dash, user_year) -> None:
    user, year = user_year
    data = _store(app, user, year)

    assert set(data) == {
        "key",
        "user",
        "year",
        "top_tracks",
        "top_artists",
        "top_albums",
        "top_genres_sunburst",
        "daily_counts",
        "stats_summary",
        "play_count",
    }
    assert (data["user"], data["year"]) == (user, year)
    assert data["play_count"] > 0
    # Nothing nobody reads: the unused per-genre list is gone.
    assert "top_genres" not in data
    for key in ("top_tracks", "top_artists", "top_albums"):
        assert 0 < len(_frame(data, key)) <= wrapped.TOP_N
    assert len(_frame(data, "daily_counts")) <= 366
    assert len(json.dumps(data)) < 200_000


def test_only_what_the_chart_draws_is_cached(app: Dash, user_year) -> None:
    user, year = user_year
    data = _store(app, user, year)

    albums = TOP_ALBUMS_CACHE.get(data["key"])
    assert albums is not None
    assert len(albums) <= wrapped.TOP_N
    assert albums["album_score"].is_monotonic_decreasing
    sunburst = GENRE_SUNBURST_CACHE.get(data["key"])
    assert sunburst is not None
    assert {"parent", "child", "value"} <= set(sunburst.columns)


def test_cached_sections_are_not_recomputed(
    app: Dash, user_year, monkeypatch: pytest.MonkeyPatch
) -> None:
    user, year = user_year
    first = _store(app, user, year)

    def not_again(*_args, **_kwargs):
        raise AssertionError("recomputed a cached section")

    monkeypatch.setattr(wrapped, "get_top_albums", not_again)
    monkeypatch.setattr(wrapped, "get_genre_sunburst_rows", not_again)

    assert _store(app, user, year) == first


def test_no_query_runs_while_another_tab_is_showing(
    app: Dash, user_year, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_db():
        raise AssertionError("opened a database connection")

    monkeypatch.setattr(wrapped, "db_cursor", no_db)
    for tab in ("trends", "social", None):
        with pytest.raises(PreventUpdate):
            _store(app, *user_year, tab=tab)


def test_arriving_on_the_tab_loads_the_current_filters(app: Dash, user_year) -> None:
    user, year = user_year
    on_screen = _store(app, user, year)
    # While on another tab, the user excludes their most-played artist.
    excluded = [str(_frame(on_screen, "top_artists")["artist"].iloc[0])]
    with pytest.raises(PreventUpdate):
        _store(app, user, year, tab="trends", excluded_artists=excluded, current=on_screen)

    data = _store(app, user, year, tab="wrapped", excluded_artists=excluded, current=on_screen)

    assert data["key"] != on_screen["key"]
    assert data["play_count"] < on_screen["play_count"]


def test_returning_with_nothing_changed_recomputes_nothing(
    app: Dash, user_year, monkeypatch: pytest.MonkeyPatch
) -> None:
    user, year = user_year
    on_screen = _store(app, user, year)

    def no_db():
        raise AssertionError("opened a database connection")

    monkeypatch.setattr(wrapped, "db_cursor", no_db)
    with pytest.raises(PreventUpdate):
        _store(app, user, year, current=on_screen)


@pytest.mark.parametrize(("user", "year"), [(None, 2024), ("alice", None), (None, None)])
def test_without_a_user_or_year_the_store_says_so(app: Dash, user, year) -> None:
    """Returning nothing left the previous selection's charts on screen."""
    data = _store(app, user, year)
    assert data == {"message": "Select a user and a year"}
    for name in (
        "render_top_tracks_figure",
        "render_top_artists_figure",
        "render_top_albums_figure",
        "render_top_genres_figure",
        "render_daily_heatmap",
    ):
        assert _is_empty_chart(_fn(app, name)(data))
    assert _fn(app, "render_stats_table")(data) == []


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


FIGURES = (
    "render_top_tracks_figure",
    "render_top_artists_figure",
    "render_top_albums_figure",
    "render_top_genres_figure",
    "render_daily_heatmap",
)


@pytest.mark.parametrize("name", FIGURES)
def test_figures_draw_from_the_store(app: Dash, user_year, name: str) -> None:
    data = json.loads(json.dumps(_store(app, *user_year)))  # as the browser returns it
    options = _fn(app, name)(data)

    assert options["series"][0]["data"]
    json.dumps(options, allow_nan=False)


@pytest.mark.parametrize("name", FIGURES)
@pytest.mark.parametrize("data", [None, {}])
def test_figures_without_data_are_explicitly_empty(app: Dash, name: str, data) -> None:
    assert _is_empty_chart(_fn(app, name)(data))


def test_a_year_with_no_plays_gives_empty_figures(app: Dash, user_year) -> None:
    data = _store(app, user_year[0], 1990)
    assert data["play_count"] == 0
    for name in FIGURES:
        assert _is_empty_chart(_fn(app, name)(data))


def test_top_tracks_points_carry_plain_fields_for_an_escaping_tooltip(app: Dash) -> None:
    tracks = pd.DataFrame(
        {
            "track_artist": [f"{MARKUP} - {MARKUP}", "Plain - Artist"],
            "track_name": [MARKUP, "Plain"],
            "artist": [MARKUP, "Artist"],
            "play_count": [7, 3],
            "recording_key": ["k1", "k2"],  # extra columns are ignored
        }
    )
    options = _fn(app, "render_top_tracks_figure")({"top_tracks": _split(tracks)})

    assert options["tooltip"] == {"formatter": {"__chartFn": "topTrackTooltip"}}
    assert options["series"][0]["data"] == [
        {"y": 7, "custom": {"track": MARKUP, "artist": MARKUP}},
        {"y": 3, "custom": {"track": "Plain", "artist": "Artist"}},
    ]
    assert len(options["xAxis"]["categories"]) == 2


def test_top_artists_points_carry_plain_fields_for_an_escaping_tooltip(app: Dash) -> None:
    artists = pd.DataFrame(
        {"artist": [MARKUP, "Artist"], "play_count": [9, 4], "unique_tracks": [5, None]}
    )
    options = _fn(app, "render_top_artists_figure")({"top_artists": _split(artists)})

    assert options["tooltip"] == {"formatter": {"__chartFn": "topArtistTooltip"}}
    assert options["series"][0]["data"] == [
        {"y": 9, "custom": {"artist": MARKUP, "unique": 5}},
        {"y": 4, "custom": {"artist": "Artist", "unique": 0}},
    ]


def test_top_albums_points_carry_plain_fields_for_an_escaping_tooltip(app: Dash) -> None:
    details = [{"track_name": MARKUP, "play_count": 4}]
    albums = pd.DataFrame(
        {
            "album_name": ["Lesser", MARKUP],
            "artist": ["Artist", MARKUP],
            "album_score": [3.25, 12.5],
            "mqpc": [2.0, 6.5],
            "track_details": [[], details],
        }
    )
    options = _fn(app, "render_top_albums_figure")({"top_albums": _split(albums)})

    assert options["tooltip"] == {"formatter": {"__chartFn": "topAlbumTooltip"}}
    # Highest score first, whatever order the rows arrived in.
    assert options["series"][0]["data"] == [
        {
            "y": 12.5,
            "custom": {"album": MARKUP, "artist": MARKUP, "mqpc": 6.5, "track_details": details},
        },
        {
            "y": 3.25,
            "custom": {"album": "Lesser", "artist": "Artist", "mqpc": 2.0, "track_details": []},
        },
    ]
    click = options["plotOptions"]["series"]["point"]["events"]["click"]
    assert click == {"__chartFn": "albumTrackDetails"}


def test_albums_without_a_score_are_an_empty_chart(app: Dash) -> None:
    albums = pd.DataFrame({"album_name": ["A"], "artist": ["B"]})
    assert _is_empty_chart(_fn(app, "render_top_albums_figure")({"top_albums": _split(albums)}))


@pytest.mark.parametrize(
    "name", ["render_top_tracks_figure", "render_top_artists_figure", "render_top_albums_figure"]
)
def test_bar_tooltips_do_not_render_names_as_html(app: Dash, user_year, name: str) -> None:
    """No `useHTML`, and no tooltip text assembled on the server."""
    options = _fn(app, name)(_store(app, *user_year))
    assert set(options["tooltip"]) == {"formatter"}
    assert "useHTML" not in json.dumps(options)


def test_every_named_chart_function_is_registered_in_the_renderer(app: Dash, user_year) -> None:
    data = _store(app, *user_year)
    renderer = (
        Path(wrapped.__file__).resolve().parents[1] / "assets" / "highcharts_renderer.js"
    ).read_text(encoding="utf-8")

    def markers(node):
        if isinstance(node, dict):
            if set(node) == {"__chartFn"}:
                yield node["__chartFn"]
            for value in node.values():
                yield from markers(value)
        elif isinstance(node, list):
            for value in node:
                yield from markers(value)

    named = {m for name in FIGURES for m in markers(_fn(app, name)(data))}
    assert named == {
        "topTrackTooltip",
        "topArtistTooltip",
        "topAlbumTooltip",
        "albumTrackDetails",
        "genreSunburstTooltip",
        "dailyTopSongTooltip",
    }
    for fn_name in named:
        assert f"\n  {fn_name}: function" in renderer


def test_genre_figure_survives_names_that_slug_alike(app: Dash) -> None:
    rows = pd.DataFrame(
        {"parent": ["Hip hop", "Hip hop"], "child": ["hip hop", "hip-hop"], "value": [5, 4]}
    )
    options = _fn(app, "render_top_genres_figure")({"top_genres_sunburst": _split(rows)})

    points = options["series"][0]["data"]
    assert len({p["id"] for p in points}) == len(points) == 4

    unusable = pd.DataFrame({"parent": ["Rock"], "kid": ["x"]})
    assert _is_empty_chart(
        _fn(app, "render_top_genres_figure")({"top_genres_sunburst": _split(unusable)})
    )


def test_daily_chart_plots_every_day_in_the_range(app: Dash) -> None:
    """A day without listening is a zero, not a gap the line skips."""
    days = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-03-01", "2024-03-04"]),
            "play_count": [10, 3],
            "top_play_count": [4, 1],
            "top_songs": ["Song - A", MARKUP],
        }
    )
    payload = {"daily_counts": days.to_json(date_format="iso", orient="split")}
    options = _fn(app, "render_daily_heatmap")(payload)

    points = options["series"][0]["data"]
    assert [p["y"] for p in points] == [4, 0, 0, 1]
    assert [p["custom"] for p in points] == [
        {"total": 10, "top_songs": "Song - A"},
        {"total": 0, "top_songs": "No plays"},
        {"total": 0, "top_songs": "No plays"},
        {"total": 3, "top_songs": MARKUP},
    ]
    day_ms = 24 * 60 * 60 * 1000
    assert [b["x"] - a["x"] for a, b in zip(points, points[1:], strict=False)] == [day_ms] * 3
    assert options["tooltip"]["formatter"] == {"__chartFn": "dailyTopSongTooltip"}


def test_stats_table_renders_the_summary(app: Dash, user_year) -> None:
    data = _store(app, *user_year)
    table = _fn(app, "render_stats_table")(data)
    assert table is not None and table != []
    assert _fn(app, "render_stats_table")(None) == []
