"""Tests for the Trends tab's callbacks (dashboard/callbacks/trends.py)."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from dash import Dash, dash_table, html
from dash.exceptions import PreventUpdate

from dashboard.callbacks import trends
from dashboard.callbacks.cache import TRENDS_DATA_CACHE, clear_all_caches
from scripts.make_demo_db import build

ALL_TIME = ["2000-01-01", "2100-01-01"]
NO_BOUNDS = pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns]"), "user_id": pd.Series(dtype=str)})


@pytest.fixture(scope="module")
def demo_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One synthetic year of listening for a few invented users."""
    path = tmp_path_factory.mktemp("trends") / "demo.db"
    build(path, years=1)
    return path


@pytest.fixture
def demo_db(demo_db_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MUSIC_DB", str(demo_db_path))
    clear_all_caches()
    return demo_db_path


@pytest.fixture
def user(demo_db: Path) -> str:
    con = duckdb.connect(str(demo_db), read_only=True)
    try:
        return con.execute("SELECT MIN(user_id) FROM fact_plays").fetchone()[0]
    finally:
        con.close()


@pytest.fixture
def app() -> Dash:
    app = Dash(__name__)
    trends.register(app, NO_BOUNDS)
    return app


def _fn(app: Dash, name: str):
    for cb in app.callback_map.values():
        fn = getattr(cb.get("callback"), "__wrapped__", None)
        if fn is not None and fn.__name__ == name:
            return fn
    raise LookupError(name)


def _store(app: Dash, user, selection: str, tab="trends", dates=None, current=None, **overrides):
    """Call `update_tab_2_data` with the layout's defaults for everything else."""
    args = {
        "exclude_december": False,
        "remove_incognito": False,
        "excluded_tracks": [],
        "excluded_genres": [],
        "excluded_artists": [],
        "excluded_albums": [],
    }
    args.update(overrides)
    return _fn(app, "update_tab_2_data")(
        user, dates or ALL_TIME, *args.values(), selection, tab, current
    )


@pytest.fixture
def count_queries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record each time the frames are actually computed from DuckDB."""
    calls: list[str] = []
    real = trends.compute_trend_frames

    def counting(filters, selection):
        calls.append(selection)
        return real(filters, selection)

    monkeypatch.setattr(trends, "compute_trend_frames", counting)
    return calls


def _is_empty_chart(options: dict, message: str | None = None) -> bool:
    return options["series"] == [] and (message is None or options["title"]["text"] == message)


# --------------------------------------------------------------------------
# Filters and keys
# --------------------------------------------------------------------------


def test_trend_filters_are_normalized_and_json_safe() -> None:
    filters = trends.trend_filters(
        "alice", ["2024-01-01", pd.Timestamp("2024-12-31")], 1, None, ["b", "a", "a"], None, "x", []
    )
    assert filters == {
        "user_id": "alice",
        "start_date": "2024-01-01T00:00:00",
        "end_date": "2024-12-31T00:00:00",
        "exclude_december": True,
        "remove_incognito": False,
        "excluded_tracks": ["a", "b"],
        "excluded_genres": [],
        "excluded_artists": ["x"],
        "excluded_albums": [],
    }
    assert json.loads(json.dumps(filters)) == filters


@pytest.mark.parametrize(
    ("user_id", "date_range"),
    [
        (None, ALL_TIME),
        ("", ALL_TIME),
        ("alice", None),
        ("alice", ["2024-01-01"]),
        ("alice", ["2024-01-01", None]),  # a half-picked range
        ("alice", [None, "2024-01-01"]),
    ],
)
def test_incomplete_filters_are_none(user_id, date_range) -> None:
    assert trends.trend_filters(user_id, date_range, False, False, [], [], [], []) is None


def test_the_same_range_from_either_control_has_one_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUSIC_DB", str(tmp_path / "absent.db"))

    def key(dates):
        return trends.filters_key(trends.trend_filters("a", dates, False, False, [], [], [], []))

    assert key(["2024-01-01", "2024-12-31"]) == key(["2024-01-01T00:00:00", "2024-12-31 00:00:00"])
    assert key(["2024-01-01", "2024-12-31"]) != key(["2024-01-01", "2024-12-30"])


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------


def test_series_span_every_month_and_plot_gaps_as_zero() -> None:
    plot = pd.DataFrame(
        {
            "month": ["2024-01", "2024-03", "2024-02"],
            "artist": ["A", "A", "B"],
            "play_count": [5, 7, 2],
        }
    )
    cats, series = trends._series_by_month(
        plot, "artist", "play_count", months=pd.Series(["2023-12", "2024-04"]), order=["B", "A"]
    )

    assert cats == ["2023-12", "2024-01", "2024-02", "2024-03", "2024-04"]
    assert series == [
        {"name": "B", "data": [0.0, 0.0, 2.0, 0.0, 0.0]},
        {"name": "A", "data": [0.0, 5.0, 0.0, 7.0, 0.0]},
    ]


def test_series_sum_rows_that_share_a_name_in_a_month() -> None:
    """Two recordings shown under one "Title - Artist" are one line, added up."""
    plot = pd.DataFrame(
        {
            "month": ["2024-01", "2024-01", "2024-02"],
            "track_artist": ["Song - A", "Song - A", "Song - A"],
            "play_count": [3, 4, 1],
        }
    )
    cats, series = trends._series_by_month(plot, "track_artist", "play_count")
    assert cats == ["2024-01", "2024-02"]
    assert series == [{"name": "Song - A", "data": [7.0, 1.0]}]


def test_series_skip_selected_names_with_no_rows() -> None:
    plot = pd.DataFrame({"month": ["2024-01"], "genre": ["rock"], "play_count": [1]})
    _, series = trends._series_by_month(plot, "genre", "play_count", order=["jazz", "rock"])
    assert [s["name"] for s in series] == ["rock"]


def test_top_entities_sum_releases_that_share_a_label() -> None:
    """A title on two releases must rank by its total, not its average.

    Averaging put "Hit - A" (60 + 50 plays) below "Other - B" (70 plays).
    """
    overall = pd.DataFrame(
        {
            "track_artist": ["Hit - A", "Other - B", "Hit - A", "Minor - C"],
            "play_count": [60, 70, 50, 5],
        }
    )
    assert trends.top_entities(overall, "track_artist", "play_count", 2) == ["Hit - A", "Other - B"]


def test_top_entities_defaults_and_degenerate_frames() -> None:
    overall = pd.DataFrame({"genre": list("abcdefg"), "play_count": [7, 6, 5, 4, 3, 2, 1]})
    assert trends.top_entities(overall, "genre", "play_count", None) == list("abcde")
    assert trends.top_entities(overall.head(0), "genre", "play_count", 3) == []
    assert trends.top_entities(overall, "genre", "percentage", 3) == []


def test_hiding_parent_genres_rebases_the_shares() -> None:
    overall = pd.DataFrame(
        {
            "genre": ["Rock", "Indie rock", "Shoegaze"],
            "play_count": [50, 30, 20],
            "percentage": [50.0, 30.0, 20.0],
        }
    )
    monthly = pd.DataFrame(
        {
            "month": ["2024-01", "2024-01", "2024-01", "2024-02", "2024-02"],
            "genre": ["Rock", "Indie rock", "Shoegaze", "Rock", "Shoegaze"],
            "month_plays": [10, 10, 10, 8, 8],
            "play_count": [5, 3, 2, 6, 2],
            "percentage": [50.0, 30.0, 20.0, 75.0, 25.0],
        }
    )

    kept_monthly, kept_overall = trends.without_level0(monthly, overall, {"Rock"})

    assert kept_overall["genre"].tolist() == ["Indie rock", "Shoegaze"]
    assert kept_overall["percentage"].tolist() == [60.0, 40.0]
    assert kept_monthly["genre"].tolist() == ["Indie rock", "Shoegaze", "Shoegaze"]
    assert kept_monthly["percentage"].tolist() == [60.0, 40.0, 100.0]
    assert kept_monthly["month_plays"].tolist() == [5, 5, 2]
    # The inputs are left as they were.
    assert overall["percentage"].tolist() == [50.0, 30.0, 20.0]
    assert len(monthly) == 5


def test_hiding_nothing_changes_nothing() -> None:
    overall = pd.DataFrame({"genre": ["Rock"], "play_count": [1], "percentage": [100.0]})
    monthly = pd.DataFrame(
        {"month": ["2024-01"], "genre": ["Rock"], "play_count": [1], "percentage": [100.0]}
    )
    kept_monthly, kept_overall = trends.without_level0(monthly, overall, set())
    assert kept_monthly is monthly
    assert kept_overall is overall


def test_hiding_every_genre_leaves_empty_frames() -> None:
    overall = pd.DataFrame({"genre": ["Rock"], "play_count": [1], "percentage": [100.0]})
    monthly = pd.DataFrame(
        {"month": ["2024-01"], "genre": ["Rock"], "play_count": [1], "percentage": [100.0]}
    )
    kept_monthly, kept_overall = trends.without_level0(monthly, overall, {"Rock"})
    assert kept_monthly.empty
    assert kept_overall.empty


COLUMNS = [
    {"name": "Track", "id": "track_name", "type": "text"},
    {"name": "Genres", "id": "artist_genres", "type": "text"},
    {"name": "Plays", "id": "play_count", "type": "numeric"},
]


def test_the_table_is_capped_and_says_so() -> None:
    overall = pd.DataFrame(
        {
            "track_name": [f"t{i}" for i in range(30)],
            "play_count": range(30),
            "artist_genres": [["rock", "pop"]] * 30,
            "recording_key": ["k"] * 30,  # not a listed column: never sent
        }
    )
    note, table = trends.capped_table(
        overall, COLUMNS, formatters={"artist_genres": trends.fmt_genres}, limit=10
    )

    assert isinstance(note, html.P)
    assert "top 10 of 30" in note.children
    assert isinstance(table, dash_table.DataTable)
    assert len(table.data) == 10
    # The rows kept are the most played, in order.
    assert [r["play_count"] for r in table.data] == list(range(29, 19, -1))
    assert table.data[0] == {"track_name": "t29", "artist_genres": "rock, pop", "play_count": 29}
    assert table.page_size == 10


def test_a_short_table_has_no_note_and_tolerates_missing_columns() -> None:
    overall = pd.DataFrame({"track_name": ["a", "b"], "play_count": [1, float("nan")]})
    children = trends.capped_table(overall, COLUMNS)

    assert len(children) == 1
    rows = children[0].data
    assert rows[0] == {"track_name": "a", "artist_genres": None, "play_count": 1.0}
    assert rows[1]["play_count"] is None  # null, not NaN, in the JSON
    json.dumps(rows, allow_nan=False)


def test_table_header_tooltips_only_name_columns_that_exist() -> None:
    table = trends._summary_table(
        [], COLUMNS, {"play_count": "percentage", "absent": "top_artists"}
    )
    assert table.tooltip_header == {"play_count": trends.COLUMN_HELP["percentage"]}


def test_every_selection_has_a_section_with_its_chart_ids() -> None:
    for selection, prefix in (
        ("listening", "trends"),
        ("genres", "genre-trends"),
        ("artists", "artist-trends"),
        ("tracks", "track-trends"),
    ):
        section = trends.trend_section(selection, NO_BOUNDS)
        ids = {getattr(c, "id", None) for c in section.children}
        assert f"{prefix}-options" in ids
    assert trends.trend_section("bogus", NO_BOUNDS).children is None


# --------------------------------------------------------------------------
# The data store: small, gated on the tab, cached
# --------------------------------------------------------------------------


@pytest.mark.parametrize("selection", trends.TREND_SELECTIONS)
def test_the_store_holds_a_descriptor_not_the_frames(app: Dash, user: str, selection: str) -> None:
    data = _store(app, user, selection)

    assert set(data) == {"key", "selection", "user", "play_count", "filters"}
    assert data["selection"] == selection
    assert data["user"] == user
    assert data["play_count"] > 0
    assert len(json.dumps(data)) < 2000
    # The frames are on the server, under this key.
    assert f"{data['key']}:{selection}" in TRENDS_DATA_CACHE


def test_no_query_runs_while_another_tab_is_showing(
    app: Dash, user: str, count_queries: list[str]
) -> None:
    for tab in ("wrapped", "social", None):
        with pytest.raises(PreventUpdate):
            _store(app, user, "tracks", tab=tab)
    assert count_queries == []


def test_arriving_on_the_tab_loads_the_current_filters(
    app: Dash, user: str, count_queries: list[str]
) -> None:
    """Filters changed elsewhere: the tab switch itself must fetch the data."""
    with pytest.raises(PreventUpdate):
        _store(app, user, "artists", tab="wrapped", exclude_december=True)

    data = _store(app, user, "artists", tab="trends", exclude_december=True)

    assert data["filters"]["exclude_december"] is True
    assert count_queries == ["artists"]


def test_returning_with_nothing_changed_recomputes_nothing(
    app: Dash, user: str, count_queries: list[str]
) -> None:
    data = _store(app, user, "artists")
    with pytest.raises(PreventUpdate):
        _store(app, user, "artists", current=data)
    # The same range spelled the way a preset sends it is still unchanged.
    with pytest.raises(PreventUpdate):
        _store(
            app, user, "artists", dates=["2000-01-01T00:00:00", "2100-01-01T00:00:00"], current=data
        )
    assert count_queries == ["artists"]


def test_a_changed_filter_or_chart_updates_the_store(
    app: Dash, user: str, count_queries: list[str]
) -> None:
    first = _store(app, user, "artists")
    other_chart = _store(app, user, "tracks", current=first)
    other_filter = _store(app, user, "artists", exclude_december=True, current=first)

    assert other_chart["selection"] == "tracks"
    assert other_chart["key"] == first["key"]
    assert other_filter["key"] != first["key"]
    assert other_filter["play_count"] < first["play_count"]
    assert count_queries == ["artists", "tracks", "artists"]

    # Going back to the first chart is served from the cache.
    again = _store(app, user, "artists", current=other_chart)
    assert again == first
    assert count_queries == ["artists", "tracks", "artists"]


def test_no_user_or_a_half_picked_range(app: Dash, user: str, count_queries: list[str]) -> None:
    assert _store(app, None, "tracks") == {
        "selection": "tracks",
        "message": "Select a user to see trends",
    }
    with pytest.raises(PreventUpdate):
        _store(app, user, "tracks", dates=["2024-01-01", None])
    with pytest.raises(PreventUpdate):
        _store(app, user, "bogus")
    assert count_queries == []


def test_a_cache_miss_is_recomputed_from_the_descriptor(
    app: Dash, user: str, count_queries: list[str]
) -> None:
    """The cache is bounded and per-process: an evicted entry is not an error."""
    data = json.loads(json.dumps(_store(app, user, "artists")))  # as the browser returns it
    render = _fn(app, "update_artist_trends_graph")
    before, _ = render(None, 5, "play_count", data, "artists")

    clear_all_caches()
    after, _ = render(None, 5, "play_count", data, "artists")

    assert after == before
    assert after["series"]
    assert count_queries == ["artists", "artists"]


def test_frames_are_private_copies(app: Dash, user: str) -> None:
    data = _store(app, user, "artists")
    frames = trends.frames_from_store(data, "artists")
    frames["overall_artists"]["play_count"] = 0

    assert trends.frames_from_store(data, "artists")["overall_artists"]["play_count"].sum() > 0


@pytest.mark.parametrize(
    "data",
    [
        None,
        "nonsense",
        {},
        {"selection": "tracks", "filters": {"user_id": "u"}},  # built for another chart
        {"selection": "artists"},
        {"selection": "artists", "filters": {"user_id": "u", "start_date": "2024-01-01"}},
        {"selection": "artists", "message": "Select a user to see trends"},
    ],
)
def test_an_unusable_store_resolves_to_nothing(data, count_queries: list[str]) -> None:
    assert trends.frames_from_store(data, "artists") is None
    assert count_queries == []


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------


CHARTS = {
    "listening": ("update_trend_dashboard", ("total_hours",)),
    "genres": ("update_genre_trends_graph", (None, 5, "play_count")),
    "artists": ("update_artist_trends_graph", (None, 5, "play_count")),
    "tracks": ("update_track_trends_graph", (None, 5, "play_count")),
}


def _render(app: Dash, selection: str, data, *, mounted: str | None = None, lead=None):
    name, default_lead = CHARTS[selection]
    args = [*(lead or default_lead), data, mounted or selection]
    if selection == "genres":
        args.append(False)
    result = _fn(app, name)(*args)
    return result if isinstance(result, dict) else result[0], result


@pytest.mark.parametrize("selection", list(CHARTS))
def test_a_chart_that_is_not_mounted_does_nothing(app: Dash, selection: str) -> None:
    other = "tracks" if selection != "tracks" else "artists"
    with pytest.raises(PreventUpdate):
        _render(app, selection, None, mounted=other)


@pytest.mark.parametrize("selection", list(CHARTS))
def test_missing_data_is_an_explicit_empty_chart(app: Dash, selection: str) -> None:
    """PreventUpdate here left the previous selection's chart on screen."""
    options, result = _render(app, selection, None)
    assert _is_empty_chart(options)
    if selection != "listening":
        assert result[1] == []

    options, _ = _render(app, selection, {"selection": selection, "message": "Select a user"})
    assert _is_empty_chart(options, "Select a user")


@pytest.mark.parametrize("selection", list(CHARTS))
def test_a_range_with_no_plays_is_an_empty_chart(app: Dash, user: str, selection: str) -> None:
    data = _store(app, user, selection, dates=["1990-01-01", "1990-12-31"])
    assert data["play_count"] == 0
    options, _ = _render(app, selection, data)
    assert _is_empty_chart(options)


@pytest.mark.parametrize("selection", ["genres", "artists", "tracks"])
def test_charts_draw_the_top_n_over_a_gap_free_axis(app: Dash, user: str, selection: str) -> None:
    data = _store(app, user, selection)
    options, (_, table) = _render(app, selection, data, lead=(None, 3, "play_count"))

    assert len(options["series"]) == 3
    cats = options["xAxis"]["categories"]
    assert cats == trends.month_categories(pd.Series(cats))
    assert all(len(s["data"]) == len(cats) for s in options["series"])
    # Options are sent as JSON: nothing in them may be a frame or a NaN.
    json.dumps(options, allow_nan=False)

    rows = table[-1].data
    assert 0 < len(rows) <= trends.TABLE_ROW_LIMIT
    json.dumps(rows, allow_nan=False)
    # The lines are the table's top rows.
    key = {"genres": "genre", "artists": "artist", "tracks": "track_name"}[selection]
    top = {str(r[key]) for r in rows[:3]}
    assert all(any(t in s["name"] for t in top) for s in options["series"])


def test_selected_names_are_plotted_instead_of_the_top_n(app: Dash, user: str) -> None:
    data = _store(app, user, "artists")
    overall = trends.frames_from_store(data, "artists")["overall_artists"]
    pick = [str(overall["artist"].iloc[-1]), "Nobody By This Name"]

    options, _ = _render(app, "artists", data, lead=(pick, 5, "percentage"))

    assert [s["name"] for s in options["series"]] == pick[:1]
    assert options["yAxis"]["title"]["text"] == "Share of plays (%)"


def test_listening_chart_fills_silent_months(app: Dash, monkeypatch: pytest.MonkeyPatch) -> None:
    """A month without plays is a zero, not a line drawn straight across it."""
    monthly = pd.DataFrame(
        {"month": ["2024-01", "2024-04"], "total_hours": [3.5, 1.0], "unique_tracks": [9, 2]}
    )
    monkeypatch.setattr(trends, "frames_from_store", lambda *_: {"monthly_stats": monthly})

    options = _fn(app, "update_trend_dashboard")("total_hours", {"any": 1}, "listening")
    assert options["xAxis"]["categories"] == ["2024-01", "2024-02", "2024-03", "2024-04"]
    assert options["series"][0]["data"] == [3.5, 0.0, 0.0, 1.0]

    # An unknown metric falls back to hours; one the frame lacks is empty.
    fallback = _fn(app, "update_trend_dashboard")("bogus", {"any": 1}, "listening")
    assert fallback["series"][0]["data"] == [3.5, 0.0, 0.0, 1.0]
    missing = _fn(app, "update_trend_dashboard")("unique_artists", {"any": 1}, "listening")
    assert _is_empty_chart(missing)


# --------------------------------------------------------------------------
# Genres: hiding the parent (level-0) genres
# --------------------------------------------------------------------------


GENRE_DATA = {"selection": "genres"}
LEVEL0 = {"Rock", "Pop"}


@pytest.fixture
def genre_frames(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Genre frames in which two parent genres are tagged directly."""
    overall = pd.DataFrame(
        {
            "genre": ["Rock", "Indie rock", "Pop", "Shoegaze"],
            "play_count": [40, 30, 20, 10],
            "percentage": [40.0, 30.0, 20.0, 10.0],
            "top_artists": ["A (40 plays)", "B (30 plays)", "C (20 plays)", "D (10 plays)"],
        }
    )
    monthly = pd.DataFrame(
        {
            "month": ["2024-01"] * 4 + ["2024-03"] * 2,
            "genre": ["Rock", "Indie rock", "Pop", "Shoegaze", "Rock", "Shoegaze"],
            "month_plays": [80] * 4 + [20] * 2,
            "play_count": [30, 30, 15, 5, 10, 10],
            "percentage": [37.5, 37.5, 18.75, 6.25, 50.0, 50.0],
        }
    )
    frames = {
        "play_count": 100,
        "genre_trends": monthly,
        "overall_genres": overall,
        "level0": sorted(LEVEL0),
    }

    def fake(_data, selection):
        assert selection == "genres"
        return {k: v.copy() if isinstance(v, pd.DataFrame) else v for k, v in frames.items()}

    monkeypatch.setattr(trends, "frames_from_store", fake)
    return frames


def test_level0_names_travel_with_the_frames(app: Dash, user: str, demo_db: Path) -> None:
    """Read once with the frames, from `dim_genres`, not per interaction."""
    frames = trends.frames_from_store(_store(app, user, "genres"), "genres")
    con = duckdb.connect(str(demo_db), read_only=True)
    try:
        expected = [
            r[0] for r in con.execute("SELECT name FROM dim_genres WHERE level = 0").fetchall()
        ]
    finally:
        con.close()
    assert frames["level0"] == sorted(expected)
    assert frames["level0"]


@pytest.mark.usefixtures("genre_frames")
def test_hiding_parents_needs_no_database_and_rebases_shares(
    app: Dash, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Toggling the radio used to open a connection per interaction."""

    def no_db():
        raise AssertionError("opened a database connection")

    monkeypatch.setattr(trends, "db_cursor", no_db)
    render = _fn(app, "update_genre_trends_graph")

    shown, _ = render(None, 50, "percentage", GENRE_DATA, "genres", False)
    hidden, table = render(None, 50, "percentage", GENRE_DATA, "genres", True)

    assert {s["name"] for s in shown["series"]} == {"Rock", "Indie rock", "Pop", "Shoegaze"}
    assert hidden["xAxis"]["categories"] == ["2024-01", "2024-02", "2024-03"]
    # Re-based on what is left: 30 and 10 of 40 overall; 30 and 5 of 35 in
    # January, nothing in February, Shoegaze alone in March.
    assert [(r["genre"], r["percentage"]) for r in table[-1].data] == [
        ("Indie rock", 75.0),
        ("Shoegaze", 25.0),
    ]
    assert hidden["series"] == [
        {"name": "Indie rock", "data": [85.71, 0.0, 0.0]},
        {"name": "Shoegaze", "data": [14.29, 0.0, 100.0]},
    ]


@pytest.mark.usefixtures("genre_frames")
def test_a_selected_parent_genre_is_not_plotted_while_hidden(app: Dash) -> None:
    render = _fn(app, "update_genre_trends_graph")

    hidden, _ = render(["Rock", "Shoegaze"], 5, "play_count", GENRE_DATA, "genres", True)
    shown, _ = render(["Rock", "Shoegaze"], 5, "play_count", GENRE_DATA, "genres", False)

    assert [s["name"] for s in hidden["series"]] == ["Shoegaze"]
    assert [s["name"] for s in shown["series"]] == ["Rock", "Shoegaze"]


@pytest.mark.usefixtures("genre_frames")
def test_hiding_only_parents_that_are_all_there_is_gives_an_empty_chart(
    app: Dash, genre_frames: dict
) -> None:
    genre_frames["level0"] = ["Rock", "Pop", "Indie rock", "Shoegaze"]
    options, table = _fn(app, "update_genre_trends_graph")(
        None, 5, "play_count", GENRE_DATA, "genres", True
    )
    assert _is_empty_chart(options)
    assert table == []


@pytest.mark.usefixtures("genre_frames")
def test_hidden_parent_genres_are_not_offered(app: Dash) -> None:
    populate = _fn(app, "populate_genre_options")

    everything = [o["value"] for o in populate(GENRE_DATA, "genres", False)]
    offered = [o["value"] for o in populate(GENRE_DATA, "genres", True)]

    assert everything == ["Indie rock", "Pop", "Rock", "Shoegaze"]
    assert offered == ["Indie rock", "Shoegaze"]
    with pytest.raises(PreventUpdate):
        populate(GENRE_DATA, "artists", True)


def test_hiding_parents_deselects_them_and_only_them() -> None:
    app = Dash(__name__)
    trends.register(app, NO_BOUNDS)
    set_options = _fn(app, "set_genre_dropdown_options")
    options = [{"label": "Shoegaze", "value": "Shoegaze"}]

    # Hidden: a pick that is no longer offered is dropped.
    assert set_options(options, "genres", ["Rock", "Shoegaze"], True) == (options, ["Shoegaze"])
    # Not hidden: a persisted pick the filters do not contain is kept.
    kept = set_options(options, "genres", ["Rock", "Shoegaze"], False)
    assert kept[0] == options
    assert kept[1] is not options and not isinstance(kept[1], list)  # dash.no_update
    with pytest.raises(PreventUpdate):
        set_options(None, "genres", [], True)
    with pytest.raises(PreventUpdate):
        set_options(options, "tracks", [], True)
