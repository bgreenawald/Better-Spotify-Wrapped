"""Tests for the dropdown search callbacks (dashboard/callbacks/search.py).

The per-dropdown queries are pinned in test_dashboard_callbacks.py; these
cover the result cap, literal matching, Social-tab scoping and the load-time
run that restores a persisted selection.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
from dash import Dash
from dash.exceptions import PreventUpdate

from dashboard.callbacks import search

DDL_PATH = Path(__file__).resolve().parents[1] / "DDL.sql"

GLOBAL_DROPDOWNS = (
    "excluded-artists-filter-dropdown",
    "excluded-albums-filter-dropdown",
    "excluded-tracks-filter-dropdown",
    "excluded-genres-filter-dropdown",
)
TREND_DROPDOWNS = ("artist-filter-dropdown", "track-filter-dropdown")

# artist name -> the users who played it
ARTISTS = {
    "100% Pure": ("alice",),
    "1000 Suns": ("alice",),
    "Snake_Case": ("alice",),
    "Snake Case": ("bob",),
    "Back\\Slash": ("carol",),
    "Carol Only": ("carol",),
}


@pytest.fixture
def music_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db = tmp_path / "search.db"
    con = duckdb.connect(str(db))
    con.execute(DDL_PATH.read_text(encoding="utf-8"))
    con.execute("INSERT INTO dim_users (user_id) VALUES ('alice'), ('bob'), ('carol')")
    play = 0
    for i, (artist, users) in enumerate(ARTISTS.items()):
        con.execute("INSERT INTO dim_artists VALUES (?, ?)", [f"a{i}", artist])
        con.execute(
            "INSERT INTO dim_tracks (track_id, track_name) VALUES (?, ?)", [f"t{i}", f"Track {i}"]
        )
        con.execute("INSERT INTO bridge_track_artists VALUES (?, ?, 'primary')", [f"t{i}", f"a{i}"])
        for user in users:
            play += 1
            con.execute(
                "INSERT INTO fact_plays "
                "(play_id, user_id, track_id, played_at, duration_ms, reason_start, reason_end) "
                "VALUES (?, ?, ?, '2024-06-01 12:00', 200000, 'clickrow', 'trackdone')",
                [f"p{play}", user, f"t{i}"],
            )
    con.execute(
        "INSERT INTO dim_genres (genre_id, name, slug, level) VALUES "
        "(1, 'Lo_Fi', 'lo-fi', 1), (2, 'LoxFi', 'loxfi', 1)"
    )
    con.close()
    monkeypatch.setenv("MUSIC_DB", str(db))
    return db


@pytest.fixture
def app(music_db: Path) -> Dash:
    assert music_db.exists()
    app = Dash(__name__)
    search.register(app)
    return app


def _fn(app: Dash, dropdown_id: str):
    return app.callback_map[f"{dropdown_id}.options"]["callback"].__wrapped__


def _values(options: list[dict]) -> list[str]:
    return [o["value"] for o in options]


def test_like_pattern_escapes_wildcards() -> None:
    assert search.like_pattern("abc") == "%abc%"
    assert search.like_pattern("100%") == "%100\\%%"
    assert search.like_pattern("a_b") == "%a\\_b%"
    assert search.like_pattern("a\\b") == "%a\\\\b%"


def test_percent_is_matched_literally(app: Dash) -> None:
    fn = _fn(app, "excluded-artists-filter-dropdown")
    # As a wildcard, "100%" would also match "1000 Suns".
    assert _values(fn("100%", "alice", None)) == ["100% Pure"]


def test_underscore_is_matched_literally(app: Dash) -> None:
    fn = _fn(app, "excluded-artists-filter-dropdown")
    assert _values(fn("ke_c", "alice", None)) == ["Snake_Case"]
    # As a wildcard, "_" would match bob's space.
    assert fn("ke_c", "bob", None) == []


def test_backslash_is_matched_literally(app: Dash) -> None:
    fn = _fn(app, "excluded-artists-filter-dropdown")
    assert _values(fn("k\\s", "carol", None)) == ["Back\\Slash"]


def test_genre_search_escapes_too(app: Dash) -> None:
    fn = _fn(app, "excluded-genres-filter-dropdown")
    assert _values(fn("lo_f", "alice", None)) == ["Lo_Fi"]


def test_results_are_capped(app: Dash, monkeypatch: pytest.MonkeyPatch) -> None:
    fn = _fn(app, "excluded-tracks-filter-dropdown")
    for user in ("alice", "bob", "carol"):
        assert len(fn("track", user, None)) <= 3
    assert len(fn("track", "alice", None)) == 3
    monkeypatch.setattr(search, "MAX_RESULTS", 2)
    # The cap is read when the query is built, so a fresh registration sees it.
    capped = Dash(__name__)
    search.register(capped)
    assert _values(_fn(capped, "excluded-tracks-filter-dropdown")("track", "alice", None)) == [
        "Track 0",
        "Track 1",
    ]
    assert len(_fn(capped, "track-filter-dropdown")("track", "alice", None)) == 2
    monkeypatch.setattr(search, "MAX_RESULTS", 1)
    one = Dash(__name__)
    search.register(one)
    # Both genres contain "fi"; the cap applies to the taxonomy query as well.
    assert len(_fn(one, "excluded-genres-filter-dropdown")("xfi", "alice", None)) == 1
    assert len(_fn(one, "excluded-genres-filter-dropdown")("o-fi", "alice", None)) == 1


def test_scope_follows_the_social_tab() -> None:
    assert search.search_scope("alice") == (True, ["alice"])
    assert search.search_scope("alice", "trends", ["bob"]) == (True, ["alice"])
    assert search.search_scope(None, "wrapped", ["bob"]) == (False, None)
    # On Social the disabled single-user dropdown is ignored.
    assert search.search_scope("alice", "social", ["bob", "carol"]) == (True, ["bob", "carol"])
    assert search.search_scope("alice", "social", []) == (True, None)
    assert search.search_scope(None, "social", None) == (True, None)


def test_social_tab_searches_the_compared_users(app: Dash) -> None:
    fn = _fn(app, "excluded-artists-filter-dropdown")
    # alice is what the disabled dropdown still holds; she has never played these.
    assert fn("only", "alice", None, "wrapped", ["carol"]) == []
    assert _values(fn("only", "alice", None, "social", ["bob", "carol"])) == ["Carol Only"]
    assert _values(fn("snake", "alice", None, "social", ["bob", "carol"])) == ["Snake Case"]
    # Nobody chosen yet: every user's plays.
    assert _values(fn("snake", "alice", None, "social", [])) == ["Snake Case", "Snake_Case"]
    assert _values(fn("only", None, None, "social", None)) == ["Carol Only"]


def test_only_the_global_filters_follow_the_social_tab(app: Dash) -> None:
    states = {c["output"].split(".")[0]: c["state"] for c in app._callback_list}
    social_states = [
        {"id": "main-tabs", "property": "value"},
        {"id": "social-users-dropdown", "property": "value"},
    ]
    for dropdown in GLOBAL_DROPDOWNS:
        assert states[dropdown][1:] == social_states
    for dropdown in TREND_DROPDOWNS:
        assert len(states[dropdown]) == 1


def test_searches_run_on_load_to_restore_persisted_selections(app: Dash) -> None:
    """With `prevent_initial_call` a persisted selection had no option to draw."""
    specs = {c["output"]: c for c in app._callback_list}
    for dropdown in (*GLOBAL_DROPDOWNS, *TREND_DROPDOWNS):
        assert specs[f"{dropdown}.options"]["prevent_initial_call"] is False

    fn = _fn(app, "excluded-artists-filter-dropdown")
    kept = [{"label": "Kept", "value": "Kept"}]
    # The load-time call: nothing typed, the persisted value as State.
    assert fn(None, "alice", ["Kept"]) == kept
    # Even before a user is chosen.
    assert fn(None, None, ["Kept"]) == kept
    with pytest.raises(PreventUpdate):
        fn(None, None, [])
