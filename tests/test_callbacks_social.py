"""Tests for the Social tab's callbacks (dashboard/callbacks/social.py)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from dash import Dash
from dash.exceptions import PreventUpdate

from dashboard.callbacks import social
from src.metrics.social import CONSIDER_LIMITS

DDL_PATH = Path(__file__).resolve().parents[1] / "DDL.sql"

FULL_RANGE = ["2024-01-01", "2024-12-31"]


def _text(node) -> str:
    """All the text inside a Dash component tree."""
    if node is None:
        return ""
    if isinstance(node, (str, int, float)):
        return str(node)
    if isinstance(node, (list, tuple)):
        return " ".join(_text(n) for n in node)
    return _text(getattr(node, "children", None))


@pytest.fixture
def app() -> Dash:
    app = Dash(__name__)
    social.register(app)
    return app


def _fn(app: Dash, name: str):
    for cb in app.callback_map.values():
        fn = getattr(cb.get("callback"), "__wrapped__", None)
        if fn is not None and fn.__name__ == name:
            return fn
    raise LookupError(name)


def _compute(app: Dash, tab="social", users=("alice", "bob"), dates=FULL_RANGE, **overrides):
    """Call `compute_social_data` with the layout's defaults for everything else."""
    args = {
        "mode": "tracks",
        "hide_parent_genres": False,
        "excluded_artists": [],
        "excluded_genres": [],
        "excluded_albums": [],
        "excluded_tracks": [],
        "exclude_december": True,
        "remove_incognito": True,
        "previous": None,
    }
    args.update(overrides)
    return _fn(app, "compute_social_data")(tab, list(users), dates, **args)


@pytest.fixture
def fake_metrics(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace the database and the metrics layer; records each call's kwargs."""
    calls: list[dict] = []

    @contextmanager
    def no_db():
        yield object()

    def fake_regions(**kwargs):
        calls.append(kwargs)
        users = kwargs["users"]
        return {
            "users": users,
            "mode": kwargs["mode"],
            "regions": {},
            "totals": {},
            "user_counts": dict.fromkeys(users, 5),
            "user_labels": {u: u.title() for u in users},
        }

    monkeypatch.setattr(social, "db_cursor", no_db)
    monkeypatch.setattr(social, "compute_social_regions", fake_regions)
    return calls


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------


def test_date_range_parsing() -> None:
    start, end = social.parse_date_range(["2024-01-01", "2024-02-01"])
    assert (start, end) == (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01"))
    assert social.parse_date_range(None) == (None, None)
    assert social.parse_date_range([None, None]) == (None, None)
    # Unreadable dates are dropped rather than raised on.
    assert social.parse_date_range(["not a date", "also not"]) == (None, None)


@pytest.mark.parametrize("value", [["2024-01-01", None], [None, "2024-02-01"], ["2024-01-01", ""]])
def test_a_half_picked_range_is_not_a_range(value) -> None:
    assert social.parse_date_range(value) is None


def test_labels_fall_back_to_the_user_id() -> None:
    assert social.display_labels(["alice", "bob"], {"alice": "Alice"}) == {
        "alice": "Alice",
        "bob": "bob",
    }


def test_shared_display_names_are_told_apart() -> None:
    """Highcharts keys Venn sets by label, so two "Sam"s would be one circle."""
    labels = social.display_labels(["u1", "u2", "u3"], {"u1": "Sam", "u2": "Sam", "u3": "Kit"})
    assert labels == {"u1": "Sam (u1)", "u2": "Sam (u2)", "u3": "Kit"}
    assert len(set(labels.values())) == 3


def test_two_user_venn_regions() -> None:
    labels = {"a": "Ann", "b": "Bo"}
    regions = social.venn_regions(["a", "b"], {"a_only": 4, "b_only": 6, "a_b": 3}, labels)
    assert [(r["key"], r["title"], r["exclusive"], r["value"]) for r in regions] == [
        ("a_only", "Ann only", 4, 7),
        ("b_only", "Bo only", 6, 9),
        ("a_b", "Ann ∩ Bo", 3, 3),
    ]


def test_three_user_venn_includes_the_three_way_intersection() -> None:
    labels = {"a": "Ann", "b": "Bo", "c": "Cy"}
    totals = {"a_only": 1, "b_only": 2, "c_only": 3, "a_b": 10, "a_c": 20, "b_c": 30, "a_b_c": 100}
    regions = {r["key"]: r for r in social.venn_regions(["a", "b", "c"], totals, labels)}

    assert list(regions) == ["a_only", "b_only", "c_only", "a_b", "a_c", "b_c", "a_b_c"]
    assert regions["a_b_c"]["labels"] == ["Ann", "Bo", "Cy"]
    assert regions["a_b_c"]["title"] == "Ann ∩ Bo ∩ Cy"
    assert regions["a_b_c"]["value"] == 100
    # Highcharts sizes a set by everything in it: a pair includes the triple,
    # a circle includes both its pairs and the triple.
    assert regions["a_b"]["value"] == 110
    assert regions["a_only"]["value"] == 1 + 10 + 20 + 100
    assert regions["a_only"]["exclusive"] == 1


def test_missing_totals_count_as_zero() -> None:
    regions = social.venn_regions(["a", "b"], {"a_only": None}, {"a": "a", "b": "b"})
    assert [r["value"] for r in regions] == [0, 0, 0]


def test_venn_options_do_not_ask_for_html_tooltips() -> None:
    """Labels come from the database; they must not be parsed as markup."""
    labels = {"a": "<img src=x>", "b": "Bo"}
    regions = social.venn_regions(["a", "b"], {"a_only": 1, "b_only": 1, "a_b": 1}, labels)
    options = social.venn_options(regions)

    assert "useHTML" not in json.dumps(options)
    assert options["tooltip"] == {"formatter": {"__chartFn": "vennTooltip"}}
    points = options["series"][0]["data"]
    assert [p["name_key"] for p in points] == ["a_only", "b_only", "a_b"]
    assert points[0]["name"] == "<img src=x>"
    assert points[2]["sets"] == ["<img src=x>", "Bo"]
    assert points[2]["custom"] == {"exclusive": 1, "title": "<img src=x> ∩ Bo"}


# --------------------------------------------------------------------------
# compute_social_data
# --------------------------------------------------------------------------


def test_main_tabs_is_an_input(app: Dash) -> None:
    """Arriving on the tab must compute for the filters as they now stand."""
    spec = next(c for c in app._callback_list if "social-data.data" in c["output"])
    assert {"id": "main-tabs", "property": "value"} in spec["inputs"]


@pytest.mark.parametrize("tab", ["wrapped", "trends", None])
def test_nothing_is_queried_while_another_tab_is_showing(
    app: Dash, fake_metrics: list[dict], tab
) -> None:
    with pytest.raises(PreventUpdate):
        _compute(app, tab=tab)
    assert fake_metrics == []


def test_the_social_tab_computes(app: Dash, fake_metrics: list[dict]) -> None:
    data, region = _compute(app)
    assert data["users"] == ["alice", "bob"]
    assert region is None
    (call,) = fake_metrics
    assert call["start"] == pd.Timestamp("2024-01-01")
    assert call["end"] == pd.Timestamp("2024-12-31")
    assert "hide_parent_genres" not in call


def test_genre_mode_passes_the_parent_toggle(app: Dash, fake_metrics: list[dict]) -> None:
    _compute(app, mode="genres", hide_parent_genres=True)
    assert fake_metrics[0]["hide_parent_genres"] is True


def test_fewer_than_two_users_asks_for_more_and_clears_the_region(
    app: Dash, fake_metrics: list[dict]
) -> None:
    data, region = _compute(app, users=["alice"])
    assert data["error"] == social.SELECT_USERS_MESSAGE
    assert region is None
    assert fake_metrics == []


def test_a_half_picked_range_waits(app: Dash, fake_metrics: list[dict]) -> None:
    with pytest.raises(PreventUpdate):
        _compute(app, dates=["2024-01-01", None])
    assert fake_metrics == []


def test_more_than_three_users_says_which_are_compared(app: Dash, fake_metrics: list[dict]) -> None:
    data, _ = _compute(app, users=["alice", "bob", "carol", "dave"])
    assert fake_metrics[0]["users"] == ["alice", "bob", "carol"]
    assert "4 users are selected" in data["notice"]
    assert "Alice, Bob, Carol" in data["notice"]

    three, _ = _compute(app, users=["alice", "bob", "carol"])
    assert "notice" not in three


def test_returning_to_the_tab_unchanged_does_not_recompute(
    app: Dash, fake_metrics: list[dict]
) -> None:
    first, _ = _compute(app)
    with pytest.raises(PreventUpdate):
        _compute(app, previous=first)
    assert len(fake_metrics) == 1

    # Any change to the inputs computes again.
    _compute(app, previous=first, exclude_december=False)
    assert len(fake_metrics) == 2


# --------------------------------------------------------------------------
# render_social
# --------------------------------------------------------------------------


def _payload(users: list[str], totals: dict, **extra) -> dict:
    item = {
        "name": "Song",
        "ranks": dict.fromkeys(users, 1),
        "counts": dict.fromkeys(users, 3),
    }
    return {
        "users": users,
        "mode": "tracks",
        "regions": {key: [item] for key, n in totals.items() if n},
        "totals": totals,
        "user_counts": dict.fromkeys(users, 10),
        "user_labels": {"u1": "Alice", "u2": "Bob", "u3": "Carol"},
        **extra,
    }


THREE = {
    "u1_only": 1,
    "u2_only": 1,
    "u3_only": 1,
    "u1_u2": 1,
    "u1_u3": 1,
    "u2_u3": 1,
    "u1_u2_u3": 1,
}


def test_render_without_data_prompts_for_users(app: Dash) -> None:
    render = _fn(app, "render_social")
    options, children = render(None, None)
    assert options is None
    assert _text(children) == social.SELECT_USERS_MESSAGE
    options, children = render({"error": "nope", "users": []}, "u1_u2")
    assert options is None
    assert _text(children) == "nope"


def test_three_users_draw_seven_regions(app: Dash) -> None:
    options, _ = _fn(app, "render_social")(_payload(["u1", "u2", "u3"], THREE), None)
    points = options["series"][0]["data"]
    assert len(points) == 7
    assert points[-1]["sets"] == ["Alice", "Bob", "Carol"]
    assert points[-1]["name_key"] == "u1_u2_u3"


def test_the_three_way_region_can_be_selected(app: Dash) -> None:
    _, children = _fn(app, "render_social")(_payload(["u1", "u2", "u3"], THREE), "u1_u2_u3")
    text = _text(children)
    assert "Alice ∩ Bob ∩ Carol" in text
    assert "Song" in text


@pytest.mark.parametrize(
    ("region", "heading"),
    [("u1_only", "Alice only"), ("u2_only", "Bob only"), ("u1_u2", "Alice ∩ Bob")],
)
def test_region_headings_use_display_labels(app: Dash, region: str, heading: str) -> None:
    data = _payload(["u1", "u2"], {"u1_only": 1, "u2_only": 1, "u1_u2": 1})
    _, children = _fn(app, "render_social")(data, region)
    text = _text(children)
    assert heading in text
    assert "u1 " not in text and "u2 " not in text
    # The per-item detail names users by label too.
    assert "Alice: r1, 3 plays" in text


def test_a_region_from_other_users_is_not_shown(app: Dash) -> None:
    """A stale key used to fall through to an intersection heading over an empty list."""
    data = _payload(["u1", "u2"], {"u1_only": 1, "u2_only": 1, "u1_u2": 1})
    _, children = _fn(app, "render_social")(data, "u1_u3")
    text = _text(children)
    assert social.CLICK_PROMPT in text
    assert "∩" not in text
    assert "No items in this region" not in text


def test_users_without_plays_are_named(app: Dash) -> None:
    data = _payload(["u1", "u2"], {"u1_only": 1})
    data["user_counts"] = {"u1": 10, "u2": 0}
    options, children = _fn(app, "render_social")(data, None)
    assert options is None
    assert "No plays in range for Bob" in _text(children)


def test_the_truncation_notice_is_shown(app: Dash) -> None:
    data = _payload(["u1", "u2"], {"u1_u2": 1}, notice="4 users are selected, but …")
    _, children = _fn(app, "render_social")(data, None)
    assert "4 users are selected" in _text(children)


def test_the_note_quotes_the_metric_layers_limits(app: Dash) -> None:
    data = _payload(["u1", "u2"], {"u1_u2": 1}, mode="artists")
    _, children = _fn(app, "render_social")(data, None)
    text = _text(children)
    assert f"top {CONSIDER_LIMITS['artists']} items" in text
    for mode, limit in CONSIDER_LIMITS.items():
        assert f"{mode.capitalize()} {limit}" in text


def test_long_regions_say_how_many_are_hidden(app: Dash) -> None:
    data = _payload(["u1", "u2"], {"u1_u2": 25})
    _, children = _fn(app, "render_social")(data, "u1_u2")
    assert "+ 24 more not shown" in _text(children)


# --------------------------------------------------------------------------
# End to end against a real database
# --------------------------------------------------------------------------


@pytest.fixture
def music_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """alice and bob share one track; each also has one of their own."""
    db = tmp_path / "social.db"
    con = duckdb.connect(str(db))
    con.execute(DDL_PATH.read_text(encoding="utf-8"))
    con.execute(
        "INSERT INTO dim_users (user_id, display_name) VALUES "
        "('alice', 'Alice A'), ('bob', 'Bob B')"
    )
    con.execute("INSERT INTO dim_artists VALUES ('a1', 'The Placeholders')")
    plays = []
    for track_id, name, listeners in (
        ("t1", "Shared Song", ("alice", "bob")),
        ("t2", "Alice Song", ("alice",)),
        ("t3", "Bob Song", ("bob",)),
    ):
        con.execute("INSERT INTO dim_tracks (track_id, track_name) VALUES (?, ?)", [track_id, name])
        con.execute("INSERT INTO bridge_track_artists VALUES (?, 'a1', 'primary')", [track_id])
        plays += [(f"{user}-{track_id}", user, track_id) for user in listeners]
    con.executemany(
        "INSERT INTO fact_plays "
        "(play_id, user_id, track_id, played_at, duration_ms, reason_start, reason_end) "
        "VALUES (?, ?, ?, '2024-06-01 12:00', 200000, 'clickrow', 'trackdone')",
        plays,
    )
    con.close()
    monkeypatch.setenv("MUSIC_DB", str(db))
    return db


@pytest.mark.usefixtures("music_db")
def test_compute_and_render_against_a_database(app: Dash) -> None:
    data, region = _compute(app)
    assert region is None
    assert data["totals"] == {"alice_only": 1, "bob_only": 1, "alice_bob": 1}

    # The store round-trips through JSON on its way to render_social.
    data = json.loads(json.dumps(data))
    options, children = _fn(app, "render_social")(data, "alice_bob")
    points = options["series"][0]["data"]
    assert [(p["sets"], p["value"]) for p in points] == [
        (["Alice A"], 2),
        (["Bob B"], 2),
        (["Alice A", "Bob B"], 1),
    ]
    text = _text(children)
    assert "Alice A ∩ Bob B" in text
    assert "Shared Song" in text
