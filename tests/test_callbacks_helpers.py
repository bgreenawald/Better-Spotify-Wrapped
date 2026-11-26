"""Tests for the callbacks' shared helpers (dashboard/callbacks/helpers.py)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from dash import Dash

from dashboard.callbacks.helpers import (
    chart_fn,
    compute_left_margin,
    empty_chart,
    fmt_genres,
    month_categories,
    register_highcharts_renderer,
    truncate_label,
    wrap_or_truncate_labels,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (["rock", "pop"], "rock, pop"),
        (("rock",), "rock"),
        (np.array(["rock", "jazz"]), "rock, jazz"),
        ([], ""),
        ("indie rock", "indie rock"),
        (None, ""),
        (float("nan"), ""),
        (pd.NA, ""),
        (3, "3"),
    ],
)
def test_fmt_genres(value, expected: str) -> None:
    assert fmt_genres(value) == expected


def test_month_categories_fill_silent_months() -> None:
    months = pd.Series(["2024-11", "2025-02", "2024-11"])
    assert month_categories(months) == ["2024-11", "2024-12", "2025-01", "2025-02"]


def test_month_categories_accept_periods_and_ignore_missing() -> None:
    months = pd.Series([pd.Period("2024-03", freq="M"), None, pd.Period("2024-01", freq="M")])
    assert month_categories(months) == ["2024-01", "2024-02", "2024-03"]


def test_month_categories_of_nothing_is_empty() -> None:
    assert month_categories(pd.Series([], dtype=object)) == []
    assert month_categories(pd.Series([None, " "])) == []


def test_month_categories_keep_labels_they_cannot_parse() -> None:
    assert month_categories(pd.Series(["later", "earlier"])) == ["earlier", "later"]


def test_empty_chart_shows_its_message_and_no_series() -> None:
    options = empty_chart("Nothing here")
    assert options["title"]["text"] == "Nothing here"
    assert options["series"] == []
    assert options["xAxis"] == {"visible": False}
    json.dumps(options)  # must be sendable as it is


def test_chart_fn_is_a_marker_not_source() -> None:
    assert chart_fn("topTrackTooltip") == {"__chartFn": "topTrackTooltip"}


def test_truncate_label() -> None:
    assert truncate_label("short") == "short"
    assert truncate_label("x" * 28) == "x" * 28
    cut = truncate_label("x" * 29)
    assert cut == "x" * 27 + "…"
    assert len(cut) == 28
    assert truncate_label(12345, max_len=4) == "123…"


def test_wrap_or_truncate_labels_handles_each_label() -> None:
    assert wrap_or_truncate_labels(["a", "y" * 40]) == ["a", "y" * 27 + "…"]


def test_left_margin_grows_with_the_longest_label_within_bounds() -> None:
    assert compute_left_margin([]) == 110
    assert compute_left_margin(["ab"]) == 110
    assert compute_left_margin(["x" * 25]) == 8 + 25 * 6
    assert compute_left_margin(["x" * 200]) == 210


def _clientside(app: Dash, container_id: str) -> dict:
    return app.callback_map[f"{container_id}.children"]


def test_renderer_wires_options_theme_and_tab_to_the_container() -> None:
    app = Dash(__name__)
    register_highcharts_renderer(app, "c-container", "c-options")

    cb = _clientside(app, "c-container")
    assert [(i["id"], i["property"]) for i in cb["inputs"]] == [
        ("theme-store", "data"),
        ("c-options", "data"),
        ("main-tabs", "value"),
    ]
    assert [(s["id"], s["property"]) for s in cb["state"]] == [("c-container", "id")]
    # Clientside: there is no server function to call.
    assert getattr(cb.get("callback"), "__wrapped__", None) is None


def test_trends_charts_also_redraw_when_their_container_is_remounted() -> None:
    app = Dash(__name__)
    register_highcharts_renderer(app, "t-container", "t-options", rerender_on_tab_content=True)

    inputs = [(i["id"], i["property"]) for i in _clientside(app, "t-container")["inputs"]]
    assert inputs[-1] == ("tab-2-content", "children")
    assert len(inputs) == 4


def test_renderer_function_can_be_overridden() -> None:
    app = Dash(__name__)
    register_highcharts_renderer(app, "v-container", "v-options", function_name="render_venn")

    registered = [c for c in app._callback_list if c["output"] == "v-container.children"]
    assert registered[0]["clientside_function"] == {
        "namespace": "highcharts",
        "function_name": "render_venn",
    }
