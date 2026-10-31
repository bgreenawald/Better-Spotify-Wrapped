"""Tests for the app-shell helpers: URL state, the filter summary and the reset."""

from __future__ import annotations

from dashboard.callbacks.shell import (
    FILTER_DEFAULTS,
    build_url_search,
    describe_data,
    describe_filters,
    parse_url_state,
)
from dashboard.components.filters import create_global_settings


def test_url_state_round_trips() -> None:
    search = build_url_search("trends", "ben.greenawald", 2023)
    assert search == "?tab=trends&user=ben.greenawald&year=2023"
    assert parse_url_state(search) == {"tab": "trends", "user": "ben.greenawald", "year": "2023"}


def test_url_state_ignores_unknown_and_missing_keys() -> None:
    assert parse_url_state("?evil=1&tab=social") == {"tab": "social"}
    assert parse_url_state("") == {}
    assert parse_url_state(None) == {}
    assert build_url_search("wrapped", None, None) == "?tab=wrapped"


def _text(children) -> list[str]:
    return [c.children for c in children]


def test_filter_summary_names_each_active_filter() -> None:
    chips = describe_filters(True, True, ["A", "B"], [], None, ["Song"])
    assert _text(chips) == [
        "Filters:",
        "December excluded",
        "Private sessions hidden",
        "2 artists excluded",
        "1 track excluded",
    ]
    # The excluded names are available on hover.
    assert chips[3].title == "A, B"


def test_filter_summary_says_when_nothing_is_excluded() -> None:
    assert _text(describe_filters(False, False, [], [], [], [])) == [
        "No filters: every listened play counts"
    ]


def test_reset_defaults_match_the_controls() -> None:
    """Reset must restore what the controls are created with, not a guess."""
    created: dict[str, object] = {}

    def walk(node) -> None:
        if getattr(node, "id", None) in FILTER_DEFAULTS:
            created[node.id] = getattr(node, "value", None)
        children = getattr(node, "children", None)
        for child in children if isinstance(children, list) else [children]:
            if child is not None and not isinstance(child, str):
                walk(child)

    walk(create_global_settings())
    expected = {k: (v if v != [] else None) for k, v in FILTER_DEFAULTS.items()}
    assert created == expected


def test_data_status_messages() -> None:
    assert describe_data("wrapped", {"play_count": 4312}, None, None, "ben", 2023) == (
        "Showing 4,312 plays for ben in 2023."
    )
    assert describe_data("trends", None, {"play_count": 0}, None, "ben", 2023) == (
        "No plays match these filters for ben."
    )
    assert describe_data("social", None, None, {"error": "Select 2–3 users"}, None, None) == (
        "Select 2–3 users"
    )
    social = {"user_counts": {"a": 10, "b": 1200}}
    assert describe_data("social", None, None, social, None, None) == (
        "Comparing a (10 plays), b (1,200 plays)"
    )
