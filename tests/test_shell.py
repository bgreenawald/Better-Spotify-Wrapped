"""Tests for the app-shell helpers: URL state, the filter summary and the reset."""

from __future__ import annotations

from dashboard.callbacks.shell import (
    FILTER_DEFAULTS,
    SYNC_URL_JS,
    describe_data,
    describe_filters,
    parse_url_state,
)
from dashboard.components.filters import create_global_settings


def test_url_state_reads_tab_user_and_year() -> None:
    assert parse_url_state("?tab=trends&user=alice&year=2023") == {
        "tab": "trends",
        "user": "alice",
        "year": "2023",
    }
    # The leading "?" is optional, and a repeated key keeps its first value.
    assert parse_url_state("tab=social&tab=trends") == {"tab": "social"}


def test_url_state_ignores_unknown_and_missing_keys() -> None:
    assert parse_url_state("?evil=1&tab=social") == {"tab": "social"}
    assert parse_url_state("?tab=&year=2023") == {"year": "2023"}
    assert parse_url_state("") == {}
    assert parse_url_state(None) == {}


def test_url_sync_replaces_history_instead_of_pushing() -> None:
    """Nothing re-applies a URL after load, so Back must not step through them."""
    assert "replaceState" in SYNC_URL_JS
    assert "pushState(" not in SYNC_URL_JS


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
    assert describe_data("wrapped", {"play_count": 4312}, None, None, "alice", 2023) == (
        "Showing 4,312 plays for alice in 2023."
    )
    assert describe_data("trends", None, {"play_count": 0}, None, "alice", 2023) == (
        "No plays match these filters for alice."
    )
    assert describe_data("social", None, None, {"error": "Select 2–3 users"}, None, None) == (
        "Select 2–3 users"
    )
    social = {"user_counts": {"a": 10, "b": 1200}}
    assert describe_data("social", None, None, social, None, None) == (
        "Comparing a (10 plays), b (1,200 plays)"
    )


def test_data_status_describes_the_payload_not_the_dropdowns() -> None:
    """The dropdowns can be ahead of the data; the line must match the numbers shown."""
    wrapped = {"play_count": 10, "user": "alice", "year": 2022}
    assert describe_data("wrapped", wrapped, None, None, "bob", 2024) == (
        "Showing 10 plays for alice in 2022."
    )
    trends = {"play_count": 0, "filters": {"user_id": "carol"}}
    assert describe_data("trends", None, trends, None, "bob", 2024) == (
        "No plays match these filters for carol."
    )


def test_data_status_for_social_uses_labels_and_notice() -> None:
    social = {
        "user_counts": {"u1": 5, "u2": 7},
        "user_labels": {"u1": "Alice", "u2": "Bob"},
        "notice": "4 users are selected.",
    }
    assert describe_data("social", None, None, social) == (
        "Comparing Alice (5 plays), Bob (7 plays). 4 users are selected."
    )
    assert describe_data("social", None, None, {"user_counts": {"u1": 0, "u2": 0}}) == (
        "No plays match these filters for the selected users."
    )
    assert describe_data("social", None, None, None) == ""
