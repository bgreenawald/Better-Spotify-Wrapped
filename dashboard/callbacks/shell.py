"""App-shell callbacks: the filter panel and its summary, the URL, tab chrome and theme."""

from __future__ import annotations

from urllib.parse import parse_qs

import dash
import pandas as pd
from dash import Dash, Input, Output, State, html

TABS = ("wrapped", "trends", "social")

# The global filters' defaults, restored by "Reset all filters". They match
# the `value=` each control is created with in components/filters.py.
FILTER_DEFAULTS = {
    "excluded-artists-filter-dropdown": [],
    "excluded-genres-filter-dropdown": [],
    "excluded-albums-filter-dropdown": [],
    "excluded-tracks-filter-dropdown": [],
    "exclude-december": True,
    "remove-incognito": True,
}


def parse_url_state(search: str | None) -> dict[str, str]:
    """Read `tab`, `user` and `year` from a query string like "?tab=trends&year=2023".

    Args:
        search: `dcc.Location.search`, with or without the leading "?".

    Returns:
        The keys present, each with its first value.
    """
    query = parse_qs((search or "").lstrip("?"))
    return {k: v[0] for k, v in query.items() if k in ("tab", "user", "year") and v}


# Keeps the address bar in step with the tab, user and year, so the page can
# be bookmarked or shared as it stands.
#
# It replaces the current history entry instead of pushing one. Writing
# `url.search` from a callback pushed an entry per change, but nothing applies
# a URL after the first load, so Back stepped through addresses that left the
# page untouched. Now Back leaves the dashboard, as it would any single page.
#
# `_dashprivate_pushstate` is the event dcc.Location listens for to re-read
# window.location; firing it keeps `url.search` current for callbacks that
# read it as State (the year dropdown's) without Location pushing anything.
SYNC_URL_JS = """
function (tab, user, year) {
    var params = new URLSearchParams();
    [["tab", tab], ["user", user], ["year", year]].forEach(function (pair) {
        if (pair[1] !== null && pair[1] !== undefined && pair[1] !== "") {
            params.set(pair[0], pair[1]);
        }
    });
    var search = "?" + params.toString();
    if (search !== window.location.search) {
        window.history.replaceState(
            window.history.state, "", window.location.pathname + search + window.location.hash
        );
        window.dispatchEvent(new CustomEvent("_dashprivate_pushstate"));
    }
    return window.dash_clientside.no_update;
}
"""


def describe_filters(
    exclude_december: bool,
    remove_incognito: bool,
    artists: list[str] | None,
    genres: list[str] | None,
    albums: list[str] | None,
    tracks: list[str] | None,
) -> list:
    """One chip per active global filter, for the always-visible summary.

    Returns:
        Chip components, or a single note that nothing is excluded.
    """
    chips = []
    if exclude_december:
        chips.append(html.Span("December excluded", className="filter-chip"))
    if remove_incognito:
        chips.append(html.Span("Private sessions hidden", className="filter-chip"))
    for noun, values in (
        ("artist", artists),
        ("genre", genres),
        ("album", albums),
        ("track", tracks),
    ):
        if values:
            label = f"{len(values)} {noun}{'s' if len(values) != 1 else ''} excluded"
            chips.append(html.Span(label, className="filter-chip", title=", ".join(values)))
    if not chips:
        return [html.Span("No filters: every listened play counts", className="filter-none")]
    return [html.Span("Filters:", className="filter-chips-label"), *chips]


def describe_data(tab: str | None, wrapped, trends, social, user=None, year=None) -> str:
    """A one-line account of what the active tab is showing.

    Args:
        tab: The active tab.
        wrapped: The Wrapped tab's store payload.
        trends: The Trends tab's store payload.
        social: The Social tab's store payload.
        user: The user dropdown's value, used only when the payload does not
            say whose plays it counted.
        year: The year dropdown's value, used likewise.

    A payload's own `user`/`year` win: the dropdowns may already have moved on
    to a selection whose data has not arrived, and the line must describe the
    numbers on screen.
    """
    if tab == "social":
        if not social:
            return ""
        if social.get("error"):
            return str(social["error"])
        counts = social.get("user_counts") or {}
        if not any(counts.values()):
            return "No plays match these filters for the selected users."
        labels = social.get("user_labels") or {}
        line = "Comparing " + ", ".join(
            f"{labels.get(u) or u} ({n:,} plays)" for u, n in counts.items()
        )
        return f"{line}. {social['notice']}" if social.get("notice") else line
    data = trends if tab == "trends" else wrapped
    if not data or "play_count" not in data:
        return ""
    # Trends records its filters, user included; Wrapped may name them outright.
    filters = data.get("filters") if isinstance(data.get("filters"), dict) else {}
    user = data.get("user") or filters.get("user_id") or user
    year = data.get("year") or year
    plays = int(data["play_count"])
    scope = f" in {year}" if tab != "trends" and year else ""
    if plays == 0:
        return f"No plays match these filters for {user}{scope}."
    return f"Showing {plays:,} plays for {user}{scope}."


def register(app: Dash, df: pd.DataFrame) -> None:
    """Register the collapse toggle, filter summary, URL state, tab chrome and theme.

    Args:
        app: Dash application instance.
        df: The startup bounds frame; its `user_id`s are the users a URL may name.
    """
    known_users = set(df["user_id"].astype(str)) if "user_id" in df.columns else set()

    @app.callback(
        Output("active-filters", "children"),
        Input("exclude-december", "value"),
        Input("remove-incognito", "value"),
        Input("excluded-artists-filter-dropdown", "value"),
        Input("excluded-genres-filter-dropdown", "value"),
        Input("excluded-albums-filter-dropdown", "value"),
        Input("excluded-tracks-filter-dropdown", "value"),
    )
    def summarize_filters(exclude_december, remove_incognito, artists, genres, albums, tracks):
        return describe_filters(exclude_december, remove_incognito, artists, genres, albums, tracks)

    @app.callback(
        [Output(component_id, "value") for component_id in FILTER_DEFAULTS],
        Input("reset-all-filters", "n_clicks"),
        prevent_initial_call=True,
    )
    def reset_all_filters(n_clicks):
        if not n_clicks:
            raise dash.exceptions.PreventUpdate
        return list(FILTER_DEFAULTS.values())

    @app.callback(
        Output("data-status", "children"),
        Input("main-tabs", "value"),
        Input("tab-1-data", "data"),
        Input("tab-2-data", "data"),
        Input("social-data", "data"),
        State("user-id-dropdown", "value"),
        State("year-dropdown", "value"),
    )
    def announce_data(tab, wrapped, trends, social, user, year):
        return describe_data(tab, wrapped, trends, social, user, year)

    # URL state. Read once on load (pathname never changes; search is a
    # State), then rewritten in the browser whenever the tab, user or year
    # changes (SYNC_URL_JS). The year is applied by the year dropdown's own
    # callback (callbacks/wrapped.py), since only it knows which years the
    # user has.
    @app.callback(
        Output("main-tabs", "value"),
        Output("user-id-dropdown", "value"),
        Input("url", "pathname"),
        State("url", "search"),
    )
    def apply_url_state(_pathname, search):
        state = parse_url_state(search)
        tab = state.get("tab")
        user = state.get("user")
        return (
            tab if tab in TABS else dash.no_update,
            user if user in known_users else dash.no_update,
        )

    # No Output: the browser's address bar is the thing written. It waits for
    # the first change rather than running on load, so a URL being applied is
    # not overwritten with the defaults it is about to replace.
    app.clientside_callback(
        SYNC_URL_JS,
        Input("main-tabs", "value"),
        Input("user-id-dropdown", "value"),
        Input("year-dropdown", "value"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("collapse", "is_open"),
        [Input("collapse-button", "n_clicks")],
        [State("collapse", "is_open")],
    )
    def toggle_collapse(n_clicks: int, is_open: bool) -> bool:
        """Toggle a collapsible UI component.

        Args:
            n_clicks (int): Number of times the toggle button was clicked.
            is_open (bool): Current open/closed state.

        Returns:
            bool: New open/closed state.
        """
        if n_clicks:
            return not is_open
        return is_open

    # Disable global single-user selector on Social tab
    @app.callback(
        Output("user-id-dropdown", "disabled"),
        Input("main-tabs", "value"),
    )
    def disable_user_dropdown_on_social(tab_value: str):
        return tab_value == "social"

    # Theme. Both callbacks run in the browser (assets/theme_clientside.js), so
    # switching costs no request and `theme-store` is never a server-callback
    # input. That script also applies the stored theme to <body> as it loads,
    # before Dash renders, so a dark-mode user does not see a light page first.
    app.clientside_callback(
        dash.ClientsideFunction(namespace="theme", function_name="sync"),
        Output("theme-toggle", "checked"),
        Output("app-container", "className"),
        Output("theme-store", "data"),
        Output("mantine-provider", "forceColorScheme"),
        Input("theme-store", "data"),
        Input("theme-toggle", "checked"),
    )

    # Keep the filter-panel button's accessible state in step with the panel.
    app.clientside_callback(
        dash.ClientsideFunction(namespace="shell", function_name="describe_collapse_button"),
        Output("collapse-button", "aria-expanded"),
        Output("collapse-button", "aria-label"),
        Input("collapse", "is_open"),
    )
