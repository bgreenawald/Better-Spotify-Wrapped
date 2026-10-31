"""App-shell callbacks: the filter panel and its summary, the URL, tab chrome and theme."""

from __future__ import annotations

from urllib.parse import parse_qs, urlencode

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


def build_url_search(tab: str | None, user: str | None, year: object) -> str:
    """The query string recording the current tab, user and year."""
    state = {"tab": tab, "user": user, "year": year}
    return "?" + urlencode({k: v for k, v in state.items() if v not in (None, "")})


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


def describe_data(tab: str | None, wrapped, trends, social, user, year) -> str:
    """A one-line account of what the active tab is showing."""
    if tab == "social":
        if not social:
            return ""
        if social.get("error"):
            return str(social["error"])
        counts = social.get("user_counts") or {}
        if not any(counts.values()):
            return "No plays match these filters for the selected users."
        return "Comparing " + ", ".join(f"{u} ({n:,} plays)" for u, n in counts.items())
    data = trends if tab == "trends" else wrapped
    if not data or "play_count" not in data:
        return ""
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
    # State), then written whenever the tab, user or year changes. Reading
    # search as an Input would make the two callbacks a cycle. The year is
    # applied by the year dropdown's own callback (callbacks/wrapped.py),
    # since only it knows which years the user has.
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

    @app.callback(
        Output("url", "search"),
        Input("main-tabs", "value"),
        Input("user-id-dropdown", "value"),
        Input("year-dropdown", "value"),
        prevent_initial_call=True,
    )
    def record_url_state(tab, user, year):
        return build_url_search(tab, user, year)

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

    @app.callback(
        [
            Output("theme-toggle", "checked"),
            Output("app-container", "className"),
            Output("theme-store", "data"),
        ],
        [
            Input("theme-store", "data"),
            Input("theme-toggle", "checked"),
        ],
        prevent_initial_call=False,
    )
    def handle_theme(theme_data, toggle_value):
        """Handle theme initialization and toggling.

        This callback manages both theme initialization from localStorage
        and theme toggling from the toggle switch, preventing callback conflicts.

        Args:
            theme_data (dict): Stored theme data from localStorage.
            toggle_value (bool): Current state of the theme toggle switch.

        Returns:
            tuple: Toggle value, theme class name, icon, and theme data to store.
        """
        ctx = dash.callback_context

        # Determine which input triggered the callback
        if not ctx.triggered:
            # Initial load - use stored theme data
            is_dark = theme_data.get("dark", False) if theme_data else False
        else:
            trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]

            if trigger_id == "theme-store":
                # Theme initialization from storage
                is_dark = theme_data.get("dark", False) if theme_data else False
            elif trigger_id == "theme-toggle":
                # Theme toggle from user interaction
                is_dark = toggle_value if toggle_value is not None else False
            else:
                # Fallback
                is_dark = False

        theme_class = "dark-theme" if is_dark else ""
        theme_store_data = {"dark": is_dark}

        return is_dark, theme_class, theme_store_data

    # Update Mantine provider theme for dmc components
    @app.callback(
        Output("mantine-provider", "forceColorScheme"),
        Output("mantine-provider", "theme"),
        Input("theme-store", "data"),
    )
    def set_mantine_theme(theme_data):
        is_dark = bool(theme_data and theme_data.get("dark"))
        scheme = "dark" if is_dark else "light"
        return scheme, {"primaryColor": "green"}
