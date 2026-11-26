import dash_bootstrap_components as dbc
import dash_mantine_components as dmc  # type: ignore
import pandas as pd
from dash import dcc, html
from dash.development.base_component import Component

from dashboard.components.filters import (
    create_active_filters_bar,
    create_global_settings,
    create_social_date_range_filter,
    create_trend_filters_section,
    create_wrapped_filters_section,
    info_label,
)
from dashboard.components.graphs import (
    LOADING_OVERLAY_STYLE,
    chart_loading,
    create_graphs_section_tab_one,
)


def _data_loading(children: list, targets: dict[str, str]) -> Component:
    """Dim a tab's content and show a spinner while its data store is computed.

    The slow step on every tab is the DuckDB query that fills the tab's data
    store, not the chart callbacks that read it. `dcc.Loading` only reacts to
    components *inside* it, so the store is placed in `children` and named in
    `targets`; the charts' own loaders stay responsible for their options.

    Args:
        children: The store(s) and the content they feed.
        targets: `{component id: prop}` whose updates show the spinner.

    Returns:
        The loader. Its spinner is fixed mid-viewport (`.tab-loader`), since
        the content it covers is usually taller than the window.
    """
    return dcc.Loading(
        children=children,
        target_components=targets,
        # A cached result returns at once; do not flash for it.
        delay_show=200,
        overlay_style=LOADING_OVERLAY_STYLE,
        custom_spinner=html.Div(
            className="tab-loader", role="status", **{"aria-label": "Loading data"}
        ),
    )


def _create_user_selector(df: pd.DataFrame) -> Component:
    users = sorted(df.get("user_id", pd.Series(dtype=str)).dropna().unique())
    default_user = users[0] if users else None
    return html.Div(
        [
            html.Label("User", htmlFor="user-id-dropdown", className="filter-label"),
            dcc.Dropdown(
                id="user-id-dropdown",
                options=[{"label": u, "value": u} for u in users],
                value=default_user,
                clearable=False,
                placeholder="Select user…",
                persistence=True,
                persistence_type="local",
                className="dropdown",
            ),
        ],
        className="user-selector",
        style={"minWidth": "240px", "marginBottom": "30px"},
    )


def _create_social_user_selector(df: pd.DataFrame) -> Component:
    users = sorted(df.get("user_id", pd.Series(dtype=str)).dropna().unique())
    return html.Div(
        [
            html.Label(
                "Select Users (2–3)",
                htmlFor="social-users-dropdown",
                className="filter-label",
            ),
            dcc.Dropdown(
                id="social-users-dropdown",
                options=[{"label": u, "value": u} for u in users],
                value=[],
                multi=True,
                placeholder="Choose users to compare…",
                persistence=True,
                persistence_type="local",
                className="dropdown",
            ),
        ],
        className="filter-item",
    )


def create_layout(df: pd.DataFrame) -> Component:
    """Generate the main dashboard layout.

    The layout includes a header, a global settings panel, the active-filter
    bar, and three tabs: Wrapped, Trends and Social.

    Args:
        df (pd.DataFrame): User listening history DataFrame.

    Returns:
        Component: Dash HTML component for the dashboard layout.
    """
    return html.Div(
        [
            html.Div(
                [
                    # Store for theme state
                    dcc.Store(id="theme-store", storage_type="local"),
                    # Tab, user and year in the query string, so a view can
                    # be bookmarked or shared (see callbacks/shell.py).
                    dcc.Location(id="url", refresh=False),
                    # Header
                    html.Div(
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.H1(
                                            "Slopify Wrapped",
                                            className="dashboard-title",
                                        ),
                                        html.Div(
                                            [
                                                # Theme toggle
                                                dmc.Switch(
                                                    id="theme-toggle",
                                                    checked=False,
                                                    size="md",
                                                    color="green",
                                                    # checked == dark, so the ON
                                                    # label is the moon. These were
                                                    # the wrong way round: the sun
                                                    # showed while dark was active.
                                                    onLabel="🌙",
                                                    offLabel="☀️",
                                                    className="theme-toggle-switch",
                                                    persistence=True,
                                                    persistence_type="local",
                                                    # Icon-only control; name it for
                                                    # screen readers.
                                                    **{"aria-label": "Toggle dark mode"},
                                                ),
                                                # Global settings hamburger toggle (moved into header)
                                                # html.Button rather than
                                                # dbc.Button: dbc validates its
                                                # props and rejects aria-*, and
                                                # this control is icon-only, so it
                                                # needs an accessible name. The
                                                # Bootstrap classes keep the
                                                # styling identical.
                                                html.Button(
                                                    html.Span("☰", **{"aria-hidden": "true"}),
                                                    id="collapse-button",
                                                    title="Global settings",
                                                    className=(
                                                        "btn btn-light btn-sm "
                                                        "header-settings-button"
                                                    ),
                                                    n_clicks=0,
                                                    **{
                                                        # Both kept in step with
                                                        # the panel by a clientside
                                                        # callback (shell.py).
                                                        "aria-label": "Show global filters",
                                                        "aria-expanded": "false",
                                                        "aria-controls": "collapse",
                                                    },
                                                ),
                                            ],
                                            className="theme-toggle-container",
                                        ),
                                    ],
                                    className="header-content",
                                ),
                            ],
                            className="container",
                        ),
                        className="dashboard-header",
                    ),
                    # Global settings collapsible panel
                    html.Div(
                        [
                            dbc.Collapse(
                                dbc.Card(
                                    dbc.CardBody(
                                        [
                                            _create_user_selector(df),
                                            create_global_settings(),
                                        ]
                                    )
                                ),
                                id="collapse",
                                is_open=False,
                            ),
                        ],
                        className="global-settings-container",
                    ),
                    html.Div(create_active_filters_bar(), className="container"),
                    # Main content tabs
                    dcc.Tabs(
                        id="main-tabs",
                        value="wrapped",
                        children=[
                            dcc.Tab(
                                label="🎁 Wrapped",
                                value="wrapped",
                                children=[create_tab_one_layout(df)],
                            ),
                            dcc.Tab(
                                label="📈 Trends",
                                value="trends",
                                children=[create_tab_two_layout(df)],
                            ),
                            dcc.Tab(
                                label="👥 Social",
                                value="social",
                                children=[create_tab_social_layout(df)],
                            ),
                        ],
                    ),
                ],
                id="app-container",
                className="",
            )
        ]
    )


def create_tab_one_layout(df: pd.DataFrame) -> Component:
    """Create the layout for the 'Wrapped' tab.

    This includes filters, graphs, detailed stats, and a daily heatmap.

    Args:
        df (pd.DataFrame): User listening history DataFrame.

    Returns:
        Component: Dash HTML component for the Wrapped tab.
    """
    return html.Div(
        [
            # Filters section
            html.Div(
                create_wrapped_filters_section(df),
                className="card",
            ),
            # Everything fed by tab-1-data, with the store itself, so the
            # spinner shows while the query behind it runs.
            _data_loading(
                [
                    dcc.Store(id="tab-1-data"),
                    # Each graph also has its own loader for its options.
                    create_graphs_section_tab_one(),
                    # Detailed statistics
                    html.Div(
                        [
                            html.H3(
                                "Detailed Statistics",
                                className="card-title",
                            ),
                            html.Div(id="detailed-stats"),
                        ],
                        className="card",
                    ),
                    # Most-played song per day (a Highcharts line chart; the
                    # ids keep their original "heatmap" name).
                    html.Div(
                        [
                            html.H3(
                                "Daily Song Plays Over Time",
                                className="card-title",
                            ),
                            chart_loading(
                                "daily-song-heatmap-options",
                                "daily-song-heatmap-container",
                                420,
                            ),
                        ],
                        className="card",
                    ),
                ],
                {"tab-1-data": "data"},
            ),
        ],
        className="container",
    )


def create_tab_two_layout(
    df: pd.DataFrame,
) -> Component:
    """Create the layout for the 'Trends' tab.

    This includes filters, several trend graphs (listening, genres,
    artists, tracks), and a hidden store for intermediate data.

    Args:
        df (pd.DataFrame): User listening history DataFrame.

    Returns:
        Component: Dash HTML component for the Trends tab.
    """
    return html.Div(
        [
            # Trend filters
            html.Div(
                create_trend_filters_section(df),
                className="card",
            ),
            # Chart selector for Trends tab
            html.Div(
                [
                    html.H3("Select Chart", className="card-title"),
                    dcc.RadioItems(
                        id="tab-2-chart-selector",
                        options=[
                            {"label": "Listening Over Time", "value": "listening"},
                            {"label": "Genres Over Time", "value": "genres"},
                            {"label": "Artists Over Time", "value": "artists"},
                            {"label": "Tracks Over Time", "value": "tracks"},
                        ],
                        value="listening",
                        className="radio-group",
                        inputClassName="radio-pill",
                        labelClassName="radio-pill-label",
                        persistence=True,
                        persistence_type="local",
                    ),
                ],
                className="card",
            ),
            # The selected chart's section and the store its data comes from.
            # The spinner shows while either is being produced; the section's
            # own loaders cover its chart and table.
            _data_loading(
                [dcc.Store(id="tab-2-data"), html.Div(id="tab-2-content")],
                {"tab-2-data": "data", "tab-2-content": "children"},
            ),
            # Store cached genre options to avoid recompute
            dcc.Store(id="genre-options-store"),
            # Store for genre hide-level0 toggle (to avoid referencing
            # dynamic controls as Inputs/State in other callbacks)
            dcc.Store(id="genre-hide-level0-store"),
        ],
        className="container",
    )


def create_tab_social_layout(df: pd.DataFrame) -> Component:
    """Create layout for the Social tab (multi-user comparison via Venn).

    Contains: local date range, user multiselect, mode radio, venn display, and details.
    """
    return html.Div(
        [
            html.Div(
                [
                    html.H3("Filters", className="card-title"),
                    html.Div(
                        [
                            _create_social_user_selector(df),
                            # Local date range (independent of Trends tab)
                            create_social_date_range_filter(df),
                            html.Div(
                                [
                                    html.Label(
                                        "Mode", htmlFor="social-mode", className="filter-label"
                                    ),
                                    dcc.RadioItems(
                                        id="social-mode",
                                        options=[
                                            {"label": "Tracks", "value": "tracks"},
                                            {"label": "Artists", "value": "artists"},
                                            {"label": "Genres", "value": "genres"},
                                        ],
                                        value="tracks",
                                        className="radio-group",
                                        inputClassName="radio-pill",
                                        labelClassName="radio-pill-label",
                                        persistence=True,
                                        persistence_type="local",
                                    ),
                                ],
                                className="filter-item",
                            ),
                            html.Div(
                                [
                                    info_label(
                                        "Exclude Parent Genres (Level 0)",
                                        "hide_level0",
                                        html_for="social-genre-hide-level0-radio",
                                    ),
                                    dcc.RadioItems(
                                        id="social-genre-hide-level0-radio",
                                        options=[
                                            {"label": "Yes", "value": True},
                                            {"label": "No", "value": False},
                                        ],
                                        value=False,
                                        className="radio-group",
                                        inputClassName="radio-pill",
                                        labelClassName="radio-pill-label",
                                        persistence=True,
                                        persistence_type="local",
                                    ),
                                ],
                                className="filter-item",
                                id="social-genre-hide-level0-container",
                            ),
                        ],
                        className="filters-section",
                    ),
                ],
                className="card",
            ),
            # Content
            html.Div(
                [
                    html.H3("Comparison", className="card-title"),
                    # social-data (the slow comparison query) and the Venn
                    # options built from it both sit inside the loader, so it
                    # spins for either.
                    dcc.Loading(
                        children=[
                            dcc.Store(id="social-data"),
                            dcc.Store(id="social-venn-options"),
                            html.Div(
                                id="social-venn-container",
                                children=html.Div(id="social-venn-container-root"),
                                style={"minHeight": "360px"},
                            ),
                        ],
                        delay_show=150,
                        overlay_style=LOADING_OVERLAY_STYLE,
                        type="default",
                    ),
                    html.Div(id="social-region-lists"),
                ],
                className="card",
            ),
            # Store for selected region (to filter lists)
            dcc.Store(id="social-selected-region"),
        ],
        className="container",
    )
