from datetime import date

import dash_mantine_components as dmc  # type: ignore
import pandas as pd
from dash import dcc, html

# Explanations for controls and options whose meaning is not obvious from the
# label alone. Shown as hover tooltips, and as the accessible description.
HELP = {
    "hide_level0": (
        "Hide the broad top-level genres (Rock, Pop, ...) so the narrower genres "
        "beneath them are compared instead."
    ),
    "genre_percentage": (
        "Each genre's share of the month's genre-tagged plays. A play counts once per "
        "genre on its artist, so this is a share of tags, not of plays."
    ),
    "artist_percentage": "Each artist's share of all plays that month.",
    "track_percentage": "Each track's share of all plays that month.",
    "unique_tracks": "Distinct recordings of the artist played that month.",
    "avg_hours_per_day": (
        "Listening hours divided by the days of that month inside the selected "
        "range, including days without listening."
    ),
}


def info_label(text: str, help_key: str, html_for: str | None = None) -> html.Label:
    """A filter label carrying an explanation as a tooltip.

    The explanation is on the label itself (`title`) and on a visible "ⓘ"
    marker, so it is discoverable by hover and announced by screen readers.

    Args:
        text: The label text.
        help_key: Key into `HELP`.
        html_for: Id of the control the label names.

    Returns:
        The label.
    """
    tip = HELP[help_key]
    props = {"htmlFor": html_for} if html_for else {}
    return html.Label(
        [text, html.Span(" ⓘ", className="info-icon", title=tip, **{"aria-label": tip})],
        className="filter-label",
        title=tip,
        **props,
    )


def help_option(label: str, value: object, help_key: str) -> dict:
    """A radio option whose label shows `HELP[help_key]` on hover."""
    return {"label": html.Span(label, title=HELP[help_key]), "value": value}


def create_year_dropdown(df: pd.DataFrame) -> html.Div:
    """Create a dropdown for selecting a year from DataFrame timestamps.

    Args:
        df (pd.DataFrame): DataFrame containing a 'ts' datetime column.

    Returns:
        html.Div: Div containing the year selection dropdown.
    """
    years = sorted(df["ts"].dt.year.unique())
    return html.Div(
        [
            html.Label(
                "Select Year",
                className="filter-label",
                htmlFor="year-dropdown",
            ),
            dcc.Dropdown(
                id="year-dropdown",
                options=[{"label": str(year), "value": year} for year in years],
                value=years[-1] if years else None,
                placeholder="Select year…",
                clearable=False,
                persistence=True,
                persistence_type="local",
                className="dropdown",
            ),
        ],
        className="filter-item",
    )


def create_wrapped_filters_section(df: pd.DataFrame) -> html.Div:
    """Wrap the year dropdown in a titled filters section.

    Args:
        df (pd.DataFrame): DataFrame used to generate filters.

    Returns:
        html.Div: Div containing a Filters title and section.
    """
    return html.Div(
        [
            html.H3("Filters", className="card-title"),
            html.Div([create_year_dropdown(df)], className="filters-section"),
        ]
    )


def create_active_filters_bar() -> html.Div:
    """The always-visible summary of the global filters, with a reset.

    The global filters live in a collapsed panel and two of them default to
    on, so without this every chart silently dropped December and private
    sessions with nothing on screen saying so.

    Both text regions are `role="status"` live regions: screen readers
    announce a filter change and what the reload found (including "no plays
    match"), which a chart redrawing silently does not convey.
    """
    return html.Div(
        [
            html.Div(
                id="active-filters",
                className="active-filters",
                role="status",
                **{"aria-live": "polite", "aria-label": "Active filters"},
            ),
            html.Div(
                id="data-status",
                className="data-status",
                role="status",
                **{"aria-live": "polite"},
            ),
            html.Button(
                "Reset all filters",
                id="reset-all-filters",
                className="reset-button",
                n_clicks=0,
                title="Clear every exclusion and restore the default December and "
                "private-session settings",
            ),
        ],
        className="active-filters-bar",
    )


def create_global_settings() -> html.Div:
    """Generate global settings filters for exclusions and toggles.
    Returns:
        html.Div: Div containing exclusion dropdowns and radio items.
    """
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Select Excluded Artists",
                                className="filter-label",
                                htmlFor="excluded-artists-filter-dropdown",
                            ),
                            dcc.Dropdown(
                                id="excluded-artists-filter-dropdown",
                                # Options populated via server-side search callback
                                options=[],
                                multi=True,
                                placeholder="Type at least 3 characters to search artists…",
                                persistence=True,
                                persistence_type="local",
                                className="dropdown",
                            ),
                        ],
                        className="filter-item",
                    ),
                    html.Div(
                        [
                            html.Label(
                                "Select Excluded Genres",
                                className="filter-label",
                                htmlFor="excluded-genres-filter-dropdown",
                            ),
                            dcc.Dropdown(
                                id="excluded-genres-filter-dropdown",
                                # Options populated via server-side search callback
                                options=[],
                                multi=True,
                                placeholder="Type at least 3 characters to search genres…",
                                persistence=True,
                                persistence_type="local",
                                className="dropdown",
                            ),
                        ],
                        className="filter-item",
                    ),
                ],
                className="filters-section",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Select Excluded Albums",
                                className="filter-label",
                                htmlFor="excluded-albums-filter-dropdown",
                            ),
                            dcc.Dropdown(
                                id="excluded-albums-filter-dropdown",
                                # Options populated via server-side search callback
                                options=[],
                                multi=True,
                                placeholder="Type at least 3 characters to search albums…",
                                persistence=True,
                                persistence_type="local",
                                className="dropdown",
                            ),
                        ],
                        className="filter-item",
                    ),
                    html.Div(
                        [
                            html.Label(
                                "Select Excluded Tracks",
                                className="filter-label",
                                htmlFor="excluded-tracks-filter-dropdown",
                            ),
                            dcc.Dropdown(
                                id="excluded-tracks-filter-dropdown",
                                # Options populated via server-side search callback
                                options=[],
                                multi=True,
                                placeholder="Type at least 3 characters to search tracks…",
                                persistence=True,
                                persistence_type="local",
                                className="dropdown",
                            ),
                        ],
                        className="filter-item",
                    ),
                ],
                className="filters-section",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Exclude December (holiday-music skew)",
                                className="filter-label",
                                htmlFor="exclude-december",
                                title=(
                                    "December is dominated by holiday music, which "
                                    "distorts yearly top lists. On by default."
                                ),
                            ),
                            dcc.RadioItems(
                                id="exclude-december",
                                options=[
                                    {"label": "Yes", "value": True},
                                    {"label": "No", "value": False},
                                ],
                                value=True,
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
                            html.Label(
                                "Hide private-session plays",
                                className="filter-label",
                                htmlFor="remove-incognito",
                                title=(
                                    "Plays recorded during a Spotify private session. "
                                    "Hidden by default."
                                ),
                            ),
                            dcc.RadioItems(
                                id="remove-incognito",
                                options=[
                                    {"label": "Yes", "value": True},
                                    {"label": "No", "value": False},
                                ],
                                value=True,
                                className="radio-group",
                                inputClassName="radio-pill",
                                labelClassName="radio-pill-label",
                                persistence=True,
                                persistence_type="local",
                            ),
                        ],
                        className="filter-item",
                    ),
                ],
                className="filters-section",
            ),
        ]
    )


def create_year_range_filter(df: pd.DataFrame) -> html.Div:
    """Create a date range picker based on min/max dates in the DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing a 'ts' datetime column.

    Returns:
        html.Div: Div containing a date picker range and reset button.
    """
    # An empty database has no plays, so min/max are NaT. `NaT.date()` returns
    # NaT, which the date picker cannot serialise; fall back to today, as the
    # Social filter does.
    coerced_ts = pd.to_datetime(df["ts"], errors="coerce")
    min_ts = coerced_ts.min()
    max_ts = coerced_ts.max()
    start_date = date.today() if pd.isna(min_ts) else min_ts.date()
    end_date = date.today() if pd.isna(max_ts) else max_ts.date()

    children: list = [
        html.Label("Select Date Range", htmlFor="date-range-mc", className="filter-label")
    ]

    # Mantine v2 DatePickerInput in range mode (dropdown opens/closes)
    children.append(
        dmc.DatePickerInput(
            id="date-range-mc",
            type="range",
            value=[start_date, end_date],
            minDate=start_date,
            maxDate=end_date,
            allowSingleDateInRange=True,
            numberOfColumns=2,
            firstDayOfWeek=1,
            size="sm",
            variant="filled",
            popoverProps={
                "withinPortal": True,
                "zIndex": 4000,
                "position": "bottom-start",
                "offset": 8,
            },
            persistence=True,
            persistence_type="local",
        )
    )
    # Preset chips
    children.append(
        dmc.SegmentedControl(
            id="date-range-preset",
            data=[
                {"label": "Last 60d", "value": "60d"},
                {"label": "YTD", "value": "ytd"},
                {"label": "Last 2y", "value": "2y"},
                {"label": "Last 5y", "value": "5y"},
                {"label": "All", "value": "all"},
                {"label": "Custom", "value": "custom"},
            ],
            value="custom",
            size="xs",
            radius="xl",
            persistence=True,
            persistence_type="local",
            style={"marginTop": "8px"},
        )
    )

    # Inline reset
    children.append(
        html.Button(
            "Reset Date Range",
            id="reset-date-range",
            className="reset-button",
            n_clicks=0,
        )
    )

    # Track how the date range was changed (preset/reset/manual)
    children.append(dcc.Store(id="date-range-source", storage_type="memory"))

    return html.Div(children, className="filter-item")


def create_social_date_range_filter(df: pd.DataFrame) -> html.Div:
    """Create Social tab date range filter (Mantine + presets).

    Uses separate component IDs to avoid collisions with the Trends tab.
    """
    coerced_ts = pd.to_datetime(df["ts"], errors="coerce")
    min_ts = coerced_ts.min()
    max_ts = coerced_ts.max()
    start_date = date.today() if pd.isna(min_ts) else min_ts.date()
    end_date = date.today() if pd.isna(max_ts) else max_ts.date()

    children: list = [
        html.Label("Select Date Range", htmlFor="social-date-range-mc", className="filter-label")
    ]

    children.append(
        dmc.DatePickerInput(
            id="social-date-range-mc",
            type="range",
            value=[start_date, end_date],
            minDate=start_date,
            maxDate=end_date,
            allowSingleDateInRange=True,
            numberOfColumns=2,
            firstDayOfWeek=1,
            size="sm",
            variant="filled",
            popoverProps={
                "withinPortal": True,
                "zIndex": 4000,
                "position": "bottom-start",
                "offset": 8,
            },
            persistence=True,
            persistence_type="local",
        )
    )
    children.append(
        dmc.SegmentedControl(
            id="social-date-range-preset",
            data=[
                {"label": "Last 60d", "value": "60d"},
                {"label": "YTD", "value": "ytd"},
                {"label": "Last 2y", "value": "2y"},
                {"label": "Last 5y", "value": "5y"},
                {"label": "All", "value": "all"},
                {"label": "Custom", "value": "custom"},
            ],
            value="custom",
            size="xs",
            radius="xl",
            persistence=True,
            persistence_type="local",
            style={"marginTop": "8px"},
        )
    )
    children.append(
        html.Button(
            "Reset Date Range",
            id="social-reset-date-range",
            className="reset-button",
            n_clicks=0,
        )
    )
    children.append(dcc.Store(id="social-date-range-source", storage_type="memory"))

    return html.Div(children, className="filter-item")


def create_genre_trends_layout(_df: pd.DataFrame) -> html.Div:
    """Create the layout for the genre trends analysis section.

    Args:
        df (pd.DataFrame): DataFrame of play history.

    Returns:
        html.Div: Div containing genre filters and sliders.
    """
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Select Genres",
                                className="filter-label",
                                htmlFor="genre-filter-dropdown",
                            ),
                            dcc.Dropdown(
                                id="genre-filter-dropdown",
                                # Options are populated dynamically from tab-2-data
                                options=[],
                                multi=True,
                                placeholder="Filter genres…",
                                persistence=True,
                                persistence_type="local",
                                className="dropdown",
                            ),
                        ],
                        className="filter-item",
                    ),
                    html.Div(
                        [
                            info_label(
                                "Exclude Parent Genres (Level 0)",
                                "hide_level0",
                                html_for="genre-hide-level0-radio",
                            ),
                            dcc.RadioItems(
                                id="genre-hide-level0-radio",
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
                    ),
                ],
                className="filters-section",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Number of Top Genres",
                                className="filter-label",
                                htmlFor="top-genres-slider",
                            ),
                            dcc.Slider(
                                id="top-genres-slider",
                                min=3,
                                max=15,
                                step=1,
                                value=5,
                                marks={i: str(i) for i in range(3, 16, 3)},
                                className="slider",
                                persistence=True,
                                persistence_type="local",
                            ),
                        ],
                        className="filter-item",
                    ),
                    html.Div(
                        [
                            html.Label(
                                "Display Type",
                                className="filter-label",
                                htmlFor="genre-display-type-radio",
                            ),
                            dcc.RadioItems(
                                id="genre-display-type-radio",
                                options=[
                                    {"label": "Play Count", "value": "play_count"},
                                    help_option("Percentage", "percentage", "genre_percentage"),
                                ],
                                value="play_count",
                                className="radio-group",
                                inputClassName="radio-pill",
                                labelClassName="radio-pill-label",
                                persistence=True,
                                persistence_type="local",
                            ),
                        ],
                        className="filter-item",
                    ),
                ],
                className="filters-section",
            ),
        ]
    )


def create_artist_trends_layout(df: pd.DataFrame) -> html.Div:  # noqa: ARG001
    """Create the layout for the artist trends analysis section.

    Args:
        df (pd.DataFrame): DataFrame containing play history with artist info.

    Returns:
        html.Div: Div containing artist filters and sliders.
    """
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Select Artists",
                                className="filter-label",
                                htmlFor="artist-filter-dropdown",
                            ),
                            dcc.Dropdown(
                                id="artist-filter-dropdown",
                                # Options populated via server-side search callback
                                options=[],
                                multi=True,
                                placeholder="Type at least 3 characters to search artists…",
                                persistence=True,
                                persistence_type="local",
                                className="dropdown",
                            ),
                        ],
                        className="filter-item",
                    ),
                ],
                className="filters-section",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Number of Top Artists",
                                className="filter-label",
                                htmlFor="top-artist-slider",
                            ),
                            dcc.Slider(
                                id="top-artist-slider",
                                min=3,
                                max=15,
                                step=1,
                                value=5,
                                marks={i: str(i) for i in range(3, 16, 3)},
                                className="slider",
                                persistence=True,
                                persistence_type="local",
                            ),
                        ],
                        className="filter-item",
                    ),
                    html.Div(
                        [
                            html.Label(
                                "Display Type",
                                className="filter-label",
                                htmlFor="artist-display-type-radio",
                            ),
                            dcc.RadioItems(
                                id="artist-display-type-radio",
                                options=[
                                    {"label": "Play Count", "value": "play_count"},
                                    help_option("Unique Tracks", "unique_tracks", "unique_tracks"),
                                    help_option("Percentage", "percentage", "artist_percentage"),
                                ],
                                value="play_count",
                                className="radio-group",
                                inputClassName="radio-pill",
                                labelClassName="radio-pill-label",
                                persistence=True,
                                persistence_type="local",
                            ),
                        ],
                        className="filter-item",
                    ),
                ],
                className="filters-section",
            ),
        ]
    )


def create_track_trends_layout(df: pd.DataFrame) -> html.Div:  # noqa: ARG001
    """Create the layout for the track trends analysis section.

    Args:
        df (pd.DataFrame): DataFrame containing track play history.

    Returns:
        html.Div: Div containing track filters and sliders.
    """
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Select Tracks",
                                className="filter-label",
                                htmlFor="track-filter-dropdown",
                            ),
                            dcc.Dropdown(
                                id="track-filter-dropdown",
                                # Options populated via server-side search callback
                                options=[],
                                multi=True,
                                placeholder="Type at least 3 characters to search tracks…",
                                persistence=True,
                                persistence_type="local",
                                className="dropdown",
                            ),
                        ],
                        className="filter-item",
                    ),
                ],
                className="filters-section",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Number of Top Tracks",
                                className="filter-label",
                                htmlFor="top-track-slider",
                            ),
                            dcc.Slider(
                                id="top-track-slider",
                                min=3,
                                max=15,
                                step=1,
                                value=5,
                                marks={i: str(i) for i in range(3, 16, 3)},
                                className="slider",
                                persistence=True,
                                persistence_type="local",
                            ),
                        ],
                        className="filter-item",
                    ),
                    html.Div(
                        [
                            html.Label(
                                "Display Type",
                                className="filter-label",
                                htmlFor="track-display-type-radio",
                            ),
                            dcc.RadioItems(
                                id="track-display-type-radio",
                                options=[
                                    {"label": "Play Count", "value": "track_count"},
                                    help_option("Percentage", "percentage", "track_percentage"),
                                ],
                                value="track_count",
                                className="radio-group",
                                inputClassName="radio-pill",
                                labelClassName="radio-pill-label",
                                persistence=True,
                                persistence_type="local",
                            ),
                        ],
                        className="filter-item",
                    ),
                ],
                className="filters-section",
            ),
        ]
    )


def create_monthly_trend_filter() -> html.Div:
    """Create a dropdown for selecting monthly trend metrics.

    Returns:
        html.Div: Div containing the metric selection dropdown.
    """
    options = [
        {"label": "Total Hours", "value": "total_hours"},
        {"label": "Unique Tracks", "value": "unique_tracks"},
        {"label": "Unique Artists", "value": "unique_artists"},
        {
            "label": "Average Hours per Day",
            "value": "avg_hours_per_day",
            "title": HELP["avg_hours_per_day"],
        },
    ]

    return html.Div(
        [
            html.Label(
                "Select Metric",
                className="filter-label",
                htmlFor="metric-dropdown",
            ),
            dcc.Dropdown(
                id="metric-dropdown",
                options=options,
                value="total_hours",
                placeholder="Select metric…",
                clearable=False,
                persistence=True,
                persistence_type="local",
                className="dropdown",
            ),
        ],
        className="filter-item",
    )


def create_trend_filters_section(df: pd.DataFrame) -> html.Div:
    """Wrap the date range filter in a titled trend filters section.

    Args:
        df (pd.DataFrame): DataFrame used to determine date range.

    Returns:
        html.Div: Div containing a Filters title and trend filter section.
    """
    return html.Div(
        [
            html.H3("Filters", className="card-title"),
            html.Div([create_year_range_filter(df)], className="filters-section"),
        ]
    )
