"""Trends tab: how listening moved month to month.

One chart is mounted at a time, chosen by `tab-2-chart-selector`, which is why
each graph callback re-checks the selection before doing any work.

The frames behind a chart stay on the server. `update_tab_2_data` computes
them into `TRENDS_DATA_CACHE` and writes only a small descriptor to the
`tab-2-data` store (see `update_tab_2_data` for its shape). Chart callbacks
resolve that descriptor with `frames_from_store`, which recomputes from the
filters it carries when the cache entry is gone: the cache is bounded and
per-process, so a miss is normal, not an error. Serializing the frames into
the store instead cost up to ~19 MB of JSON, re-uploaded by the browser on
every slider tweak.

Charts carry no colours: the clientside renderer merges the active theme over
the options, so no server callback here depends on the theme.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import dash
import pandas as pd
from dash import Dash, Input, Output, State, dash_table, dcc, html
from dash.exceptions import PreventUpdate

from dashboard.callbacks.cache import (
    TRENDS_DATA_CACHE,
    make_filter_cache_key,
    normalize_date,
)
from dashboard.callbacks.helpers import (
    empty_chart,
    fmt_genres,
    month_categories,
    register_highcharts_renderer,
)
from dashboard.components.filters import (
    create_artist_trends_layout,
    create_genre_trends_layout,
    create_monthly_trend_filter,
    create_track_trends_layout,
)
from dashboard.conn import db_cursor
from src.metrics.metrics import (
    get_most_played_artists,
    get_most_played_tracks,
    get_top_artist_genres,
)
from src.metrics.trends import (
    get_artist_trends,
    get_genre_trends,
    get_listening_time_by_month,
    get_track_trends,
)
from src.preprocessing import get_filtered_plays

logger = logging.getLogger(__name__)


# The summary tables send at most this many rows to the browser. A full
# history has tens of thousands of distinct tracks; the table is sorted by
# plays, so the cut drops only the long tail.
TABLE_ROW_LIMIT = 500

# Lines drawn when the slider has no value yet.
DEFAULT_TOP_N = 5

_EXCLUSION_KEYS = ("excluded_tracks", "excluded_genres", "excluded_artists", "excluded_albums")


def trend_filters(
    user_id: object,
    date_range: object,
    exclude_december: object,
    remove_incognito: object,
    excluded_tracks: object,
    excluded_genres: object,
    excluded_artists: object,
    excluded_albums: object,
) -> dict[str, Any] | None:
    """The Trends filters as one small, JSON-safe, normalized dict.

    This is what `tab-2-data` carries so a chart callback can recompute its
    frames after a cache miss. Dates are normalized so the same range gives
    the same cache key whichever control produced it.

    Returns:
        The filters, or None without a user or a complete date range.
    """
    if not user_id or not isinstance(date_range, list | tuple) or len(date_range) != 2:
        return None
    start, end = (normalize_date(d) for d in date_range)
    if not start or not end:
        return None

    def names(values: object) -> list[str]:
        if not values:
            return []
        if isinstance(values, str):
            return [values]
        return sorted({str(v) for v in values})  # type: ignore[union-attr]

    return {
        "user_id": str(user_id),
        "start_date": start,
        "end_date": end,
        "exclude_december": bool(exclude_december),
        "remove_incognito": bool(remove_incognito),
        "excluded_tracks": names(excluded_tracks),
        "excluded_genres": names(excluded_genres),
        "excluded_artists": names(excluded_artists),
        "excluded_albums": names(excluded_albums),
    }


def filters_key(filters: dict[str, Any]) -> str:
    """Cache key for a `trend_filters` dict (includes the database signature)."""
    return make_filter_cache_key(
        filters["user_id"],
        filters["start_date"],
        filters["end_date"],
        filters["exclude_december"],
        filters["remove_incognito"],
        filters["excluded_tracks"],
        filters["excluded_genres"],
        filters["excluded_artists"],
        filters["excluded_albums"],
    )


def compute_trend_frames(filters: dict[str, Any], selection: str) -> dict[str, Any]:
    """Query DuckDB for everything one Trends chart needs.

    Args:
        filters: A `trend_filters` dict.
        selection: A `tab-2-chart-selector` value.

    Returns:
        `play_count` (filtered plays, for the status line) plus that chart's
        frames: `monthly_stats`; or `artist_trends` and `overall_artists`; or
        `track_trends` and `overall_tracks`; or `genre_trends`,
        `overall_genres` and `level0` (the parent genres' names).
    """
    # One `with`, so the connection is released even if a metric raises.
    with db_cursor() as con:
        filtered = get_filtered_plays(
            con,
            user_id=filters["user_id"],
            start_date=filters["start_date"],
            end_date=filters["end_date"],
            exclude_december=filters["exclude_december"],
            remove_incognito=filters["remove_incognito"],
            excluded_tracks=filters["excluded_tracks"],
            excluded_artists=filters["excluded_artists"],
            excluded_albums=filters["excluded_albums"],
            excluded_genres=filters["excluded_genres"],
        )
        frames: dict[str, Any] = {"play_count": len(filtered)}
        if selection == "listening":
            frames["monthly_stats"] = get_listening_time_by_month(filtered, con=con)
        elif selection == "artists":
            frames["artist_trends"] = get_artist_trends(filtered, con=con)
            frames["overall_artists"] = get_most_played_artists(filtered, con=con)
        elif selection == "tracks":
            frames["track_trends"] = get_track_trends(filtered, con=con)
            frames["overall_tracks"] = get_most_played_tracks(filtered, con=con)
        elif selection == "genres":
            frames["genre_trends"] = get_genre_trends(filtered, con=con)
            frames["overall_genres"] = get_top_artist_genres(filtered, con=con)
            # Fetched here, once per filter set, so that toggling "exclude
            # parent genres" does not open a connection per interaction.
            try:
                level0 = con.execute(
                    "SELECT name FROM dim_genres WHERE level = 0 AND COALESCE(active, TRUE)"
                ).fetchall()
                frames["level0"] = sorted(str(row[0]) for row in level0 if row[0] is not None)
            except Exception:
                # Parent-genre hiding is cosmetic; keep the chart rather than
                # failing it, but say so instead of swallowing silently.
                logger.warning("Could not load level-0 genres", exc_info=True)
                frames["level0"] = []
        return frames


def load_trend_frames(filters: dict[str, Any], selection: str) -> dict[str, Any]:
    """One chart's frames, from the cache when present, else recomputed.

    The returned frames are private copies; callers may modify them.
    """
    cache_key = f"{filters_key(filters)}:{selection}"
    frames = TRENDS_DATA_CACHE.get(cache_key)
    if frames is None:
        frames = compute_trend_frames(filters, selection)
        TRENDS_DATA_CACHE.set(cache_key, frames)
    return frames


def frames_from_store(data: object, selection: str) -> dict[str, Any] | None:
    """Resolve the `tab-2-data` descriptor to the frames for `selection`.

    Args:
        data: The store's value (see `update_tab_2_data`).
        selection: The chart asking; a descriptor built for another chart is
            not this chart's data.

    Returns:
        The frames, or None when the store holds nothing usable for this chart.
    """
    if not isinstance(data, dict) or data.get("selection") != selection:
        return None
    raw = data.get("filters")
    if not isinstance(raw, dict):
        return None
    # Rebuilt rather than trusted: the store comes back from the browser.
    filters = trend_filters(
        raw.get("user_id"),
        [raw.get("start_date"), raw.get("end_date")],
        raw.get("exclude_december"),
        raw.get("remove_incognito"),
        *(raw.get(key) for key in _EXCLUSION_KEYS),
    )
    if filters is None:
        return None
    return load_trend_frames(filters, selection)


def _store_message(data: object, default: str) -> str:
    """The reason the store gives for having no data, else `default`."""
    if isinstance(data, dict) and isinstance(data.get("message"), str):
        return data["message"]
    return default


def _series_by_month(
    plot_df: pd.DataFrame,
    key: str,
    y_col: str,
    *,
    months: pd.Series | None = None,
    order: list | None = None,
) -> tuple[list[str], list[dict]]:
    """One Highcharts series per entity, aligned to a gap-free month axis.

    Args:
        plot_df: Monthly rows with a `month` column, the `key` column naming
            the entity, and the `y_col` value to plot.
        key: Column that identifies each line (genre, artist, track).
        y_col: Column holding the plotted value.
        months: Months the axis should span; defaults to those in `plot_df`.
            Pass the whole range's months so the axis does not shrink to the
            months in which the selected entities happened to be played.
        order: Entities in legend order; defaults to sorted.

    Returns:
        The month categories and the series; a month with no row plots as 0.
    """
    cats = month_categories(plot_df["month"] if months is None else months)
    # Summed per (entity, month): two entities sharing a display name would
    # otherwise give two rows for one month and one of them would be dropped.
    totals = (
        plot_df.assign(month=plot_df["month"].astype(str))
        .groupby([key, "month"], sort=True)[y_col]
        .sum()
    )
    present = list(totals.index.get_level_values(0).unique())
    names = [n for n in order if n in set(present)] if order is not None else present
    series = []
    for name in names:
        by_month = totals.xs(name, level=0)
        data = [float(by_month.get(m, 0) or 0) for m in cats]
        series.append({"name": str(name), "data": data})
    return cats, series


def top_entities(overall: pd.DataFrame, key: str, y_col: str, top_n: int | None) -> list:
    """The `top_n` entities by `y_col`, for when nothing is selected.

    Summed per display name, not averaged: the overall frames are keyed by
    identity (ISRC, artist id), so one "Title - Artist" can span several rows,
    and a mean ranked such a track below every one of its own releases.
    """
    if overall.empty or key not in overall.columns or y_col not in overall.columns:
        return []
    totals = pd.to_numeric(overall[y_col], errors="coerce").fillna(0).groupby(overall[key]).sum()
    n = int(top_n) if top_n else DEFAULT_TOP_N
    return totals.sort_values(ascending=False, kind="stable").head(n).index.tolist()


def without_level0(
    trends: pd.DataFrame, overall: pd.DataFrame, level0: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop the parent (level-0) genres and re-base the shares on what is left.

    Without the re-basing the remaining percentages kept the parents in their
    denominator and no longer summed to 100.
    """
    if not level0:
        return trends, overall
    trends = trends[~trends["genre"].isin(level0)].copy()
    overall = overall[~overall["genre"].isin(level0)].copy()
    if not overall.empty:
        total = overall["play_count"].sum()
        overall["percentage"] = (overall["play_count"] / total * 100).round(2) if total else 0.0
    if not trends.empty:
        month_total = trends.groupby("month")["play_count"].transform("sum")
        if "month_plays" in trends.columns:
            trends["month_plays"] = month_total
        trends["percentage"] = (
            (trends["play_count"] / month_total.where(month_total != 0) * 100).round(2).fillna(0.0)
        )
    return trends, overall


# Header tooltips for the summary tables' less obvious columns.
COLUMN_HELP = {
    "percentage": "This row's share of all plays in the selected range, in percent.",
    "genre_percentage": (
        "This genre's share of genre-tagged plays, in percent. A play counts once for "
        "each genre on its artist, so this is a share of tags, not of plays."
    ),
    "unique_tracks": "Distinct recordings played (the same song on two releases counts once).",
    "top_artists": "The genre's two most-played artists in the range, with their plays.",
}

# Numeric formats: plays as integers, percentages to two decimals. The earlier
# ".2g" is significant figures, so 12.34 rendered as "12" and 123.4 as "1.2e+02".
PLAYS_FORMAT = {"specifier": ",d"}
PERCENT_FORMAT = {"specifier": ".2f"}


def _summary_table(
    records: list[dict], columns: list[dict], help_ids: dict[str, str] | None = None
) -> dash_table.DataTable:
    """The sortable, filterable, exportable table under each trend chart.

    Args:
        records: Table rows.
        columns: DataTable column definitions.
        help_ids: Column id -> `COLUMN_HELP` key, for header tooltips.
    """
    tooltip_header = {
        col_id: COLUMN_HELP[key]
        for col_id, key in (help_ids or {}).items()
        if any(c["id"] == col_id for c in columns)
    }
    return dash_table.DataTable(
        records,
        columns,
        filter_action="native",
        sort_action="native",
        sort_mode="multi",
        tooltip_header=tooltip_header,
        tooltip_delay=0,
        tooltip_duration=None,
        page_size=10,
        export_format="csv",
        export_headers="display",
        style_table={"overflowX": "auto"},
        style_cell={
            "textAlign": "left",
            "padding": "8px",
            "whiteSpace": "normal",
            "height": "auto",
        },
    )


def capped_table(
    overall: pd.DataFrame,
    columns: list[dict],
    help_ids: dict[str, str] | None = None,
    *,
    formatters: dict[str, Callable[[Any], str]] | None = None,
    limit: int = TABLE_ROW_LIMIT,
) -> list:
    """The summary table for `overall`, holding at most `limit` rows.

    Rows are taken in play-count order, and only the listed columns are sent,
    so frames may carry extra columns. A note says so when rows were cut.
    `formatters` maps a column id to a function rendering its cells as text.

    Returns:
        Children for the table container: an optional note, then the table.
    """
    ids = [c["id"] for c in columns]
    frame = overall.reindex(columns=ids)
    if "play_count" in frame.columns:
        frame = frame.sort_values("play_count", ascending=False, kind="stable")
    total = len(frame)
    frame = frame.head(limit).copy()
    # Formatted after the cut, so only the rows that are sent pay for it.
    for column, fmt in (formatters or {}).items():
        if column in frame.columns:
            frame[column] = frame[column].map(fmt)
    # None, not NaN, so missing values serialize as JSON null.
    records = frame.astype(object).where(frame.notna(), None).to_dict("records")
    table = _summary_table(records, columns, help_ids)
    if total <= limit:
        return [table]
    note = html.P(
        f"Showing the top {limit:,} of {total:,} rows by plays. "
        "Sorting, filtering and CSV export apply to these rows.",
        className="table-note",
    )
    return [note, table]


def _multi_line_options(cats: list[str], series: list[dict], y_title: str) -> dict:
    """Highcharts options for a multi-line trend chart.

    Carries no colours: the clientside renderer merges the active theme over
    every chart (see `applyTheme` in `assets/highcharts_renderer.js`). Carries
    no title either: the card's heading already names the chart, and repeating
    it inside the plot only took vertical space.
    """
    return {
        "chart": {"type": "line", "height": 360},
        "title": {"text": None},
        "credits": {"enabled": False},
        "xAxis": {"categories": cats, "title": {"text": "Month"}},
        "yAxis": {"title": {"text": y_title}},
        "tooltip": {"shared": True},
        "series": series,
    }


def _loading(child: html.Div, delay_show: int = 300) -> dcc.Loading:
    """The overlay spinner every Trends chart and table sits in."""
    return dcc.Loading(
        children=child,
        delay_show=delay_show,
        overlay_style={"visibility": "visible", "backgroundColor": "rgba(0,0,0,0.15)"},
        type="default",
    )


# Selector value -> (heading, controls factory or None, chart id prefix, has table)
_SECTIONS = {
    "listening": ("Listening Over Time", None, "trends", False),
    "genres": ("Genres Over Time", create_genre_trends_layout, "genre-trends", True),
    "artists": ("Artists Over Time", create_artist_trends_layout, "artist-trends", True),
    "tracks": ("Tracks Over Time", create_track_trends_layout, "track-trends", True),
}

TREND_SELECTIONS = tuple(_SECTIONS)


def trend_section(selection: str, df: pd.DataFrame) -> html.Div:
    """The card for one Trends chart: heading, controls, chart and table.

    Also used to build the app's validation layout, so the ids Dash checks
    callbacks against are the ones this function actually renders.

    Args:
        selection: A `tab-2-chart-selector` value.
        df: The startup bounds frame, passed to the controls.

    Returns:
        The section, or an empty div for an unknown selection.
    """
    if selection not in _SECTIONS:
        return html.Div()
    heading, controls, prefix, has_table = _SECTIONS[selection]
    children = [
        html.H3(heading, className="card-title"),
        create_monthly_trend_filter() if controls is None else controls(df),
        dcc.Store(id=f"{prefix}-options"),
        _loading(
            html.Div(
                id=f"{prefix}-container",
                children=html.Div(id=f"{prefix}-container-root"),
                style={"minHeight": "380px"},
            )
        ),
    ]
    if has_table:
        # Inside a loader too: the table is rebuilt by the same callback as
        # the chart, and used to sit there stale while the chart spun.
        children.append(_loading(html.Div(id=f"{prefix}-table", className="table-container")))
    return html.Div(children, className="card")


def register(app: Dash, df: pd.DataFrame) -> None:
    """Register the Trends tab's callbacks."""

    @app.callback(
        Output("tab-2-content", "children"),
        Input("tab-2-chart-selector", "value"),
    )
    def render_trends_selected_content(selection: str):
        """Render only the selected Trends chart and its controls.

        This avoids loading all charts at once by dynamically mounting
        the selected chart's layout into Tab 2.
        """
        return trend_section(selection, df)

    @app.callback(
        Output("tab-2-data", "data"),
        [
            Input("user-id-dropdown", "value"),
            Input("date-range-mc", "value"),
            Input("exclude-december", "value"),
            Input("remove-incognito", "value"),
            Input("excluded-tracks-filter-dropdown", "value"),
            Input("excluded-genres-filter-dropdown", "value"),
            Input("excluded-artists-filter-dropdown", "value"),
            Input("excluded-albums-filter-dropdown", "value"),
            Input("tab-2-chart-selector", "value"),
            # An Input, not a State: the callback does nothing while another
            # tab is showing, so arriving on this tab is what has to load the
            # data for whatever the filters now are.
            Input("main-tabs", "value"),
        ],
        State("tab-2-data", "data"),
    )
    def update_tab_2_data(
        user_id,
        date_range,
        exclude_december,
        remove_incognito,
        excluded_tracks,
        excluded_genres,
        excluded_artists,
        excluded_albums,
        selection,
        tab,
        current=None,
    ):
        """Compute the selected chart's frames and describe them in the store.

        The frames go to `TRENDS_DATA_CACHE`; the store gets only

            {"key": <filter + database hash>, "selection": <chart>,
             "user": <user id>, "play_count": <filtered plays>,
             "filters": <trend_filters dict>}

        or `{"selection": ..., "message": ...}` when there is nothing to
        compute. `filters` is what lets a chart callback recompute after a
        cache miss.
        """
        if tab != "trends" or selection not in _SECTIONS:
            # Not showing: run no queries. Switching to the tab re-fires this.
            raise PreventUpdate
        if not user_id:
            # Say so, rather than leaving the previous user's charts up.
            return {"selection": selection, "message": "Select a user to see trends"}
        filters = trend_filters(
            user_id,
            date_range,
            exclude_december,
            remove_incognito,
            excluded_tracks,
            excluded_genres,
            excluded_artists,
            excluded_albums,
        )
        if filters is None:
            # A half-picked date range ([start, None]): wait for the end date.
            raise PreventUpdate
        key = filters_key(filters)
        if (
            isinstance(current, dict)
            and current.get("key") == key
            and current.get("selection") == selection
        ):
            # Same filters, chart and database as what is on screen (e.g. the
            # user left the tab and came back): nothing to redo.
            raise PreventUpdate
        frames = load_trend_frames(filters, selection)
        return {
            "key": key,
            "selection": selection,
            "user": filters["user_id"],
            "play_count": int(frames.get("play_count", 0)),
            "filters": filters,
        }

    @app.callback(
        Output("genre-options-store", "data"),
        [
            Input("tab-2-data", "data"),
            Input("tab-2-chart-selector", "value"),
            Input("genre-hide-level0-store", "data"),
        ],
        prevent_initial_call=True,
    )
    def populate_genre_options(data, selection, hide_level0_store=None):
        """Genre dropdown options: the genres present under the current filters.

        With parent genres hidden they are left out, so a genre the chart
        would drop cannot be picked.
        """
        if selection != "genres":
            raise PreventUpdate
        frames = frames_from_store(data, "genres")
        if frames is None:
            return dash.no_update
        overall = frames["overall_genres"]
        if overall.empty or "genre" not in overall.columns:
            return []
        genres = sorted(overall["genre"].dropna().astype(str).unique())
        if hide_level0_store:
            level0 = set(frames.get("level0") or [])
            genres = [g for g in genres if g not in level0]
        return [{"label": g.title(), "value": g} for g in genres]

    # Mirror the genre hide-level0 radio into a store that always exists
    @app.callback(
        Output("genre-hide-level0-store", "data"),
        Input("genre-hide-level0-radio", "value"),
        prevent_initial_call=False,
    )
    def sync_genre_hide_level0(value):
        return bool(value)

    @app.callback(
        Output("genre-filter-dropdown", "options"),
        Output("genre-filter-dropdown", "value"),
        [
            Input("genre-options-store", "data"),
            Input("tab-2-chart-selector", "value"),
        ],
        State("genre-filter-dropdown", "value"),
        State("genre-hide-level0-store", "data"),
        prevent_initial_call=True,
    )
    def set_genre_dropdown_options(options_data, selection, selected=None, hide_level0=None):
        """Offer the stored options; with parents hidden, deselect what is not offered.

        The selection is pruned only while parent genres are hidden. Otherwise
        a persisted pick that the current filters happen not to contain is
        kept, so it comes back when the filters change again.
        """
        if selection != "genres" or options_data is None:
            raise PreventUpdate
        value = dash.no_update
        if hide_level0 and selected:
            offered = {o["value"] for o in options_data}
            kept = [g for g in selected if g in offered]
            if len(kept) != len(selected):
                value = kept
        return options_data, value

    @app.callback(
        Output("trends-options", "data"),
        [
            Input("metric-dropdown", "value"),
            Input("tab-2-data", "data"),
            Input("tab-2-chart-selector", "value"),
        ],
        prevent_initial_call=False,
    )
    def update_trend_dashboard(selected_metric, data, selection):
        """Monthly line chart for the selected listening metric."""
        # Only run when the Listening chart is mounted
        if selection != "listening":
            raise PreventUpdate
        frames = frames_from_store(data, "listening")
        if frames is None:
            # An explicit empty state: PreventUpdate left the last chart up.
            return empty_chart(_store_message(data, "No listening data for this selection"))
        monthly = frames["monthly_stats"]
        labels = {
            "total_hours": "Total Listening Hours",
            "unique_tracks": "Unique Tracks",
            "unique_artists": "Unique Artists",
            "avg_hours_per_day": "Avg Hours per Day (observed days in month)",
        }
        if selected_metric not in labels:
            selected_metric = "total_hours"
        if monthly.empty or selected_metric not in monthly.columns:
            return empty_chart("No listening data for this selection")
        title = f"Monthly {labels[selected_metric]}"
        # Every month in the span, so a month with no plays shows as zero
        # instead of the line running straight across the gap.
        cats = month_categories(monthly["month"])
        by_month = monthly.groupby(monthly["month"].astype(str))[selected_metric].sum()
        series_data = [
            float(by_month[m]) if m in by_month.index and pd.notna(by_month[m]) else 0.0
            for m in cats
        ]
        return {
            "chart": {
                "type": "line",
                "height": 360,
            },
            "title": {"text": title},
            "credits": {"enabled": False},
            "legend": {"enabled": False},
            "xAxis": {"categories": cats, "title": {"text": "Month"}},
            "yAxis": {"title": {"text": labels[selected_metric]}},
            "colors": ["#1DB954"],
            "tooltip": {"shared": True},
            "series": [{"name": labels[selected_metric], "data": series_data}],
        }

    @app.callback(
        [
            Output("genre-trends-options", "data"),
            Output("genre-trends-table", "children"),
        ],
        [
            Input("genre-filter-dropdown", "value"),
            Input("top-genres-slider", "value"),
            Input("genre-display-type-radio", "value"),
            Input("tab-2-data", "data"),
            Input("tab-2-chart-selector", "value"),
            Input("genre-hide-level0-store", "data"),
        ],
        prevent_initial_call=False,
    )
    def update_genre_trends_graph(
        selected_genres, top_n, display_type, data, selection, hide_level0_store
    ):
        """Genre trends line chart and summary table."""
        # Only run when the Genres chart is mounted
        if selection != "genres":
            raise PreventUpdate
        frames = frames_from_store(data, "genres")
        if frames is None:
            return empty_chart(_store_message(data, "No genre data for this selection")), []
        trends = frames["genre_trends"]
        overall = frames["overall_genres"]

        # Optionally remove level-0 (parent) genres from both datasets. Their
        # names come with the frames, so this needs no database connection.
        if hide_level0_store:
            level0 = set(frames.get("level0") or [])
            trends, overall = without_level0(trends, overall, level0)
            if selected_genres:
                selected_genres = [g for g in selected_genres if g not in level0]

        # Choose y-axis field
        if display_type == "percentage":
            y_col, y_title = "percentage", "Share of genre-tagged plays (%)"
        else:
            y_col, y_title = "play_count", "Number of Plays"

        # If filtering removed all rows, return empty artifacts gracefully
        if overall.empty or trends.empty:
            return empty_chart("No genre data for this selection"), []

        # Auto-select top genres if none chosen
        if not selected_genres:
            selected_genres = top_entities(overall, "genre", y_col, top_n)

        plot_df = trends[trends["genre"].isin(selected_genres)]
        cats, series = _series_by_month(
            plot_df, "genre", y_col, months=trends["month"], order=selected_genres
        )

        table = capped_table(
            overall,
            [
                {"name": "Genre", "id": "genre", "type": "text"},
                {"name": "Plays", "id": "play_count", "type": "numeric", "format": PLAYS_FORMAT},
                {
                    "name": "Share of tagged plays (%)",
                    "id": "percentage",
                    "type": "numeric",
                    "format": PERCENT_FORMAT,
                },
                {"name": "Top Artists", "id": "top_artists", "type": "text"},
            ],
            help_ids={"percentage": "genre_percentage", "top_artists": "top_artists"},
        )
        return _multi_line_options(cats, series, y_title), table

    @app.callback(
        [
            Output("artist-trends-options", "data"),
            Output("artist-trends-table", "children"),
        ],
        [
            Input("artist-filter-dropdown", "value"),
            Input("top-artist-slider", "value"),
            Input("artist-display-type-radio", "value"),
            Input("tab-2-data", "data"),
            Input("tab-2-chart-selector", "value"),
        ],
        prevent_initial_call=False,
    )
    def update_artist_trends_graph(selected_artists, top_n, display_type, data, selection):
        """Artist trends line chart and summary table."""
        # Only run when the Artists chart is mounted
        if selection != "artists":
            raise PreventUpdate
        frames = frames_from_store(data, "artists")
        if frames is None:
            return empty_chart(_store_message(data, "No artist data for this selection")), []
        trends = frames["artist_trends"]
        overall = frames["overall_artists"]
        if overall.empty or trends.empty:
            return empty_chart("No artist data for this selection"), []

        # Determine y-axis field
        if display_type == "percentage":
            y_col, y_title = "percentage", "Share of plays (%)"
        elif display_type == "play_count":
            y_col, y_title = "play_count", "Number of Plays"
        else:
            y_col, y_title = "unique_tracks", "Unique Tracks"

        # Auto-select if none chosen
        if not selected_artists:
            selected_artists = top_entities(overall, "artist", y_col, top_n)

        plot_df = trends[trends["artist"].isin(selected_artists)]
        cats, series = _series_by_month(
            plot_df, "artist", y_col, months=trends["month"], order=selected_artists
        )

        table = capped_table(
            overall,
            [
                {"name": "Artist", "id": "artist", "type": "text"},
                {"name": "Genres", "id": "artist_genres", "type": "text"},
                {"name": "Plays", "id": "play_count", "type": "numeric", "format": PLAYS_FORMAT},
                {
                    "name": "Unique Tracks",
                    "id": "unique_tracks",
                    "type": "numeric",
                    "format": PLAYS_FORMAT,
                },
                {
                    "name": "Share of plays (%)",
                    "id": "percentage",
                    "type": "numeric",
                    "format": PERCENT_FORMAT,
                },
            ],
            help_ids={"percentage": "percentage", "unique_tracks": "unique_tracks"},
            formatters={"artist_genres": fmt_genres},
        )
        return _multi_line_options(cats, series, y_title), table

    @app.callback(
        [
            Output("track-trends-options", "data"),
            Output("track-trends-table", "children"),
        ],
        [
            Input("track-filter-dropdown", "value"),
            Input("top-track-slider", "value"),
            Input("track-display-type-radio", "value"),
            Input("tab-2-data", "data"),
            Input("tab-2-chart-selector", "value"),
        ],
        prevent_initial_call=False,
    )
    def update_track_trends_graph(selected_tracks, top_n, display_type, data, selection):
        """Track trends line chart and summary table."""
        # Only run when the Tracks chart is mounted
        if selection != "tracks":
            raise PreventUpdate
        frames = frames_from_store(data, "tracks")
        if frames is None:
            return empty_chart(_store_message(data, "No track data for this selection")), []
        trends = frames["track_trends"]
        overall = frames["overall_tracks"]
        if overall.empty or trends.empty:
            return empty_chart("No track data for this selection"), []

        # Determine y-axis field
        if display_type == "percentage":
            y_col, y_title = "percentage", "Share of plays (%)"
        else:
            y_col, y_title = "play_count", "Number of Plays"

        # Auto-select if none chosen. The monthly frame is keyed by the
        # "Title - Artist" label while the overall one is keyed by recording
        # (ISRC), so a label can span several overall rows: rank by their sum.
        if not selected_tracks:
            selected_tracks = top_entities(overall, "track_artist", y_col, top_n)

        plot_df = trends[trends["track_artist"].isin(selected_tracks)]
        cats, series = _series_by_month(
            plot_df, "track_artist", y_col, months=trends["month"], order=selected_tracks
        )

        table = capped_table(
            overall,
            [
                {"name": "Track Name", "id": "track_name", "type": "text"},
                {"name": "Artist", "id": "artist", "type": "text"},
                {"name": "Genres", "id": "artist_genres", "type": "text"},
                {"name": "Plays", "id": "play_count", "type": "numeric", "format": PLAYS_FORMAT},
                {
                    "name": "Share of plays (%)",
                    "id": "percentage",
                    "type": "numeric",
                    "format": PERCENT_FORMAT,
                },
            ],
            help_ids={"percentage": "percentage"},
            formatters={"artist_genres": fmt_genres},
        )
        return _multi_line_options(cats, series, y_title), table

    # Each chart also re-renders when the selector swaps which one is mounted,
    # which is what `rerender_on_tab_content` covers.
    for container_id, options_id in (
        ("trends-container", "trends-options"),
        ("genre-trends-container", "genre-trends-options"),
        ("artist-trends-container", "artist-trends-options"),
        ("track-trends-container", "track-trends-options"),
    ):
        register_highcharts_renderer(app, container_id, options_id, rerender_on_tab_content=True)
