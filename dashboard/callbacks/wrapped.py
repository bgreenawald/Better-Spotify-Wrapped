"""Wrapped tab: one filtered data store, then a callback per figure.

The expensive filtering and metric work happens once in `update_tab_1_data`,
which writes its results to `tab-1-data`; every chart below reads that store.
The payload is small by construction (ten rows per bar chart, the sunburst's
wedges, one row per day), so unlike the Trends frames it travels in the store.
`theme-store` is deliberately not an input to any of them -- the clientside
renderer merges the current theme over the options it is given, so flipping to
dark mode must not re-run the queries.
"""

from __future__ import annotations

import logging
from datetime import datetime
from io import StringIO

import pandas as pd
from dash import Dash, Input, Output, State
from dash.exceptions import PreventUpdate

from dashboard.callbacks.cache import (
    GENRE_SUNBURST_CACHE,
    TOP_ALBUMS_CACHE,
    db_signature,
    make_wrapped_cache_key,
)
from dashboard.callbacks.helpers import (
    chart_fn,
    compute_left_margin,
    empty_chart,
    register_highcharts_renderer,
    wrap_or_truncate_labels,
)
from dashboard.callbacks.shell import parse_url_state
from dashboard.components.stats import create_stats_table, summarize_listening
from dashboard.conn import db_cursor
from src.metrics.metrics import (
    get_genre_sunburst_rows,
    get_most_played_artists,
    get_most_played_tracks,
    get_playcount_by_day,
    get_top_albums,
)
from src.metrics.utils import local_ts_sql
from src.preprocessing import get_filtered_plays

logger = logging.getLogger(__name__)

# Bars per Wrapped chart; nothing beyond these rows is computed into the store.
TOP_N = 10


def years_by_user(bounds: pd.DataFrame) -> tuple[dict[str, list[int]], list[int]]:
    """Each user's years with plays, and every year across all users.

    Args:
        bounds: The startup bounds frame, with `user_id` and local-time `ts`.

    Returns:
        A sorted year list per user, and the sorted union of all of them.
    """
    if bounds.empty:
        return {}, []
    years = bounds.assign(year=bounds["ts"].dt.year.astype(int))
    per_user = {
        str(user): sorted(group["year"].unique().tolist())
        for user, group in years.groupby("user_id")
    }
    return per_user, sorted(years["year"].unique().tolist())


def load_years_by_user() -> tuple[dict[str, list[int]], list[int]]:
    """`years_by_user`, read from the database as it is now.

    Used when the database file has changed since startup (a re-ingest while
    the server runs), at which point the bounds frame the app was built with
    no longer describes it.
    """
    local_ts = local_ts_sql("played_at")
    with db_cursor() as con:
        rows = con.execute(
            f"""
            SELECT DISTINCT user_id, CAST(EXTRACT(year FROM {local_ts}) AS INTEGER) AS yr
            FROM fact_plays
            WHERE played_at IS NOT NULL
            ORDER BY 1, 2
            """
        ).fetchall()
    per_user: dict[str, list[int]] = {}
    for user, year in rows:
        per_user.setdefault(str(user), []).append(int(year))
    return per_user, sorted({year for years in per_user.values() for year in years})


def pick_year(years: list[int], current_year: object, user_id: object, search: str | None):
    """Which year the dropdown should hold after the user (or the page) changed.

    A year named in the URL wins only while the URL describes this user: it
    names the same user, or none (a bare `?year=` link). The URL is rewritten
    after every user or year change, but asynchronously, so on a manual user
    switch it can still describe the previous user; letting its year win then
    overrode the year the dropdown actually held.

    Otherwise the current year is kept if the user has it, else their latest.
    """
    url = parse_url_state(search)
    url_user, url_year = url.get("user"), url.get("year")
    describes_user = url_user is None or (user_id is not None and url_user == str(user_id))
    if describes_user and url_year and url_year.isdigit() and int(url_year) in years:
        return int(url_year)
    if current_year in years:
        return current_year
    return years[-1] if years else None


def sunburst_points(sb: pd.DataFrame) -> list[dict]:
    """Highcharts sunburst points for `get_genre_sunburst_rows` output.

    Ids are positional ("p0", "p0c3"), never derived from the names: slugging
    them made "hip hop" and "hip-hop" the same id, which Highcharts rejects
    (error #31) and which blanked the whole chart.
    """
    points: list[dict] = [{"id": "root", "name": "Genres"}]
    parent_ids: dict[str, str] = {}
    children = 0
    for parent, child, value, top_artists in zip(
        sb["parent"],
        sb["child"],
        sb["value"],
        sb["top_artists"] if "top_artists" in sb.columns else [None] * len(sb),
        strict=True,
    ):
        if pd.isna(parent) or pd.isna(child) or pd.isna(value):
            continue
        p, c, v = str(parent), str(child), int(value)
        if not p or not c or v <= 0:
            continue
        if p not in parent_ids:
            parent_ids[p] = f"p{len(parent_ids)}"
            points.append({"id": parent_ids[p], "parent": "root", "name": p})
        point = {
            "id": f"{parent_ids[p]}c{children}",
            "parent": parent_ids[p],
            "name": c,
            "value": v,
        }
        children += 1
        # get_genre_sunburst_rows renders top_artists as one string.
        if isinstance(top_artists, str) and top_artists:
            point["custom"] = {"top_artists": top_artists}
        points.append(point)
    return points if children else []


def register(app: Dash, df: pd.DataFrame) -> None:
    """Register the Wrapped tab's data store, figures and chart renderers.

    Args:
        app: Dash application instance.
        df: The startup bounds frame (`user_id`, local-time `ts`), which gives
            each user's years for the year dropdown.
    """
    # The years known at startup, and the database they were read from.
    years_state = {"signature": db_signature(), "years": years_by_user(df)}

    def current_years() -> tuple[dict[str, list[int]], list[int]]:
        """Each user's years, re-read if the database changed since last time."""
        signature = db_signature()
        if signature != years_state["signature"] and signature[0]:
            try:
                years_state["years"] = load_years_by_user()
                years_state["signature"] = signature
            except Exception:
                # Keep serving the years we have; the next call retries.
                logger.warning("Could not refresh the year list", exc_info=True)
        return years_state["years"]

    @app.callback(
        Output("year-dropdown", "options"),
        Output("year-dropdown", "value"),
        Input("user-id-dropdown", "value"),
        State("year-dropdown", "value"),
        State("url", "search"),
    )
    def update_year_options(user_id, current_year, search=None):
        """Offer only the years the selected user has plays in.

        The layout builds the dropdown once from every user's years, so it
        offered years in which the selected user had no plays and every chart
        came back empty. See `pick_year` for which year is then selected.
        """
        user_years, all_years = current_years()
        years = user_years.get(str(user_id), []) if user_id else all_years
        options = [{"label": str(year), "value": year} for year in years]
        return options, pick_year(years, current_year, user_id, search)

    # --- Wrapped Tab (Tab 1): Build a single data store, then per-figure callbacks ---

    @app.callback(
        Output("tab-1-data", "data"),
        [
            Input("user-id-dropdown", "value"),
            Input("year-dropdown", "value"),
            Input("exclude-december", "value"),
            Input("remove-incognito", "value"),
            Input("excluded-tracks-filter-dropdown", "value"),
            Input("excluded-genres-filter-dropdown", "value"),
            Input("excluded-artists-filter-dropdown", "value"),
            Input("excluded-albums-filter-dropdown", "value"),
            # An Input, not a State: the callback does nothing while another
            # tab is showing, so arriving on this tab is what has to load the
            # data for whatever the filters now are.
            Input("main-tabs", "value"),
        ],
        State("tab-1-data", "data"),
    )
    def update_tab_1_data(
        user_id,
        selected_year,
        exclude_december,
        remove_incognito,
        excluded_tracks,
        excluded_genres,
        excluded_artists,
        excluded_albums,
        tab="wrapped",
        current=None,
    ):
        """Compute everything the Wrapped tab shows into one small store.

        The payload: `key` (hash of the filters and the database signature),
        `user`, `year`, `top_tracks`, `top_artists`, `top_albums` (ten rows each, JSON),
        `top_genres_sunburst` and `daily_counts` (JSON), `stats_summary` and
        `play_count`. Without a user or year it is just `{"message": ...}`.
        """
        if tab != "wrapped":
            # Not showing: run no queries. Switching to the tab re-fires this.
            raise PreventUpdate
        if not selected_year or not user_id:
            # Say so, rather than leaving the previous selection's charts up.
            return {"message": "Select a user and a year"}

        w_key = make_wrapped_cache_key(
            user_id,
            selected_year,
            exclude_december,
            remove_incognito,
            excluded_tracks or [],
            excluded_artists or [],
            excluded_albums or [],
            excluded_genres or [],
        )
        if isinstance(current, dict) and current.get("key") == w_key:
            # Same filters and database as what is on screen (e.g. the user
            # left the tab and came back): nothing to redo.
            raise PreventUpdate

        with db_cursor() as con:
            filtered = get_filtered_plays(
                con,
                user_id=user_id,
                start_date=datetime(int(selected_year), 1, 1),
                end_date=datetime(int(selected_year), 12, 31),
                exclude_december=exclude_december,
                remove_incognito=remove_incognito,
                excluded_tracks=excluded_tracks,
                excluded_artists=excluded_artists,
                excluded_albums=excluded_albums,
                excluded_genres=excluded_genres,
            )

            top_tracks = get_most_played_tracks(filtered, con=con, limit=TOP_N)
            top_artists = get_most_played_artists(filtered, con=con, limit=TOP_N)

            # The two slowest sections are cached. Only the chart's ten albums
            # are kept: the full frame, track lists and all, ran to ~800 KB
            # for a busy year.
            top_albums = TOP_ALBUMS_CACHE.get(w_key)
            if top_albums is None:
                top_albums = get_top_albums(filtered, con=con)
                if "album_score" in top_albums.columns:
                    top_albums = top_albums.sort_values(
                        "album_score", ascending=False, kind="stable"
                    )
                top_albums = top_albums.head(TOP_N).reset_index(drop=True)
                TOP_ALBUMS_CACHE.set(w_key, top_albums)

            sb_rows = GENRE_SUNBURST_CACHE.get(w_key)
            if sb_rows is None:
                sb_rows = get_genre_sunburst_rows(filtered, con=con)
                GENRE_SUNBURST_CACHE.set(w_key, sb_rows)

            # One row per day, not one per (day, song): the per-song frame was
            # ~460k rows (21 MB of JSON) on a full history, shipped to the
            # browser on every filter change to draw a few hundred points.
            daily_counts = get_playcount_by_day(filtered, con=con)

            return {
                "key": w_key,
                # Whose plays and which year these numbers are: the status
                # line reads them here, not from the dropdowns, which may
                # already have moved on.
                "user": str(user_id),
                "year": int(selected_year),
                "top_tracks": top_tracks.head(TOP_N).to_json(orient="split"),
                "top_artists": top_artists.head(TOP_N).to_json(orient="split"),
                "top_albums": top_albums.to_json(orient="split"),
                "top_genres_sunburst": sb_rows.to_json(orient="split"),
                "daily_counts": daily_counts.to_json(date_format="iso", orient="split"),
                "stats_summary": summarize_listening(filtered),
                "play_count": len(filtered),
            }

    # Per-figure callbacks (Wrapped)

    @app.callback(
        Output("top-tracks-options", "data"),
        # theme-store is deliberately NOT an Input here: the clientside
        # renderer applies the theme and merges it over these options, so a
        # dark-mode flip must not re-run this server callback (it would
        # re-parse the whole filter payload and rebuild every chart).
        [Input("tab-1-data", "data")],
    )
    def render_top_tracks_figure(data):
        """Build Highcharts options for Most Played Tracks and store them.

        The actual rendering happens clientside into the 'top-tracks-container'.
        """
        if not data or "top_tracks" not in data:
            return empty_chart("No track data for this selection")
        df = pd.read_json(StringIO(data["top_tracks"]), orient="split")
        if df.empty:
            return empty_chart("No track data for this selection")
        dff = df.head(10)
        y_vals = dff["track_name"].astype(str).tolist()
        y_ticktext = wrap_or_truncate_labels(y_vals)
        left_margin = compute_left_margin(y_ticktext)

        # `artist`, not `track_artist`: the latter is the "Title - Artist"
        # label, which made the tooltip's Artist line repeat the title.
        artists = dff["artist"] if "artist" in dff.columns else pd.Series([""] * len(dff))

        series_data = [
            {
                "y": int(plays) if pd.notna(plays) else 0,
                "custom": {"track": str(track), "artist": str(artist)},
            }
            for track, artist, plays in zip(
                y_vals, artists.fillna(""), dff["play_count"].fillna(0), strict=False
            )
        ]

        # Highcharts options
        options = {
            "chart": {
                "type": "bar",
                "height": 440,
                "marginLeft": left_margin,
                "style": {"fontFamily": "Segoe UI, sans-serif"},
            },
            "title": {"text": None},
            "credits": {"enabled": False},
            "legend": {"enabled": False},
            "colors": ["#1DB954"],
            "xAxis": {
                "categories": y_ticktext,
                "title": {"text": None},
                "gridLineWidth": 0,
                "labels": {"style": {"fontSize": "10px"}},
            },
            "yAxis": {
                "title": {"text": "Play Count"},
                "gridLineWidth": 1,
            },
            "plotOptions": {
                "series": {
                    "dataLabels": {
                        "enabled": True,
                        "style": {
                            "textOutline": "none",
                        },
                        "crop": False,
                        "overflow": "allow",
                    }
                }
            },
            # A registered formatter that escapes the names, and no useHTML:
            # titles are data ("<3", or markup someone put in a tag).
            "tooltip": {"formatter": chart_fn("topTrackTooltip")},
            "series": [
                {
                    "name": "Plays",
                    "data": series_data,
                }
            ],
        }
        return options

    @app.callback(
        Output("top-artists-options", "data"),
        # theme-store is deliberately NOT an Input here: the clientside
        # renderer applies the theme and merges it over these options, so a
        # dark-mode flip must not re-run this server callback (it would
        # re-parse the whole filter payload and rebuild every chart).
        [Input("tab-1-data", "data")],
    )
    def render_top_artists_figure(data):
        if not data or "top_artists" not in data:
            return empty_chart("No artist data for this selection")
        df = pd.read_json(StringIO(data["top_artists"]), orient="split")
        if df.empty:
            return empty_chart("No artist data for this selection")
        dff = df.head(10)
        labels = dff["artist"].astype(str).tolist()
        ticktext = wrap_or_truncate_labels(labels)
        left_margin = compute_left_margin(ticktext)
        series_data = [
            {
                "y": int(pc) if pd.notna(pc) else 0,
                "custom": {"artist": str(a), "unique": int(ut) if pd.notna(ut) else 0},
            }
            for a, pc, ut in zip(
                labels,
                dff["play_count"].fillna(0),
                dff.get("unique_tracks", pd.Series([0] * len(dff))).fillna(0),
                strict=False,
            )
        ]
        return {
            "chart": {
                "type": "bar",
                "height": 440,
                "marginLeft": left_margin,
                "style": {"fontFamily": "Segoe UI, sans-serif"},
            },
            "title": {"text": None},
            "credits": {"enabled": False},
            "legend": {"enabled": False},
            "colors": ["#1DB954"],
            "xAxis": {
                "categories": ticktext,
                "labels": {"style": {"fontSize": "10px"}},
            },
            "yAxis": {
                "title": {"text": "Play Count"},
                "gridLineWidth": 1,
            },
            "plotOptions": {
                "series": {
                    "dataLabels": {
                        "enabled": True,
                        "style": {
                            "textOutline": "none",
                        },
                        "crop": False,
                        "overflow": "allow",
                    }
                }
            },
            "tooltip": {"formatter": chart_fn("topArtistTooltip")},
            "series": [{"name": "Plays", "data": series_data}],
        }

    @app.callback(
        Output("top-albums-options", "data"),
        # theme-store is deliberately NOT an Input here: the clientside
        # renderer applies the theme and merges it over these options, so a
        # dark-mode flip must not re-run this server callback (it would
        # re-parse the whole filter payload and rebuild every chart).
        [Input("tab-1-data", "data")],
    )
    def render_top_albums_figure(data):
        if not data or "top_albums" not in data:
            return empty_chart("No album data for this selection")
        df = pd.read_json(StringIO(data["top_albums"]), orient="split")
        if df.empty:
            return empty_chart("No album data for this selection")

        # Sort by album_score (already sorted, but ensure)
        if "album_score" in df.columns:
            df_sorted = df.sort_values("album_score", ascending=False)
        else:
            # Fallback if album_score not available
            return empty_chart("No albums met the minimum track count")

        dff = df_sorted.head(10)
        labels = dff["album_name"].astype(str).tolist()
        ticktext = wrap_or_truncate_labels(labels)
        left_margin = compute_left_margin(ticktext)

        # Get album_score values
        album_scores = (
            dff["album_score"].fillna(0.0)
            if "album_score" in dff.columns
            else pd.Series([0.0] * len(dff))
        )

        # Get MQPC for tooltip
        mqpc_values = (
            dff["mqpc"].fillna(0.0) if "mqpc" in dff.columns else pd.Series([0.0] * len(dff))
        )

        # Extract track_details if available
        track_details_list = []
        if "track_details" in dff.columns:
            for td in dff["track_details"]:
                if isinstance(td, list):
                    track_details_list.append(td)
                else:
                    track_details_list.append([])
        else:
            track_details_list = [[] for _ in range(len(dff))]

        series_data = [
            {
                "y": float(score) if pd.notna(score) else 0.0,
                "custom": {
                    "album": str(al),
                    "artist": str(ar),
                    "mqpc": float(mqpc) if pd.notna(mqpc) else 0.0,
                    "track_details": tracks,
                },
            }
            for al, ar, score, mqpc, tracks in zip(
                labels,
                dff.get("artist", pd.Series([""] * len(dff))).fillna(""),
                album_scores,
                mqpc_values,
                track_details_list,
                strict=False,
            )
        ]
        return {
            "chart": {
                "type": "bar",
                "height": 440,
                "marginLeft": left_margin,
                "style": {"fontFamily": "Segoe UI, sans-serif"},
            },
            "title": {"text": None},
            "credits": {"enabled": False},
            "legend": {"enabled": False},
            "colors": ["#1DB954"],
            "xAxis": {
                "categories": ticktext,
                "labels": {"style": {"fontSize": "10px"}},
            },
            "yAxis": {
                "title": {"text": "Album Score"},
                "gridLineWidth": 1,
            },
            "plotOptions": {
                "series": {
                    "cursor": "pointer",
                    "point": {"events": {"click": chart_fn("albumTrackDetails")}},
                    "dataLabels": {
                        "enabled": True,
                        "style": {
                            "textOutline": "none",
                        },
                        "crop": False,
                        "overflow": "allow",
                        "format": "{y:.1f}",
                    },
                }
            },
            "tooltip": {"formatter": chart_fn("topAlbumTooltip")},
            "series": [{"name": "Album Score", "data": series_data}],
        }

    @app.callback(
        Output("top-genres-options", "data"),
        # theme-store is deliberately NOT an Input here: the clientside
        # renderer applies the theme and merges it over these options, so a
        # dark-mode flip must not re-run this server callback (it would
        # re-parse the whole filter payload and rebuild every chart).
        [Input("tab-1-data", "data")],
    )
    def render_top_genres_figure(data):
        if not data or "top_genres_sunburst" not in data:
            return empty_chart("No genre data for this selection")
        sb = pd.read_json(StringIO(data["top_genres_sunburst"]), orient="split")

        if sb.empty or not {"parent", "child", "value"} <= set(sb.columns):
            return empty_chart("No genre data for this selection")
        data_points = sunburst_points(sb)
        if not data_points:
            return empty_chart("No genre data for this selection")
        return {
            "chart": {"height": 450},
            "title": {"text": None},
            "credits": {"enabled": False},
            # No "colors" here: the clientside theme's categorical palette
            # always replaced the seven-green list this used to send.
            "tooltip": {
                # HTML is safe here: the registered formatter escapes names.
                "useHTML": True,
                # "Tagged plays", not "Plays": an artist carrying three genre
                # tags contributes a play to all three wedges, so these values
                # sum to more than the number of plays.
                "formatter": chart_fn("genreSunburstTooltip"),
            },
            "series": [
                {
                    "type": "sunburst",
                    "data": data_points,
                    "allowDrillToNode": True,
                    "levels": [
                        {"level": 1, "dataLabels": {"rotationMode": "perpendicular"}},
                        {"level": 2, "colorByPoint": True},
                    ],
                }
            ],
        }

    @app.callback(
        Output("detailed-stats", "children"),
        Input("tab-1-data", "data"),
    )
    def render_stats_table(data):
        if not data or "stats_summary" not in data:
            return []

        return create_stats_table(data["stats_summary"])

    @app.callback(
        Output("daily-song-heatmap-options", "data"),
        # theme-store is deliberately NOT an Input here: the clientside
        # renderer applies the theme and merges it over these options, so a
        # dark-mode flip must not re-run this server callback (it would
        # re-parse the whole filter payload and rebuild every chart).
        [Input("tab-1-data", "data")],
    )
    def render_daily_heatmap(data):
        """Line of the top song's plays per day, with every day in the range.

        Days with no listening plot as 0 rather than being skipped, and days
        whose top song was played once are shown: the old version dropped
        both, which on a typical year hid most of the calendar.
        """
        if not data or "daily_counts" not in data:
            return empty_chart("No daily play data for this selection")
        days = pd.read_json(StringIO(data["daily_counts"]), orient="split")
        if days.empty:
            return empty_chart("No daily play data for this selection")

        days["date"] = pd.to_datetime(days["date"])
        days = days.set_index("date").reindex(
            pd.date_range(days["date"].min(), days["date"].max(), freq="D")
        )
        data_pts = [
            {
                "x": int(day.timestamp() * 1000),
                "y": int(top) if pd.notna(top) else 0,
                "custom": {
                    "total": int(total) if pd.notna(total) else 0,
                    "top_songs": songs if isinstance(songs, str) and songs else "No plays",
                },
            }
            for day, top, total, songs in zip(
                days.index,
                days["top_play_count"],
                days["play_count"],
                days["top_songs"],
                strict=True,
            )
        ]

        return {
            "chart": {"type": "line", "height": 400, "zoomType": "x"},
            # The card heading already says what this is.
            "title": {"text": None},
            "credits": {"enabled": False},
            "legend": {"enabled": False},
            "xAxis": {"type": "datetime", "title": {"text": "Date"}},
            "yAxis": {"title": {"text": "Plays of the day's most-played song"}, "min": 0},
            "tooltip": {"useHTML": True, "formatter": chart_fn("dailyTopSongTooltip")},
            "plotOptions": {
                "line": {"lineWidth": 1.5, "marker": {"enabled": False, "radius": 2}},
            },
            "series": [{"name": "Top song plays", "data": data_pts}],
        }

    # Each options store above is drawn by the same clientside renderer.
    for container_id, options_id in (
        ("top-tracks-container", "top-tracks-options"),
        ("top-artists-container", "top-artists-options"),
        ("top-albums-container", "top-albums-options"),
        ("top-genres-container", "top-genres-options"),
        ("daily-song-heatmap-container", "daily-song-heatmap-options"),
    ):
        register_highcharts_renderer(app, container_id, options_id)
