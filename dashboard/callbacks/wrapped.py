"""Wrapped tab: one filtered data store, then a callback per figure.

The expensive filtering and metric work happens once in `update_tab_1_data`,
which writes its results to `tab-1-data`; every chart below reads that store.
`theme-store` is deliberately not an input to any of them -- the clientside
renderer merges the current theme over the options it is given, so flipping to
dark mode must not re-run the queries.
"""

from __future__ import annotations

from datetime import datetime
from io import StringIO

import pandas as pd
from dash import Dash, Input, Output, State
from dash.exceptions import PreventUpdate

from dashboard.callbacks.cache import (
    TOP_ALBUMS_CACHE,
    TOP_GENRES_WRAPPED_CACHE,
    make_wrapped_cache_key,
)
from dashboard.callbacks.helpers import (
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
    get_top_artist_genres,
)
from src.preprocessing import get_filtered_plays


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


def register(app: Dash, df: pd.DataFrame) -> None:
    """Register the Wrapped tab's data store, figures and chart renderers.

    Args:
        app: Dash application instance.
        df: The startup bounds frame (`user_id`, local-time `ts`), which gives
            each user's years for the year dropdown.
    """
    user_years, all_years = years_by_user(df)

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
        came back empty. A year named in the URL wins (the URL is kept in step
        with the dropdown, so after load this is the current year); then the
        current year if still valid; otherwise the user's latest year.
        """
        years = user_years.get(str(user_id), []) if user_id else all_years
        options = [{"label": str(year), "value": year} for year in years]
        url_year = parse_url_state(search).get("year")
        if url_year and url_year.isdigit() and int(url_year) in years:
            return options, int(url_year)
        if current_year in years:
            return options, current_year
        return options, (years[-1] if years else None)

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
        ],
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
    ):
        """Serialize filtered data for Wrapped tab to a single store.

        Returns JSON-serialized DataFrames and preformatted stats summary.
        """
        if not selected_year or not user_id:
            # No context; leave store unchanged to avoid clearing graphs
            raise PreventUpdate

        with db_cursor() as con:
            filtered = get_filtered_plays(
                con,
                user_id=user_id,
                start_date=datetime(selected_year, 1, 1),
                end_date=datetime(selected_year, 12, 31),
                exclude_december=exclude_december,
                remove_incognito=remove_incognito,
                excluded_tracks=excluded_tracks,
                excluded_artists=excluded_artists,
                excluded_albums=excluded_albums,
                excluded_genres=excluded_genres,
            )

            # Compute per-section aggregates (with small LRU caches where applicable)
            top_tracks = get_most_played_tracks(filtered, con=con, limit=10)
            top_artists = get_most_played_artists(filtered, con=con, limit=10)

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
            cached_albums = TOP_ALBUMS_CACHE.get(w_key)
            if cached_albums is None:
                top_albums = get_top_albums(filtered, con=con)
                TOP_ALBUMS_CACHE.set(w_key, top_albums)
            else:
                top_albums = cached_albums

            cached_top_genres = TOP_GENRES_WRAPPED_CACHE.get(w_key)
            if cached_top_genres is None:
                top_genres = get_top_artist_genres(filtered, con=con)
                TOP_GENRES_WRAPPED_CACHE.set(w_key, top_genres)
            else:
                top_genres = cached_top_genres

            sb_rows = get_genre_sunburst_rows(filtered, con=con)
            # One row per day, not one per (day, song): the per-song frame was
            # ~460k rows (21 MB of JSON) on a full history, shipped to the
            # browser on every filter change to draw a few hundred points.
            daily_counts = get_playcount_by_day(filtered, con=con)

            return {
                "top_tracks": top_tracks.to_json(orient="split"),
                "top_artists": top_artists.to_json(orient="split"),
                # Only the chart's ten albums: the full frame, track lists
                # and all, ran to ~800 KB for a busy year.
                "top_albums": top_albums.head(10).to_json(orient="split"),
                "top_genres": top_genres.to_json(orient="split"),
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

        artists = (
            dff.get("track_artist")
            if "track_artist" in dff.columns
            else (dff.get("artist") if "artist" in dff.columns else pd.Series([""] * len(dff)))
        )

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
            "tooltip": {
                "useHTML": True,
                "pointFormat": "Track: {point.custom.track}<br/>Artist: {point.custom.artist}<br/>Plays: {point.y}",
            },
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
            "tooltip": {
                "useHTML": True,
                "pointFormat": "Artist: {point.custom.artist}<br/>Unique Tracks: {point.custom.unique}<br/>Plays: {point.y}",
            },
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
                    "point": {
                        "events": {
                            "click": """function() {
                                var albumName = this.custom.album;
                                var artist = this.custom.artist;
                                var trackDetails = this.custom.track_details || [];

                                var detailsDiv = document.getElementById('album-track-details');
                                var titleDiv = document.getElementById('album-track-details-title');
                                var tableDiv = document.getElementById('album-track-details-table');

                                if (!detailsDiv || !titleDiv || !tableDiv) return;

                                // Toggle if clicking same album
                                if (window.__SELECTED_ALBUM === albumName && detailsDiv.style.display !== 'none') {
                                    detailsDiv.style.display = 'none';
                                    window.__SELECTED_ALBUM = null;
                                    return;
                                }

                                window.__SELECTED_ALBUM = albumName;
                                titleDiv.textContent = albumName + ' - ' + artist;

                                // Build table HTML
                                var html = '<table style="width: 100%; border-collapse: collapse; margin-top: 10px;">';
                                html += '<thead><tr style="border-bottom: 2px solid #1DB954;">';
                                html += '<th style="text-align: left; padding: 8px;">Track</th>';
                                html += '<th style="text-align: right; padding: 8px;">Play Count</th>';
                                html += '</tr></thead><tbody>';

                                trackDetails.forEach(function(track, idx) {
                                    var bgColor = idx % 2 === 0 ? 'rgba(29, 185, 84, 0.05)' : 'transparent';
                                    html += '<tr style="background-color: ' + bgColor + ';">';
                                    html += '<td style="padding: 8px;">' + track.track_name + '</td>';
                                    html += '<td style="text-align: right; padding: 8px;">' + track.play_count + '</td>';
                                    html += '</tr>';
                                });

                                html += '</tbody></table>';
                                tableDiv.innerHTML = html;
                                detailsDiv.style.display = 'block';
                            }"""
                        }
                    },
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
            "tooltip": {
                "useHTML": True,
                "pointFormat": "Album: {point.custom.album}<br/>Artist: {point.custom.artist}<br/>Album Score: {point.y:.1f}<br/>MQPC: {point.custom.mqpc:.1f}",
            },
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

        if sb.empty:
            return empty_chart("No genre data for this selection")

        def slug(s: str) -> str:
            return (s or "").lower().replace(" ", "-")

        data_points: list[dict] = []
        data_points.append({"id": "root", "name": "Genres"})
        for p in sorted({str(x) for x in sb["parent"].unique()}):
            if not p:
                continue
            data_points.append({"id": f"p::{slug(p)}", "parent": "root", "name": p})
        for _, r in sb.iterrows():
            p = str(r.get("parent", ""))
            c = str(r.get("child", ""))
            v = int(r.get("value", 0) or 0)
            if not p or not c or v <= 0:
                continue
            point = {
                "id": f"c::{slug(p)}::{slug(c)}",
                "parent": f"p::{slug(p)}",
                "name": c,
                "value": v,
            }
            # get_genre_sunburst_rows renders top_artists as one string.
            top_artists = r.get("top_artists")
            if isinstance(top_artists, str) and top_artists:
                point["custom"] = {"top_artists": top_artists}
            data_points.append(point)
        return {
            "chart": {"height": 450},
            "title": {"text": None},
            "credits": {"enabled": False},
            # No "colors" here: the clientside theme's categorical palette
            # always replaced the seven-green list this used to send.
            "tooltip": {
                "useHTML": True,
                # "Tagged plays", not "Plays": an artist carrying three genre
                # tags contributes a play to all three wedges, so these values
                # sum to more than the number of plays.
                "formatter": "function(){var ta=(this.point.custom&&this.point.custom.top_artists)?('<br/>Top Artists: '+this.point.custom.top_artists):'';return this.point.name+'<br/>Tagged plays: '+this.point.value+ta;}",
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
            "tooltip": {
                "useHTML": True,
                "formatter": (
                    "function(){var c=this.point.custom||{};"
                    "return '<b>'+Highcharts.dateFormat('%Y-%m-%d', this.x)+'</b>'"
                    "+'<br/>Top song plays: '+this.y"
                    "+'<br/>Top song(s): '+(c.top_songs||'No plays')"
                    "+'<br/>All plays that day: '+(c.total||0);}"
                ),
            },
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
