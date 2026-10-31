from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Sequence

import duckdb
import numpy as np
import pandas as pd

from src.metrics.play_filter import build_play_filter
from src.metrics.utils import ARTIST_GENRE_LABELS_SQL, local_ts_sql

logger = logging.getLogger(__name__)


def filter_songs(
    history_df: pd.DataFrame,
    user_id: str | None = None,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
    exclude_december: bool = True,
    remove_incognito: bool = True,
    excluded_tracks: list[str] | None = None,
    excluded_artists: list[str] | None = None,
    excluded_albums: list[str] | None = None,
    excluded_genres: list[str] | None = None,
    allow_missing_user_column: bool = False,
) -> pd.DataFrame:
    """Filter listening history based on various criteria.

    Applies filters to exclude podcasts, out-of-range dates, skipped tracks,
    zero playtime, unknown reasons, incognito mode, and optional exclusions
    of specific tracks, artists, albums, or genres.

    Args:
        history_df (pd.DataFrame): Spotify listening history.
        start_date (Optional[pd.Timestamp]): Minimum timestamp (inclusive).
        end_date (Optional[pd.Timestamp]): Maximum timestamp (inclusive).
        exclude_december (bool): Exclude plays from December if True.
        remove_incognito (bool): Exclude incognito-mode plays if True.
        excluded_tracks (Optional[List[str]]): Track names to exclude.
        excluded_artists (Optional[List[str]]): Artist names to exclude.
        excluded_albums (Optional[List[str]]): Album names to exclude.
        excluded_genres (Optional[List[str]]): Genres to exclude.

    Returns:
        pd.DataFrame: Filtered DataFrame containing plays that match criteria.
    """

    history_df = history_df.copy()
    # Ensure 'ts' is datetime (coerce invalid values to NaT)
    if not pd.api.types.is_datetime64_any_dtype(history_df["ts"]):
        history_df["ts"] = pd.to_datetime(history_df["ts"], errors="coerce")
    # Always provide explicit year/month/day columns for consistent grouping/filtering
    history_df["year"] = history_df["ts"].dt.year
    history_df["month"] = history_df["ts"].dt.month
    history_df["day"] = history_df["ts"].dt.day

    mask = pd.Series(True, index=history_df.index)

    # Optional user filter
    if user_id is not None:
        if "user_id" not in history_df.columns:
            if not allow_missing_user_column:
                raise ValueError(
                    f"user_id filtering requested ({repr(user_id)}), but 'user_id' column is missing from history_df"
                )
        else:
            mask &= history_df["user_id"].eq(user_id)

    # Exclude episodes (podcasts) when column exists and filter to rows with track URI if present
    if "episode_name" in history_df.columns:
        mask &= history_df["episode_name"].isna()
    if "spotify_track_uri" in history_df.columns:
        mask &= history_df["spotify_track_uri"].notna()

    # Apply date range filters
    if start_date is not None:
        mask &= history_df["ts"] >= start_date
    if end_date is not None:
        mask &= history_df["ts"] <= end_date

    # Optionally exclude plays in December
    if exclude_december:
        mask &= history_df["ts"].dt.month < 12

    # Remove skipped tracks and zero-playtime sessions (default-safe if columns absent)
    if "skipped" in history_df.columns:
        mask &= ~history_df["skipped"].fillna(False)
    ms_series = history_df.get("ms_played")
    if ms_series is not None:
        ms_series_coerced = pd.to_numeric(ms_series, errors="coerce").fillna(0)
        mask &= ms_series_coerced > 0

    # Exclude plays with unknown start or end reasons
    rs = history_df.get("reason_start")
    if rs is not None:
        mask &= rs.ne("unknown").fillna(True)
    re = history_df.get("reason_end")
    if re is not None:
        mask &= re.ne("unknown").fillna(True)

    # Optionally remove incognito-mode plays
    if remove_incognito and "incognito_mode" in history_df.columns:
        mask &= ~history_df["incognito_mode"].fillna(False)

    # Optionally exclude specific tracks, artists, albums
    if excluded_tracks and "master_metadata_track_name" in history_df.columns:
        mask &= ~history_df["master_metadata_track_name"].isin(excluded_tracks)
    if excluded_artists and "master_metadata_album_artist_name" in history_df.columns:
        mask &= ~history_df["master_metadata_album_artist_name"].isin(excluded_artists)
    if excluded_albums and "master_metadata_album_album_name" in history_df.columns:
        mask &= ~history_df["master_metadata_album_album_name"].isin(excluded_albums)

    # Optionally exclude plays by genre
    if excluded_genres and "artist_genres" in history_df.columns:
        excluded_genres_set = {g.lower() for g in excluded_genres}
        mask &= ~history_df["artist_genres"].apply(
            lambda genres: (
                any(str(g).lower() in excluded_genres_set for g in genres)
                if hasattr(genres, "__iter__") and not isinstance(genres, str)
                else (
                    str(genres).lower() in excluded_genres_set
                    if genres is not None and not pd.isna(genres)
                    else False
                )
            )
        )

    return history_df.loc[mask].copy()


# --- DuckDB-backed filtering ---


def get_filtered_plays(
    con: duckdb.DuckDBPyConnection,
    *,
    user_id: str,
    start_date: pd.Timestamp | dt.datetime | str | None = None,
    end_date: pd.Timestamp | dt.datetime | str | None = None,
    exclude_december: bool = True,
    remove_incognito: bool = True,
    excluded_tracks: Sequence[str] | None = None,
    excluded_artists: Sequence[str] | None = None,
    excluded_albums: Sequence[str] | None = None,
    excluded_genres: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Fetch filtered plays for a user from DuckDB, returning a pandas DataFrame.

    Which plays count is decided by `build_play_filter`, the same builder the
    Social tab uses. Returned columns:

    - `ts` (TIMESTAMP): play time, in display-local time
    - `ms_played` (INT): duration_ms
    - `spotify_track_uri` (TEXT): synthesized `spotify:track:{track_id}`
    - `master_metadata_track_name` (TEXT): from dim_tracks.track_name
    - `master_metadata_album_artist_name` (TEXT, nullable): primary artist name
    - `master_metadata_album_album_name` (TEXT, nullable): album name
    - `artist_id` (TEXT, nullable)
    - `artist_genres` (tuple): "Child (Parent)" labels for the primary artist
    - `reason_start`, `reason_end`, `skipped`, `incognito_mode`, `track_id`

    Notes:
    - Excluding by artists/albums requires populated `bridge_track_artists` and
      `dim_albums`. If those tables are empty, the filters are effectively ignored.
    - Excluding by genres uses `artist_genres` + `dim_genres.name`. If unpopulated,
      no rows are excluded.
    """
    play_filter = build_play_filter(
        con,
        user_ids=[user_id],
        start_date=start_date,
        end_date=end_date,
        exclude_december=exclude_december,
        remove_incognito=remove_incognito,
        excluded_tracks=excluded_tracks,
        excluded_artists=excluded_artists,
        excluded_albums=excluded_albums,
        excluded_genres=excluded_genres,
    )

    # played_at is stored as naive UTC. Bucketing and filtering both happen in
    # display-local time, so a late-evening play is not pushed into the next
    # day, month or year. DISPLAY_TIMEZONE=UTC restores the old behavior.
    sql = f"""
        WITH plays AS (
            SELECT
                {local_ts_sql("p.played_at")} AS ts,
                p.duration_ms AS ms_played,
                p.reason_start,
                p.reason_end,
                p.skipped,
                p.incognito_mode,
                p.track_id,
                t.track_name,
                t.album_id,
                ar.artist_id,
                ar.artist_name,
                al.album_name
            FROM fact_plays p
            {play_filter.joins}
            WHERE {play_filter.where}
        )
        SELECT
            p.ts,
            p.ms_played,
            p.reason_start,
            p.reason_end,
            p.skipped,
            p.incognito_mode,
            p.track_id,
            'spotify:track:' || p.track_id AS spotify_track_uri,
            p.track_name AS master_metadata_track_name,
            p.artist_id,
            p.artist_name AS master_metadata_album_artist_name,
            p.album_name AS master_metadata_album_album_name,
            aga.artist_genres
        FROM plays p
        LEFT JOIN ({ARTIST_GENRE_LABELS_SQL}) aga ON aga.artist_id = p.artist_id
    """

    df = con.execute(sql, play_filter.params).df()

    # Genres arrive as lists, or missing (None/NA) for an artist with none;
    # tuples keep them hashable for the pandas operations downstream.
    df["artist_genres"] = [
        tuple(v) if isinstance(v, list | tuple | np.ndarray) else () for v in df["artist_genres"]
    ]
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    return df
