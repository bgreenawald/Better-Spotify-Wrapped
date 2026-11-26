from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import duckdb
import numpy as np
import pandas as pd

from src.metrics.play_filter import build_play_filter
from src.metrics.utils import ARTIST_GENRE_LABELS_SQL, local_ts_sql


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
    - `track_isrc` (TEXT, nullable): as stored; what identifies the recording
    - `artist_genres` (tuple): "Child (Parent)" labels for the primary artist
    - `reason_start`, `reason_end`, `skipped`, `incognito_mode`, `track_id`

    Notes:
    - Excluding by artists/albums requires populated `bridge_track_artists` and
      `dim_albums`. If those tables are empty, the filters are effectively ignored.
    - Excluding by genres uses `artist_genres` + `dim_genres.name`. If unpopulated,
      no rows are excluded.

    Raises:
        ValueError: If `start_date` or `end_date` is given but is not a date.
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
                t.track_isrc,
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
            p.track_isrc,
            aga.artist_genres
        FROM plays p
        LEFT JOIN ({ARTIST_GENRE_LABELS_SQL}) aga ON aga.artist_id = p.artist_id
    """

    try:
        df = con.execute(sql, play_filter.params).df()
    finally:
        play_filter.release(con)

    # Genres arrive as lists, or missing (None/NA) for an artist with none;
    # tuples keep them hashable for the pandas operations downstream.
    df["artist_genres"] = [
        tuple(v) if isinstance(v, list | tuple | np.ndarray) else () for v in df["artist_genres"]
    ]
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    return df
