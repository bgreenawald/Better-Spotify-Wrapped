from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.metrics.albums import gini_coefficient, normalized_entropy, shannon_entropy
from src.metrics.utils import (
    REPRESENTATIVE_ARTIST_SQL,
    REPRESENTATIVE_TRACK_SQL,
    artist_key_series,
    artist_key_sql,
    duck_connection,
    effective_artist_genres_sql,
    frame_for_sql,
    plays_recording_key,
    primary_artist_plays_sql,
    temp_views,
    top_names_sql,
    track_play_counts,
    with_track_id,
)

# Result schemas, shared by the populated and the empty return paths.
MONTHLY_COLUMNS = [
    "month",
    "unique_tracks",
    "unique_artists",
    "plays",
    "avg_completion_pct",
    "total_hours",
    "avg_hours_per_day",
]
GENRE_TREND_COLUMNS = [
    "month",
    "genre",
    "month_plays",
    "play_count",
    "percentage",
    "top_artists",
    "rank",
]
ARTIST_TREND_COLUMNS = [
    "month",
    "artist",
    "play_count",
    "unique_tracks",
    "percentage",
    "avg_duration_min",
    "top_tracks",
    "rank",
    "artist_id",
    "artist_key",
]
TRACK_TREND_COLUMNS = [
    "month",
    "track",
    "artist",
    "track_artist",
    "play_count",
    "percentage",
    "avg_duration_min",
    "rank",
    "recording_key",
]

_PLAY_TEXT_COLUMNS = (
    "master_metadata_track_name",
    "master_metadata_album_artist_name",
    "artist_id",
    "track_id",
)


def get_listening_time_by_month(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
) -> pd.DataFrame:
    """Calculate total listening time by month (DuckDB-only).

    Args:
        filtered_df (pd.DataFrame): Filtered Spotify listening history. Must
            contain 'ts' and 'ms_played'; 'master_metadata_track_name',
            'master_metadata_album_artist_name', 'track_id' and 'artist_id'
            are used when present.
        db_path (str | Path | None): Optional DuckDB database path if `con` not provided.
        con (Any | None): DuckDB connection to use.

    Returns:
        pd.DataFrame: Monthly listening statistics with columns:
            - month (str): Year-month in 'YYYY-MM' format
            - unique_tracks (int): Number of unique recordings
            - unique_artists (int): Number of unique artists
            - plays (int), avg_completion_pct (float)
            - total_hours (float): Total listening time in hours
            - avg_hours_per_day (float): Average listening time per day
    """
    # Empty input → empty output with the same columns as a populated one
    if filtered_df.empty:
        return pd.DataFrame(columns=MONTHLY_COLUMNS)

    with duck_connection(con, db_path) as con, temp_views(con) as register:
        df = frame_for_sql(with_track_id(filtered_df), ("ts", "ms_played"), text=_PLAY_TEXT_COLUMNS)
        rel = register("df_monthly_in", df)

        isrc_join, recording_key = plays_recording_key(con)
        artist_key = artist_key_sql("p.artist_id", "p.master_metadata_album_artist_name")
        # dim_tracks.duration_ms is the track's length; fact_plays.duration_ms
        # (aliased ms_played here) is how much of it was actually played.
        track_length = "dt.duration_ms" if isrc_join else "NULL"
        sql = f"""
            WITH base AS (
                -- Counted by identity, not by display name: distinct
                -- recordings (ISRC, falling back to track_id) and distinct
                -- artist ids. Counting distinct names merged two different
                -- songs sharing a title and split an artist who was renamed.
                SELECT CAST(DATE_TRUNC('month', p.ts) AS DATE) AS month_start,
                       p.ms_played,
                       {recording_key} AS recording_key,
                       {track_length} AS track_length_ms,
                       {artist_key} AS artist_key
                FROM {rel} p
                {isrc_join}
                WHERE p.ts IS NOT NULL
            ), monthly AS (
                SELECT month_start,
                       SUM(ms_played) AS ms_played,
                       COUNT(DISTINCT recording_key) AS unique_tracks,
                       COUNT(DISTINCT artist_key) AS unique_artists,
                       -- Plays are unweighted by duration everywhere else, so
                       -- report how complete they were: listened ms over the
                       -- track's own length. A month of half-finished tracks
                       -- otherwise looks the same as a month of full ones.
                       AVG(
                           CASE
                               WHEN COALESCE(track_length_ms, 0) > 0
                               THEN LEAST(ms_played::DOUBLE / track_length_ms, 1.0)
                           END
                       ) AS avg_completion,
                       COUNT(*) AS plays
                FROM base
                GROUP BY 1
            ), bounds AS (
                SELECT MIN(CAST(ts AS DATE)) AS first_day,
                       MAX(CAST(ts AS DATE)) AS last_day
                FROM {rel}
            ), days AS (
                -- Days of this month that actually fall inside the observed
                -- range. Dividing by the full calendar month made the first
                -- and current months read low, since only part of them is
                -- covered by the data.
                SELECT m.month_start,
                       CAST(DATE_DIFF('day',
                           GREATEST(m.month_start, b.first_day),
                           LEAST(
                               CAST(m.month_start + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE),
                               b.last_day
                           )
                       ) + 1 AS INTEGER) AS days_observed
                FROM monthly m CROSS JOIN bounds b
            )
            SELECT strftime(m.month_start, '%Y-%m') AS month,
                   m.unique_tracks,
                   m.unique_artists,
                   m.plays,
                   ROUND(100.0 * m.avg_completion, 1) AS avg_completion_pct,
                   ROUND(m.ms_played / (1000.0 * 60.0 * 60.0), 2) AS total_hours,
                   ROUND((m.ms_played / (1000.0 * 60.0 * 60.0)) / NULLIF(d.days_observed, 0), 2)
                       AS avg_hours_per_day
            FROM monthly m
            JOIN days d USING (month_start)
            ORDER BY m.month_start
        """
        return con.execute(sql).df()[MONTHLY_COLUMNS].reset_index(drop=True)


def get_genre_trends(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
    min_month_plays: int = 0,
) -> pd.DataFrame:
    """Calculate genre listening trends over time (DuckDB-only).

    `min_month_plays` suppresses months too thin to rank meaningfully: with no
    threshold a month holding three plays can crown a genre #1 alongside a
    month of six hundred. The returned `month_plays` column carries each
    month's total so a caller can mark thin months instead of dropping them.

    Uses the normalized schema (see DDL.sql). As in `get_top_artist_genres`,
    a play counts once per genre tag on its primary artist, a parent genre is
    not counted alongside its own subgenre on the same artist, and inactive
    genres are left out.

    Args:
        filtered_df (pd.DataFrame): Filtered Spotify listening history. Must contain
            'ts' and 'track_id' (or 'spotify_track_uri') columns.
        db_path: Optional DuckDB database path (if `con` not provided).
        con: Optional DuckDB connection to use.
        min_month_plays: Drop months whose genre-tagged plays fall below this.

    Returns:
        pd.DataFrame: Genre trends with columns:
            - month (str): 'YYYY-MM'
            - genre (str)
            - month_plays (int): genre-tagged plays in the month
            - play_count (int)
            - percentage (float): share of the month's genre-tagged plays
            - top_artists (str)
            - rank (int): dense rank of genre by plays within month
    """
    if filtered_df.empty:
        return pd.DataFrame(columns=GENRE_TREND_COLUMNS)

    with duck_connection(con, db_path) as con, temp_views(con) as register:
        plays = track_play_counts(
            filtered_df.assign(month=filtered_df["ts"].dt.strftime("%Y-%m")), by=("month",)
        )
        if plays.empty:
            return pd.DataFrame(columns=GENRE_TREND_COLUMNS)

        rel = register("df_plays", plays)
        plays_sql = primary_artist_plays_sql(rel, plays)
        # One pass: per (month, genre, artist) plays, from which the genre
        # totals, percentages, ranks and top artists are all derived.
        sql = f"""
            WITH genre_artist_month AS (
                SELECT p.month,
                       g.name AS genre,
                       a.artist_name AS artist,
                       SUM(p.play_count) AS artist_plays
                FROM {plays_sql} p
                JOIN dim_artists a ON a.artist_id = p.artist_id
                JOIN {effective_artist_genres_sql(con)} ag ON ag.artist_id = p.artist_id
                JOIN dim_genres g ON g.genre_id = ag.genre_id
                WHERE p.month IS NOT NULL
                GROUP BY 1, 2, 3
            ),
            artist_ranked AS (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY month, genre ORDER BY artist_plays DESC, artist
                       ) AS rn
                FROM genre_artist_month
            ),
            genre_month AS (
                SELECT month, genre,
                       SUM(artist_plays) AS play_count,
                       {top_names_sql("artist", "artist_plays")}
                           FILTER (WHERE rn <= 2) AS top_artists
                FROM artist_ranked
                GROUP BY 1, 2
            ),
            monthly_totals AS (
                SELECT month, SUM(play_count) AS total_plays
                FROM genre_month
                GROUP BY 1
            )
            SELECT gm.month,
                   gm.genre,
                   CAST(mt.total_plays AS BIGINT) AS month_plays,
                   CAST(gm.play_count AS BIGINT) AS play_count,
                   ROUND((gm.play_count::DOUBLE / NULLIF(mt.total_plays, 0)) * 100, 2) AS percentage,
                   COALESCE(gm.top_artists, '') AS top_artists,
                   -- Dense rank with no tiebreaker in the window, so genuinely
                   -- tied entities share a rank. Adding a unique tiebreaker here
                   -- made DENSE_RANK behave exactly like ROW_NUMBER, so ties
                   -- never shared a rank and the order was alphabetical.
                   DENSE_RANK() OVER (PARTITION BY gm.month ORDER BY gm.play_count DESC) AS rank
            FROM genre_month gm
            JOIN monthly_totals mt USING (month)
            WHERE mt.total_plays >= ?
            ORDER BY gm.month, gm.play_count DESC, gm.genre
        """
        out = con.execute(sql, [max(0, int(min_month_plays))]).df()
    if out.empty:
        return pd.DataFrame(columns=GENRE_TREND_COLUMNS)
    return out[GENRE_TREND_COLUMNS].reset_index(drop=True)


def get_artist_trends(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
) -> pd.DataFrame:
    """Calculate artist listening trends over time (DuckDB-only).

    Artists are keyed as in `get_most_played_artists` -- by `artist_id`,
    falling back to the name -- and shown under the same name, chosen over the
    whole frame rather than month by month. Keying by display name gave a
    renamed artist two lines and merged two artists who share a name, and the
    monthly rows could not be matched to the overall ranking. Plays that name
    no artist are left out.

    Args:
        filtered_df (pd.DataFrame): Filtered Spotify listening history. Must
            contain 'ts', 'master_metadata_album_artist_name',
            'master_metadata_track_name', and 'ms_played' columns; 'artist_id'
            and 'track_id' are used when present.
        db_path (str | Path | None): Optional DuckDB database path if `con` not provided.
        con (Any | None): DuckDB connection to use.

    Returns:
        pd.DataFrame: Artist trends with columns:
            - month (str)
            - artist (str)
            - play_count (int)
            - unique_tracks (int): distinct recordings
            - percentage (float)
            - avg_duration_min (float)
            - top_tracks (str): the artist's two most-played tracks that month
            - rank (int): dense rank of artist by plays within month
            - artist_id (str): '' when unknown
            - artist_key (str): the identity grouped by; joins to
              `get_most_played_artists`
    """
    # Empty input → empty output
    if filtered_df.empty:
        return pd.DataFrame(columns=ARTIST_TREND_COLUMNS)

    with duck_connection(con, db_path) as con, temp_views(con) as register:
        df = frame_for_sql(with_track_id(filtered_df), ("ts", "ms_played"), text=_PLAY_TEXT_COLUMNS)
        rel = register("df_artist_trends_in", df)
        isrc_join, recording_key = plays_recording_key(con)
        artist_key = artist_key_sql("p.artist_id", "p.master_metadata_album_artist_name")

        # One scan: per (month, artist, recording) counts, from which the
        # artist totals and each artist's top tracks are derived.
        sql = f"""
            WITH keyed AS (
                SELECT strftime(p.ts, '%Y-%m') AS month,
                       {artist_key} AS artist_key,
                       {recording_key} AS recording_key,
                       p.master_metadata_album_artist_name AS artist,
                       COALESCE(TRIM(p.artist_id), '') AS artist_id,
                       p.master_metadata_track_name AS track,
                       p.ms_played
                FROM {rel} p
                {isrc_join}
                WHERE p.ts IS NOT NULL
            ), artist_names AS (
                SELECT artist_key, {REPRESENTATIVE_ARTIST_SQL} AS shown
                FROM keyed
                WHERE artist_key IS NOT NULL
                GROUP BY 1
            ), track_names AS (
                SELECT recording_key, MODE(track ORDER BY track) AS track
                FROM keyed
                WHERE recording_key IS NOT NULL
                GROUP BY 1
            ), track_counts AS (
                SELECT month, artist_key, recording_key,
                       COUNT(*) AS track_plays,
                       SUM(ms_played) AS ms_played,
                       COUNT(ms_played) AS ms_count
                FROM keyed
                WHERE artist_key IS NOT NULL
                GROUP BY 1, 2, 3
            ), ranked AS (
                -- Untitled tracks rank last, so they cannot take one of the
                -- two named slots and then be filtered out of it.
                SELECT tc.*, tn.track,
                       ROW_NUMBER() OVER (
                           PARTITION BY tc.month, tc.artist_key
                           ORDER BY tn.track IS NULL, tc.track_plays DESC, tn.track,
                                    tc.recording_key
                       ) AS rn
                FROM track_counts tc
                LEFT JOIN track_names tn ON tn.recording_key = tc.recording_key
            ), metrics AS (
                SELECT month,
                       artist_key,
                       SUM(track_plays) AS play_count,
                       COUNT(recording_key) AS unique_tracks,
                       SUM(ms_played) / NULLIF(SUM(ms_count), 0) AS avg_duration_ms,
                       {top_names_sql("track", "track_plays")}
                           FILTER (WHERE rn <= 2 AND track IS NOT NULL) AS top_tracks
                FROM ranked
                GROUP BY 1, 2
            ), monthly_totals AS (
                SELECT month, SUM(play_count) AS total_plays FROM metrics GROUP BY 1
            )
            SELECT m.month,
                   n.shown.artist AS artist,
                   CAST(m.play_count AS BIGINT) AS play_count,
                   m.unique_tracks,
                   ROUND((m.play_count::DOUBLE / NULLIF(t.total_plays, 0)) * 100, 2) AS percentage,
                   (m.avg_duration_ms / (1000.0 * 60.0)) AS avg_duration_min,
                   COALESCE(m.top_tracks, '') AS top_tracks,
                   DENSE_RANK() OVER (PARTITION BY m.month ORDER BY m.play_count DESC) AS rank,
                   n.shown.artist_id AS artist_id,
                   m.artist_key
            FROM metrics m
            JOIN monthly_totals t USING (month)
            JOIN artist_names n USING (artist_key)
            ORDER BY m.month, m.play_count DESC, artist, m.artist_key
        """
        return con.execute(sql).df()[ARTIST_TREND_COLUMNS].reset_index(drop=True)


def get_track_trends(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
) -> pd.DataFrame:
    """Calculate track listening trends over time (DuckDB-only).

    Tracks are keyed by recording, as in `get_most_played_tracks`, and shown
    under the same title and artist, chosen over the whole frame. Keying by
    display name split one recording across its releases' spellings and
    merged different songs that share a title.

    Args:
        filtered_df (pd.DataFrame): Filtered Spotify listening history. Must
            contain 'ts', 'master_metadata_track_name',
            'master_metadata_album_artist_name', and 'ms_played' columns;
            'track_id' and 'artist_id' are used when present.
        db_path (str | Path | None): Optional DuckDB database path if `con` not provided.
        con (Any | None): DuckDB connection to use.

    Returns:
        pd.DataFrame: Track trends with columns:
            - month (str)
            - track (str)
            - artist (str)
            - track_artist (str)
            - play_count (int)
            - percentage (float)
            - avg_duration_min (float)
            - rank (int)
            - recording_key (str): the identity grouped by; joins to
              `get_most_played_tracks`. Two recordings can share a
              `track_artist` label, so join on this, not on the label.
    """
    if filtered_df.empty:
        return pd.DataFrame(columns=TRACK_TREND_COLUMNS)

    with duck_connection(con, db_path) as con, temp_views(con) as register:
        df = frame_for_sql(with_track_id(filtered_df), ("ts", "ms_played"), text=_PLAY_TEXT_COLUMNS)
        rel = register("df_track_trends_in", df)
        isrc_join, recording_key = plays_recording_key(con)

        sql = f"""
            WITH keyed AS (
                SELECT strftime(p.ts, '%Y-%m') AS month,
                       {recording_key} AS recording_key,
                       p.master_metadata_track_name AS track_name,
                       p.master_metadata_album_artist_name AS artist,
                       COALESCE(TRIM(p.artist_id), '') AS artist_id,
                       p.ms_played
                FROM {rel} p
                {isrc_join}
                WHERE p.ts IS NOT NULL
            ), names AS (
                SELECT recording_key, {REPRESENTATIVE_TRACK_SQL} AS shown
                FROM keyed
                WHERE recording_key IS NOT NULL
                GROUP BY 1
            ), metrics AS (
                SELECT month, recording_key,
                       COUNT(*) AS play_count,
                       AVG(ms_played) AS avg_duration_ms
                FROM keyed
                WHERE recording_key IS NOT NULL
                GROUP BY 1, 2
            ), totals AS (
                SELECT month, SUM(play_count) AS total_plays FROM metrics GROUP BY 1
            )
            SELECT m.month,
                   n.shown.track_name AS track,
                   n.shown.artist AS artist,
                   -- CONCAT_WS skips a missing side; `||` would null the label.
                   CONCAT_WS(' - ', n.shown.track_name, n.shown.artist) AS track_artist,
                   m.play_count,
                   ROUND((m.play_count::DOUBLE / NULLIF(t.total_plays, 0)) * 100, 2) AS percentage,
                   (m.avg_duration_ms / (1000.0 * 60.0)) AS avg_duration_min,
                   -- Dense rank with no tiebreaker in the window, so genuinely
                   -- tied entities share a rank. Adding a unique tiebreaker here
                   -- made DENSE_RANK behave exactly like ROW_NUMBER, so ties
                   -- never shared a rank and the order was alphabetical.
                   DENSE_RANK() OVER (PARTITION BY m.month ORDER BY m.play_count DESC) AS rank,
                   m.recording_key
            FROM metrics m
            JOIN totals t USING (month)
            JOIN names n USING (recording_key)
            ORDER BY m.month, m.play_count DESC, track_artist, m.recording_key
        """
        return con.execute(sql).df()[TRACK_TREND_COLUMNS].reset_index(drop=True)


def get_listening_diversity_by_month(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Per-month diversity of listening across artists.

    Answers "did I range widely this month, or replay the same few artists?",
    which no existing metric reported. Entropy is in bits; `entropy_norm`
    divides by log2(n) so months with different catalogue sizes are
    comparable; `gini` is the concentration view, where high means a few
    artists took most of the plays; `top_artist_share` is the single largest
    artist's share of the month.

    Computed in pandas from the plays frame alone, so it needs no database
    connection.

    Args:
        filtered_df: Plays, as returned by `get_filtered_plays`.

    Returns:
        One row per month with columns 'month', 'unique_artists', 'plays',
        'entropy', 'entropy_norm', 'gini' and 'top_artist_share' (0-100).
    """
    columns = [
        "month",
        "unique_artists",
        "plays",
        "entropy",
        "entropy_norm",
        "gini",
        "top_artist_share",
    ]
    if filtered_df is None or filtered_df.empty:
        return pd.DataFrame(columns=columns)

    needed = {"ts", "master_metadata_album_artist_name"}
    if not needed.issubset(filtered_df.columns):
        return pd.DataFrame(columns=columns)

    # Key by artist_id where available, matching how artists are counted
    # elsewhere, so a renamed artist is not two entities here either.
    df = pd.DataFrame({"ts": filtered_df["ts"], "artist_key": artist_key_series(filtered_df)})
    df = df.dropna(subset=["ts", "artist_key"])
    if df.empty:
        return pd.DataFrame(columns=columns)

    df["month"] = pd.to_datetime(df["ts"], errors="coerce").dt.strftime("%Y-%m")
    df = df.dropna(subset=["month"])

    rows: list[dict[str, Any]] = []
    for month, group in df.groupby("month", sort=True):
        counts = group["artist_key"].value_counts().tolist()
        plays = int(sum(counts))
        rows.append(
            {
                "month": str(month),
                "unique_artists": len(counts),
                "plays": plays,
                "entropy": round(shannon_entropy(counts), 4),
                "entropy_norm": round(normalized_entropy(counts), 4),
                "gini": round(gini_coefficient(counts), 4),
                "top_artist_share": round(100.0 * max(counts) / plays, 2) if plays else 0.0,
            }
        )

    return pd.DataFrame(rows, columns=columns)
