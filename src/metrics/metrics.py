from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.metrics.albums import (
    canonical_album_name,
    cluster_album_variants,
    compute_album_score,
    is_album_sized,
)
from src.metrics.utils import (
    ARTIST_GENRE_LABELS_SQL,
    column_exists,
    duck_connection,
    primary_artist_plays_sql,
    register_temp,
    top_names_sql,
    track_play_counts,
    with_track_id,
)

logger = logging.getLogger(__name__)

ALBUM_COLUMNS = [
    "album_name",
    "artist",
    "album_score",
    "mqpc",
    "t_eff_capped",
    "total_tracks",
    "tracks_played",
    "release_year",
    "track_details",
]


def _limit_clause(limit: int | None) -> tuple[str, list[int]]:
    """A `LIMIT ?` clause and its parameter, or nothing when unlimited."""
    if limit is not None and limit > 0:
        return "LIMIT ?", [int(limit)]
    return "", []


def get_most_played_tracks(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Most played tracks using DuckDB.

    Returns columns: 'track_artist', 'track_name', 'artist', 'artist_id',
    'artist_genres', 'play_count', 'percentage' (fraction of total plays).
    """
    if filtered_df.empty:
        return pd.DataFrame(
            columns=[
                "track_artist",
                "track_name",
                "artist",
                "artist_id",
                "artist_genres",
                "play_count",
                "percentage",
            ]
        )

    with duck_connection(con, db_path) as con:
        # Work on a reduced view; exclude artist_genres here to avoid object dtype issues in DuckDB
        df = with_track_id(filtered_df)[
            [
                "master_metadata_track_name",
                "master_metadata_album_artist_name",
                "artist_id",
                "track_id",
            ]
        ]
        rel = register_temp(con, "df_tracks_in", df)

        lim, lim_params = _limit_clause(limit)
        # Tracks are keyed by recording, not by display name. ISRC identifies a
        # recording across releases, so a song issued as a single and on an
        # album is one entity, while two different songs that share a name and
        # an artist stay separate. On the live data 14,560 ISRCs span more than
        # one track_id (up to 9 releases of one recording), and 10,892
        # (name, artist) pairs cover more than one recording -- so keying by
        # either track_id or name alone is wrong in a different direction.
        # The 9% of tracks without an ISRC fall back to their track_id.
        # ISRC lives in dim_tracks. When the schema is not attached (a bare
        # connection holding only the registered frame), fall back to track_id
        # and then to the title, so the function still works.
        has_tracks = column_exists(con, "dim_tracks", "track_isrc")
        isrc_join = "LEFT JOIN dim_tracks dt ON dt.track_id = p.track_id" if has_tracks else ""
        recording_key = (
            "COALESCE(NULLIF(TRIM(dt.track_isrc), ''), p.track_id, p.master_metadata_track_name)"
            if has_tracks
            else "COALESCE(p.track_id, p.master_metadata_track_name)"
        )
        sql = f"""
            WITH keyed AS (
                SELECT
                    {recording_key} AS recording_key,
                    p.master_metadata_track_name AS track_name,
                    p.master_metadata_album_artist_name AS artist,
                    COALESCE(p.artist_id, '') AS artist_id
                FROM {rel} p
                {isrc_join}
            ), plays AS (
                SELECT
                    recording_key,
                    COUNT(*) AS play_count,
                    -- A recording can carry slightly different titles across
                    -- releases; show the most frequent spelling. ORDER BY
                    -- breaks ties alphabetically: plain MODE() picked
                    -- arbitrarily, so identical calls could disagree.
                    MODE(track_name ORDER BY track_name) AS track_name,
                    MODE(artist ORDER BY artist) AS artist,
                    MODE(artist_id ORDER BY artist_id) AS artist_id
                FROM keyed
                WHERE recording_key IS NOT NULL
                GROUP BY 1
            ), totals AS (
                SELECT SUM(play_count) AS total_plays FROM plays
            )
            SELECT (p.track_name || ' - ' || p.artist) AS track_artist,
                   p.track_name, p.artist, p.artist_id,
                   p.play_count,
                   -- 0-100, matching every other metric that returns a
                   -- 'percentage' column (artists, genres, trends).
                   ROUND((p.play_count::DOUBLE / NULLIF(t.total_plays, 0)) * 100, 2) AS percentage,
                   -- Dense, so a tie at the LIMIT boundary is visible rather
                   -- than silently cut.
                   DENSE_RANK() OVER (ORDER BY p.play_count DESC) AS rank
            FROM plays p CROSS JOIN totals t
            ORDER BY p.play_count DESC, track_artist
            {lim}
        """
        res = con.execute(sql, lim_params).df()
        # Bring back artist_genres via a lightweight mapping from the filtered_df
        try:
            if "artist_genres" in filtered_df.columns and not res.empty:
                m = (
                    filtered_df[
                        [
                            "master_metadata_track_name",
                            "master_metadata_album_artist_name",
                            "artist_id",
                            "artist_genres",
                        ]
                    ]
                    .dropna(
                        subset=["master_metadata_track_name", "master_metadata_album_artist_name"]
                    )  # type: ignore[list-item]
                    .drop_duplicates(
                        subset=[
                            "master_metadata_track_name",
                            "master_metadata_album_artist_name",
                            "artist_id",
                        ]
                    )
                )
                m = m.rename(
                    columns={
                        "master_metadata_track_name": "track_name",
                        "master_metadata_album_artist_name": "artist",
                    }
                )
                m["artist_id"] = m["artist_id"].fillna("")
                res = res.merge(
                    m,
                    on=["track_name", "artist", "artist_id"],
                    how="left",
                )
        except Exception:
            logger.warning("Could not attach artist genres to top tracks", exc_info=True)
            res["artist_genres"] = [() for _ in range(len(res))]
        # Guarantee artist_genres exists and handle NaNs
        if not res.empty and "artist_genres" not in res.columns:
            res["artist_genres"] = [() for _ in range(len(res))]
        if not res.empty and "artist_genres" in res.columns:
            # Cannot use fillna with non-scalar tuple/list; coerce per-row instead
            res["artist_genres"] = res["artist_genres"].apply(
                lambda v: v if isinstance(v, list | tuple) else ()
            )
        # Ensure stable types
        if not res.empty:
            res["percentage"] = res["percentage"].fillna(0.0)
        return res


def get_top_albums(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
) -> pd.DataFrame:
    """Calculate top albums based on a robust album score metric.

    Uses DuckDB exclusively: provide `con` or `db_path` to query the schema in DDL.sql.

    The album score is computed as:
    1. MQPC: Mean of middle 50% of track play counts (sorted ascending)
    2. t_eff: Number of tracks with play_count >= 0.5 * MQPC, capped at 15
    3. size_factor: 1 + 0.3 * (t_eff_capped / 15)
    4. album_score: MQPC * size_factor

    Args:
        filtered_df: DataFrame already filtered by `filter_songs()` or
            `get_filtered_plays()`.
        db_path: Optional DuckDB database path (if `con` not provided).
        con: Optional DuckDB connection to use.

    The arithmetic and the name matching live in `src/metrics/albums.py` as
    pure functions; this function supplies the data and formats the result.

    Notes:
        - Plays are attributed by `track_id`. A track with the same name on
          another release (a compilation, a Greatest Hits) is a different
          track and is credited separately.
        - Editions of one album (Deluxe, Remastered, "Taylor's Version") are
          merged before scoring: their tracklists are unioned by track name
          and their play counts summed. The plain title is displayed. Matching
          is deliberately conservative, since merging discards the distinction
          between two releases -- a variant whose title differs beyond an
          edition suffix stays its own row.
        - Excludes short releases (5 or fewer tracks) to prevent singles/EPs
          from dominating. Applied *after* edition merging, so a release is
          judged on its merged tracklist.
        - An album where most tracks went unplayed scores 0. That is the
          metric reporting that the album was sampled, not listened to.

    Returns:
        pd.DataFrame: Albums sorted by album_score with columns:
            'album_name', 'artist', 'album_score', 'mqpc', 't_eff_capped',
            'total_tracks', 'tracks_played', 'release_year', and 'track_details'
            (a list of dicts with 'track_name' and 'play_count' for each track).
    """
    if filtered_df.empty:
        return pd.DataFrame(columns=ALBUM_COLUMNS)

    with duck_connection(con, db_path) as con:
        play_counts = track_play_counts(filtered_df)
        if play_counts.empty:
            return pd.DataFrame(columns=ALBUM_COLUMNS)

        register_temp(con, "df_play_counts", play_counts)

        # Plays are attributed strictly by track_id. The previous version
        # matched on (track_name, primary_artist), so every album holding a
        # same-named track by that artist received the full play count --
        # compilations, Greatest Hits and each deluxe edition all credited
        # at once. Editions are instead merged in Python below, by name.
        sql = """
            WITH played AS (
                SELECT p.track_id, p.play_count, t.album_id
                FROM df_play_counts p
                JOIN dim_tracks t ON t.track_id = p.track_id
                WHERE t.album_id IS NOT NULL
            ),
            albums_in_scope AS (
                SELECT DISTINCT album_id FROM played
            ),
            album_tracks AS (
                SELECT t.album_id, t.track_id, t.track_name
                FROM dim_tracks t
                JOIN albums_in_scope s ON s.album_id = t.album_id
            ),
            album_artist_counts AS (
                SELECT t.album_id, ar.artist_name, COUNT(*) AS cnt
                FROM dim_tracks t
                JOIN albums_in_scope s ON s.album_id = t.album_id
                JOIN bridge_track_artists b
                  ON b.track_id = t.track_id AND b."role" = 'primary'
                JOIN dim_artists ar ON ar.artist_id = b.artist_id
                GROUP BY 1, 2
            ),
            album_primary_artist AS (
                SELECT album_id, artist_name,
                       ROW_NUMBER() OVER (
                           PARTITION BY album_id ORDER BY cnt DESC, artist_name
                       ) AS rn
                FROM album_artist_counts
            )
            SELECT
                atr.album_id,
                al.album_name,
                COALESCE(pa.artist_name, '') AS artist,
                al.release_year,
                atr.track_id,
                atr.track_name,
                COALESCE(pl.play_count, 0) AS play_count
            FROM album_tracks atr
            JOIN dim_albums al ON al.album_id = atr.album_id
            LEFT JOIN played pl ON pl.track_id = atr.track_id
            LEFT JOIN album_primary_artist pa
                ON pa.album_id = atr.album_id AND pa.rn = 1
            ORDER BY atr.album_id, atr.track_name
        """
        res = con.execute(sql).df()

        # Process in Python to compute album_score
        if res.empty:
            return pd.DataFrame(columns=ALBUM_COLUMNS)

        # One record per album_id, carrying its tracklist as {track name:
        # plays}. Plain dicts rather than a pandas groupby per album: that
        # cost ~0.5 ms an album, which was 16 s on an all-time selection.
        per_album: dict[str, dict[str, Any]] = {}
        for row in res.itertuples(index=False):
            album = per_album.get(row.album_id)
            if album is None:
                album = per_album[row.album_id] = {
                    "album_name": str(row.album_name or ""),
                    "artist": str(row.artist or ""),
                    "release_year": None if pd.isna(row.release_year) else row.release_year,
                    "tracks": {},
                }
            # Sum duplicate track names: a song can appear under more than one id.
            name = None if pd.isna(row.track_name) else str(row.track_name)
            album["tracks"][name] = album["tracks"].get(name, 0) + int(row.play_count)
        records = list(per_album.values())

        # Merge editions of the same album (Deluxe, Remastered, Taylor's
        # Version, ...) before scoring or applying the length threshold.
        clusters = cluster_album_variants(
            [a["album_name"] for a in records],
            [a["artist"] for a in records],
        )

        albums = []
        for cluster in clusters:
            members = [records[i] for i in cluster]

            # Union the tracklists by name; a song appearing on the standard
            # and the deluxe edition is one song, and its plays are the sum
            # of what each edition's track id received.
            merged: dict[str | None, int] = {}
            for member in members:
                for name, plays in member["tracks"].items():
                    merged[name] = merged.get(name, 0) + plays

            total_tracks = len(merged)
            # Applied here, after merging, rather than in SQL before it.
            if not is_album_sized(total_tracks):
                continue

            score = compute_album_score(list(merged.values()))
            years = [m["release_year"] for m in members if m["release_year"] is not None]
            # Most played first; ties alphabetical, unnamed tracks last.
            ranked = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0] is None, kv[0] or ""))

            albums.append(
                {
                    "album_name": canonical_album_name([m["album_name"] for m in members]),
                    "artist": members[0]["artist"],
                    "album_score": score.album_score,
                    "mqpc": score.mqpc,
                    "t_eff_capped": score.t_eff_capped,
                    "total_tracks": total_tracks,
                    "tracks_played": sum(1 for plays in merged.values() if plays > 0),
                    "release_year": min(years) if years else None,
                    "track_details": [
                        {
                            "track_name": name if name is not None else f"Track {i + 1}",
                            "play_count": plays,
                        }
                        for i, (name, plays) in enumerate(ranked)
                    ],
                }
            )

        result_df = pd.DataFrame(albums)
        if not result_df.empty:
            result_df = result_df.sort_values("album_score", ascending=False)
        return result_df


def get_top_artist_genres(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
    unique_tracks: bool = False,
    top_artists_per_genre: int = 2,
) -> pd.DataFrame:
    """Calculate the most common artist genres in the listening history.

    DuckDB-backed implementation using the normalized schema (see DDL.sql).

    Args:
        filtered_df: Plays from `get_filtered_plays()`, carrying `track_id`
            (or `spotify_track_uri`, from which it is derived).
        unique_tracks: If True, consider each track ID only once regardless of play count.
        top_artists_per_genre: Number of top artists to include per genre in the summary.
        db_path: Optional path to a DuckDB database, used when `con` is not given.
        con: Optional DuckDB connection to use.

    Returns:
        pd.DataFrame: Genres sorted by frequency with columns:
            'genre', 'play_count', 'percentage', 'top_artists'.

        `play_count` counts a play once for every genre tag on its primary
        artist, so an artist tagged with three genres contributes to three
        rows. The column therefore sums to more than the number of plays.
        `percentage` is a share of that genre-tagged total -- not of plays --
        so it sums to 100%.
    """
    empty = pd.DataFrame(columns=["genre", "play_count", "percentage", "top_artists"])
    with duck_connection(con, db_path) as con:
        play_counts = track_play_counts(filtered_df)
        if unique_tracks:
            # Each unique track contributes exactly 1
            play_counts = play_counts.assign(play_count=1)
        if play_counts.empty:
            return empty

        rel = register_temp(con, "df_play_counts", play_counts)
        plays_sql = primary_artist_plays_sql(rel, play_counts)

        # One pass over the genre-tagged plays: per (genre, artist) totals,
        # from which both the genre totals and the top artists are derived.
        sql = f"""
            WITH artist_genre_counts AS (
                SELECT g.name AS genre,
                       a.artist_name AS artist,
                       SUM(p.play_count) AS play_count
                FROM {plays_sql} p
                JOIN dim_artists a ON a.artist_id = p.artist_id
                JOIN artist_genres ag ON ag.artist_id = p.artist_id
                JOIN dim_genres g ON g.genre_id = ag.genre_id
                GROUP BY 1, 2
            ),
            ranked AS (
                SELECT genre, artist, play_count,
                       ROW_NUMBER() OVER (
                           PARTITION BY genre ORDER BY play_count DESC, artist
                       ) AS rn
                FROM artist_genre_counts
            )
            SELECT genre,
                   CAST(SUM(play_count) AS BIGINT) AS play_count,
                   COALESCE({top_names_sql("artist")} FILTER (WHERE rn <= ?), '') AS top_artists
            FROM ranked
            GROUP BY 1
            ORDER BY play_count DESC, genre
        """
        out = con.execute(sql, [int(top_artists_per_genre)]).df()

    if out.empty:
        return empty

    # A play is counted once per genre tag on its artist, so the genre
    # counts deliberately sum to more than the number of plays. Dividing
    # them by the raw play total mixed two different universes and made
    # the percentages sum to ~244%. Use the genre-count total instead, so
    # each value is a share of all genre tag attributions and the column
    # sums to 100%.
    genre_total = int(out["play_count"].sum())
    out["percentage"] = (out["play_count"] / genre_total * 100).round(2) if genre_total else 0.0
    result = out[["genre", "play_count", "percentage", "top_artists"]]
    return result.sort_values(["play_count", "genre"], ascending=[False, True])


def get_genre_sunburst_rows(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
) -> pd.DataFrame:
    """Return rows suitable for a two-level genre sunburst with top artists per wedge.

    Each level-1 genre is a wedge under every parent it has in
    `genre_hierarchy`; a level-0 tag on an artist becomes its parent's
    "<Parent> (direct)" wedge. A wedge's value counts each play once.

    Columns: 'parent' (level-0 name), 'child' (level-1 name or '<Parent> (direct)'),
    'value' (plays), 'top_artists' (top 2 artists as "Name (plays)" formatted).
    """
    columns = ["parent", "child", "value", "top_artists"]
    if filtered_df.empty or (con is None and db_path is None):
        return pd.DataFrame(columns=columns)

    with duck_connection(con, db_path) as con:
        play_counts = track_play_counts(filtered_df)
        if play_counts.empty:
            return pd.DataFrame(columns=columns)

        rel = register_temp(con, "df_play_counts", play_counts)
        plays_sql = primary_artist_plays_sql(rel, play_counts)

        # The plays are joined to their genres once, in `tagged`; the earlier
        # version re-ran that join in each of eight CTEs. It also summed child
        # totals across every parent edge before joining the parents back in,
        # so a genre with two parents showed double its plays in each wedge.
        sql = f"""
            WITH tagged AS (
                SELECT p.play_count, a.artist_name, g.genre_id, g.name, g.level
                FROM {plays_sql} p
                JOIN artist_genres ag ON ag.artist_id = p.artist_id
                JOIN dim_genres g ON g.genre_id = ag.genre_id
                LEFT JOIN dim_artists a ON a.artist_id = p.artist_id
                WHERE g.level IN (0, 1)
            ),
            wedges AS (
                SELECT pg.name AS parent, t.name AS child, t.play_count, t.artist_name
                FROM tagged t
                JOIN genre_hierarchy gh ON gh.child_genre_id = t.genre_id
                JOIN dim_genres pg ON pg.genre_id = gh.parent_genre_id
                WHERE t.level = 1
                UNION ALL
                SELECT name, name || ' (direct)', play_count, artist_name
                FROM tagged
                WHERE level = 0
            ),
            artist_totals AS (
                SELECT parent, child, artist_name, SUM(play_count) AS play_count
                FROM wedges
                GROUP BY 1, 2, 3
            ),
            ranked AS (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY parent, child
                           ORDER BY play_count DESC, artist_name
                       ) AS rn
                FROM artist_totals
            )
            SELECT parent, child,
                   CAST(SUM(play_count) AS BIGINT) AS value,
                   COALESCE(
                       {top_names_sql("artist_name")}
                           FILTER (WHERE rn <= 2 AND artist_name IS NOT NULL),
                       ''
                   ) AS top_artists
            FROM ranked
            GROUP BY 1, 2
            ORDER BY parent, value DESC, child
        """
        return con.execute(sql).df()


def get_most_played_artists(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Most played artists with unique track counts using DuckDB.

    Returns columns: 'artist', 'artist_id', 'artist_genres', 'play_count',
    'unique_tracks', 'percentage' (as percent with 2 decimals to match prior behavior).
    """
    if filtered_df.empty:
        return pd.DataFrame(
            columns=[
                "artist",
                "artist_id",
                "artist_genres",
                "play_count",
                "unique_tracks",
                "percentage",
            ]
        )

    with duck_connection(con, db_path) as con:
        df = with_track_id(filtered_df)[
            [
                "master_metadata_album_artist_name",
                "master_metadata_track_name",
                "artist_id",
                "track_id",
            ]
        ]
        rel = register_temp(con, "df_artist_in", df)

        lim, lim_params = _limit_clause(limit)
        # Keyed by artist_id, not by display name: an artist who changed name
        # used to appear as two rows, and two artists sharing a name as one.
        # Rows with no artist_id fall back to the name so they are still
        # counted. unique_tracks counts distinct recordings (ISRC) rather than
        # distinct titles, to match how tracks are keyed.
        has_tracks_a = column_exists(con, "dim_tracks", "track_isrc")
        isrc_join_a = "LEFT JOIN dim_tracks dt ON dt.track_id = p.track_id" if has_tracks_a else ""
        recording_key_a = (
            "COALESCE(NULLIF(TRIM(dt.track_isrc), ''), p.track_id, p.master_metadata_track_name)"
            if has_tracks_a
            else "COALESCE(p.track_id, p.master_metadata_track_name)"
        )
        sql = f"""
            WITH keyed AS (
                SELECT
                    CASE
                        WHEN COALESCE(TRIM(p.artist_id), '') <> ''
                            THEN 'id:' || TRIM(p.artist_id)
                        ELSE 'name:' || COALESCE(p.master_metadata_album_artist_name, '')
                    END AS artist_key,
                    p.master_metadata_album_artist_name AS artist,
                    COALESCE(p.artist_id, '') AS artist_id,
                    {recording_key_a} AS recording_key
                FROM {rel} p
                {isrc_join_a}
            ), stats AS (
                SELECT
                    artist_key,
                    MODE(artist ORDER BY artist) AS artist,
                    MODE(artist_id ORDER BY artist_id) AS artist_id,
                    COUNT(*) AS play_count,
                    COUNT(DISTINCT recording_key) AS unique_tracks
                FROM keyed
                GROUP BY 1
            ), totals AS (
                SELECT SUM(play_count) AS total_plays FROM stats
            )
            SELECT s.artist, s.artist_id, s.play_count, s.unique_tracks,
                   ROUND((s.play_count::DOUBLE / NULLIF(t.total_plays, 0)) * 100, 2) AS percentage,
                   -- Dense, so a tie at the LIMIT boundary is visible.
                   DENSE_RANK() OVER (ORDER BY s.play_count DESC) AS rank
            FROM stats s CROSS JOIN totals t
            ORDER BY s.play_count DESC, s.artist
            {lim}
        """
        res = con.execute(sql, lim_params).df()
        # Attach artist_genres directly from DB taxonomy to avoid reliance on input frame
        try:
            if not res.empty:
                aid = res[["artist_id"]].assign(
                    artist_id=lambda d: d["artist_id"].fillna("").astype(str).str.strip(),
                )
                aid = aid[aid["artist_id"] != ""].drop_duplicates()
                if not aid.empty:
                    rel_ids = register_temp(con, "rel_artist_ids", aid)
                    # artist_genres.artist_id is a foreign key to dim_artists,
                    # so it joins on the bare ID; no normalization is needed.
                    genres_map = con.execute(
                        f"""
                        SELECT l.artist_id, l.artist_genres
                        FROM ({ARTIST_GENRE_LABELS_SQL}) l
                        JOIN {rel_ids} r ON r.artist_id = l.artist_id
                        """
                    ).df()
                    if not genres_map.empty:
                        res = res.merge(genres_map, on="artist_id", how="left")
        except Exception:
            # Genres are decoration on this result, so keep the rows -- but say
            # so, since a silent miss here reads as "my genres disappeared".
            logger.warning("Could not attach artist genres", exc_info=True)

    # Fallback to input-mapped genres if still missing
    if "artist_genres" not in res.columns:
        try:
            if "artist_genres" in filtered_df.columns and not res.empty:
                res["artist_id"] = res["artist_id"].fillna("").astype(str)
                m = (
                    filtered_df[
                        [
                            "master_metadata_album_artist_name",
                            "artist_id",
                            "artist_genres",
                        ]
                    ]
                    .drop_duplicates(subset=["master_metadata_album_artist_name", "artist_id"])
                    .rename(columns={"master_metadata_album_artist_name": "artist"})
                )
                m["artist_id"] = m["artist_id"].fillna("").astype(str)
                res = res.merge(m, on=["artist", "artist_id"], how="left")
        except Exception:
            logger.warning("Could not attach artist genres from the input frame", exc_info=True)
    # Normalize column to list for downstream formatting
    if "artist_genres" not in res.columns:
        res["artist_genres"] = [[] for _ in range(len(res))]
    else:

        def _to_list(v):
            try:
                if v is None:
                    return []
                if isinstance(v, list | tuple | set):
                    return list(v)
                if hasattr(v, "__iter__") and not isinstance(v, str | bytes | dict):
                    return list(v)
            except (TypeError, ValueError):
                pass  # Not iterable after all; fall through to the default.
            return []

        res["artist_genres"] = res["artist_genres"].apply(_to_list)
    if not res.empty:
        res["percentage"] = res["percentage"].fillna(0.0)
    return res


def get_playcount_by_day(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
    max_songs: int = 3,
) -> pd.DataFrame:
    """One row per day with plays: the day's total and its most-played song(s).

    Every day with a play is returned. The Wrapped chart used to drop each
    day whose top song was played only once, which on a normal year hid most
    of the calendar.

    Returns:
        Columns 'date', 'play_count' (all plays that day), 'top_play_count'
        (plays of the day's most-played song), and 'top_songs' ("Track -
        Artist" for up to `max_songs` songs tied at the top, comma-separated,
        then "and N more" when more tied), ordered by date.
    """
    columns = ["date", "play_count", "top_play_count", "top_songs"]
    if filtered_df.empty:
        return pd.DataFrame(columns=columns)

    with duck_connection(con, db_path) as con:
        df = filtered_df[["ts", "master_metadata_track_name", "master_metadata_album_artist_name"]]
        rel = register_temp(con, "df_daily_in", df)
        sql = f"""
            WITH songs AS (
                SELECT CAST(ts AS DATE) AS date,
                       CONCAT_WS(' - ', master_metadata_track_name,
                                 master_metadata_album_artist_name) AS song,
                       COUNT(*) AS plays
                FROM {rel}
                GROUP BY 1, 2
            ), days AS (
                SELECT date, SUM(plays) AS play_count, MAX(plays) AS top_play_count
                FROM songs
                GROUP BY 1
            ), tops AS (
                SELECT d.date, d.play_count, d.top_play_count,
                       LIST(s.song ORDER BY s.song)
                           FILTER (WHERE s.plays = d.top_play_count AND s.song <> '') AS tied
                FROM days d
                JOIN songs s ON s.date = d.date
                GROUP BY 1, 2, 3
            )
            -- On a quiet day every song ties at one play, so the full list
            -- of ties can run to dozens; name the first few and count the rest.
            SELECT date,
                   CAST(play_count AS BIGINT) AS play_count,
                   CAST(top_play_count AS BIGINT) AS top_play_count,
                   COALESCE(ARRAY_TO_STRING(LIST_SLICE(tied, 1, ?), ', '), '')
                       || CASE WHEN LEN(tied) > ? THEN ' and ' || (LEN(tied) - ?) || ' more'
                               ELSE '' END AS top_songs
            FROM tops
            ORDER BY date
        """
        return con.execute(sql, [max_songs] * 3).df()
