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
    merge_edition_tracklists,
    normalize_isrc,
)
from src.metrics.utils import (
    ARTIST_GENRE_LABELS_SQL,
    REPRESENTATIVE_ARTIST_SQL,
    REPRESENTATIVE_TRACK_SQL,
    artist_key_sql,
    column_exists,
    duck_connection,
    effective_artist_genres_sql,
    frame_for_sql,
    plays_recording_key,
    primary_artist_plays_sql,
    table_exists,
    temp_views,
    top_names_sql,
    track_play_counts,
    with_track_id,
)

logger = logging.getLogger(__name__)

# Result schemas, shared by the populated and the empty return paths so a
# caller can rely on the columns whether or not there were plays.
TRACK_COLUMNS = [
    "track_artist",
    "track_name",
    "artist",
    "artist_id",
    "play_count",
    "percentage",
    "rank",
    "recording_key",
    "artist_genres",
]
ARTIST_COLUMNS = [
    "artist",
    "artist_id",
    "play_count",
    "unique_tracks",
    "percentage",
    "rank",
    "artist_key",
    "artist_genres",
]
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
GENRE_COLUMNS = ["genre", "play_count", "percentage", "top_artists"]
SUNBURST_COLUMNS = ["parent", "child", "value", "top_artists"]
DAILY_COLUMNS = ["date", "play_count", "top_play_count", "top_songs"]

_PLAY_TEXT_COLUMNS = (
    "master_metadata_track_name",
    "master_metadata_album_artist_name",
    "artist_id",
    "track_id",
)


def _limit_clause(limit: int | None) -> tuple[str, list[int]]:
    """A `LIMIT ?` clause and its parameter, or nothing when unlimited."""
    if limit is not None and limit > 0:
        return "LIMIT ?", [int(limit)]
    return "", []


def _genres_by_artist(filtered_df: pd.DataFrame) -> dict[str, Any]:
    """Each artist's genre labels as carried on the plays frame.

    Keyed by `artist_id`, or by artist name for a frame that has no ids.
    Genres belong to the artist, so one lookup per artist is enough; matching
    on (title, artist, id) as before missed whenever the displayed title was
    not the one on the row that happened to survive deduplication.

    Args:
        filtered_df: Plays, possibly without `artist_genres`.

    Returns:
        Key -> genres. Empty when the frame carries no genres.
    """
    key = "artist_id" if "artist_id" in filtered_df.columns else "master_metadata_album_artist_name"
    if "artist_genres" not in filtered_df.columns or key not in filtered_df.columns:
        return {}
    pairs = filtered_df[[key, "artist_genres"]].drop_duplicates(subset=[key])
    # Normalize the id *before* the final dedup: None and "" (and " x ") are
    # the same key, and deduplicating first let both through.
    pairs = pairs.assign(**{key: pairs[key].astype("string").str.strip()})
    pairs = pairs[pairs[key].notna() & (pairs[key] != "")].drop_duplicates(subset=[key])
    return dict(zip(pairs[key], pairs["artist_genres"], strict=True))


def get_most_played_tracks(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Most played tracks using DuckDB.

    Returns the columns in `TRACK_COLUMNS`: 'track_artist', 'track_name',
    'artist', 'artist_id', 'play_count', 'percentage' (0-100, of all plays),
    'rank' (dense), 'recording_key' (the identity the row was grouped by; the
    same key `get_track_trends` reports) and 'artist_genres'.

    `filtered_df` needs `master_metadata_track_name` and
    `master_metadata_album_artist_name`; `artist_id`, `track_id` (or
    `spotify_track_uri`) and `artist_genres` are used when present.
    """
    if filtered_df.empty:
        return pd.DataFrame(columns=TRACK_COLUMNS)

    with duck_connection(con, db_path) as con, temp_views(con) as register:
        # A reduced frame; artist_genres stays out (DuckDB cannot bind tuples).
        df = frame_for_sql(with_track_id(filtered_df), (), text=_PLAY_TEXT_COLUMNS)
        rel = register("df_tracks_in", df)

        lim, lim_params = _limit_clause(limit)
        # Tracks are keyed by recording, not by display name. ISRC identifies a
        # recording across releases, so a song issued as a single and on an
        # album is one entity, while two different songs that share a name and
        # an artist stay separate. On the live data 14,560 ISRCs span more than
        # one track_id (up to 9 releases of one recording), and 10,892
        # (name, artist) pairs cover more than one recording -- so keying by
        # either track_id or name alone is wrong in a different direction.
        # See `recording_key_sql` for the fallbacks.
        isrc_join, recording_key = plays_recording_key(con)
        sql = f"""
            WITH keyed AS (
                SELECT
                    {recording_key} AS recording_key,
                    p.master_metadata_track_name AS track_name,
                    p.master_metadata_album_artist_name AS artist,
                    COALESCE(TRIM(p.artist_id), '') AS artist_id
                FROM {rel} p
                {isrc_join}
            ), plays AS (
                SELECT
                    recording_key,
                    COUNT(*) AS play_count,
                    -- A recording can carry slightly different titles across
                    -- releases; show its most frequent (title, artist, id).
                    {REPRESENTATIVE_TRACK_SQL} AS shown
                FROM keyed
                WHERE recording_key IS NOT NULL
                GROUP BY 1
            ), totals AS (
                SELECT SUM(play_count) AS total_plays FROM plays
            )
            SELECT CONCAT_WS(' - ', p.shown.track_name, p.shown.artist) AS track_artist,
                   p.shown.track_name AS track_name,
                   p.shown.artist AS artist,
                   p.shown.artist_id AS artist_id,
                   p.play_count,
                   -- 0-100, matching every other metric that returns a
                   -- 'percentage' column (artists, genres, trends).
                   ROUND((p.play_count::DOUBLE / NULLIF(t.total_plays, 0)) * 100, 2) AS percentage,
                   -- Dense: tied tracks share a rank. LIMIT counts rows, not
                   -- ranks, so it can still cut through a tie at the boundary
                   -- (in the alphabetical order below).
                   DENSE_RANK() OVER (ORDER BY p.play_count DESC) AS rank,
                   p.recording_key
            FROM plays p CROSS JOIN totals t
            ORDER BY p.play_count DESC, track_artist, p.recording_key
            {lim}
        """
        res = con.execute(sql, lim_params).df()

    genres = _genres_by_artist(filtered_df)
    lookup = "artist_id" if "artist_id" in filtered_df.columns else "artist"
    res["artist_genres"] = [
        v if isinstance(v, list | tuple) else () for v in map(genres.get, res[lookup])
    ]
    res["percentage"] = res["percentage"].fillna(0.0)
    return res[TRACK_COLUMNS]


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
        filtered_df: Plays from `get_filtered_plays()`.
        db_path: Optional DuckDB database path (if `con` not provided).
        con: Optional DuckDB connection to use.

    The arithmetic and the name matching live in `src/metrics/albums.py` as
    pure functions; this function supplies the data and formats the result.

    Notes:
        - Plays are attributed by `track_id`. A track with the same name on
          another release (a compilation, a Greatest Hits) is a different
          track and is credited separately.
        - Editions of one album (Deluxe, Remastered, "Taylor's Version") are
          merged before scoring: their tracklists are unioned -- a track is
          the same song on two editions when the ISRCs match or, failing
          that, the titles match once edition suffixes are stripped -- and
          play counts summed. The plain titles are displayed. Matching of
          albums is deliberately conservative, since merging discards the
          distinction between two releases -- a variant whose title differs
          beyond an edition suffix stays its own row.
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

    with duck_connection(con, db_path) as con, temp_views(con) as register:
        play_counts = track_play_counts(filtered_df)
        if play_counts.empty:
            return pd.DataFrame(columns=ALBUM_COLUMNS)

        register("df_play_counts", play_counts[["track_id", "play_count"]])
        isrc = "t.track_isrc" if column_exists(con, "dim_tracks", "track_isrc") else "NULL"

        # Plays are attributed strictly by track_id. The previous version
        # matched on (track_name, primary_artist), so every album holding a
        # same-named track by that artist received the full play count --
        # compilations, Greatest Hits and each deluxe edition all credited
        # at once. Editions are instead merged in Python below.
        sql = f"""
            WITH played AS (
                -- Summed: the frame can hold one track id under several
                -- artist ids, and joining those rows as they are would list
                -- the track once per row.
                SELECT p.track_id, SUM(p.play_count) AS play_count, ANY_VALUE(t.album_id) AS album_id
                FROM df_play_counts p
                JOIN dim_tracks t ON t.track_id = p.track_id
                WHERE t.album_id IS NOT NULL
                GROUP BY 1
            ),
            albums_in_scope AS (
                SELECT DISTINCT album_id FROM played
            ),
            album_tracks AS (
                SELECT t.album_id, t.track_id, t.track_name, {isrc} AS track_isrc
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
                atr.track_isrc,
                COALESCE(pl.play_count, 0) AS play_count
            FROM album_tracks atr
            JOIN dim_albums al ON al.album_id = atr.album_id
            LEFT JOIN played pl ON pl.track_id = atr.track_id
            LEFT JOIN album_primary_artist pa
                ON pa.album_id = atr.album_id AND pa.rn = 1
            ORDER BY atr.album_id, atr.track_name, atr.track_id
        """
        res = con.execute(sql).df()

    if res.empty:
        return pd.DataFrame(columns=ALBUM_COLUMNS)

    # One record per album_id, carrying its tracklist as {track name:
    # [plays, isrcs]}. Plain dicts rather than a pandas groupby per album:
    # that cost ~0.5 ms an album, which was 16 s on an all-time selection.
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
        # Within one release, sum duplicate track names: a song can appear
        # under more than one id.
        name = None if pd.isna(row.track_name) else str(row.track_name)
        track = album["tracks"].setdefault(name, [0, set()])
        track[0] += int(row.play_count)
        isrc_code = normalize_isrc(row.track_isrc)
        if isrc_code:
            track[1].add(isrc_code)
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

        # A song appearing on the standard and the deluxe edition is one
        # song, and its plays are the sum of what each edition's track id
        # received.
        merged = merge_edition_tracklists(
            [
                [(name, plays, isrcs) for name, (plays, isrcs) in member["tracks"].items()]
                for member in members
            ]
        )

        total_tracks = len(merged)
        # Applied here, after merging, rather than in SQL before it.
        if not is_album_sized(total_tracks):
            continue

        score = compute_album_score([plays for _, plays in merged])
        years = [m["release_year"] for m in members if m["release_year"] is not None]
        # Most played first; ties alphabetical, unnamed tracks last.
        ranked = sorted(merged, key=lambda kv: (-kv[1], kv[0] is None, kv[0] or ""))

        albums.append(
            {
                "album_name": canonical_album_name([m["album_name"] for m in members]),
                "artist": members[0]["artist"],
                "album_score": score.album_score,
                "mqpc": score.mqpc,
                "t_eff_capped": score.t_eff_capped,
                "total_tracks": total_tracks,
                "tracks_played": sum(1 for _, plays in merged if plays > 0),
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

    # Built with the columns named, so "nothing album-sized" is an empty
    # frame with the usual schema rather than one with no columns at all.
    result_df = pd.DataFrame(albums, columns=ALBUM_COLUMNS)
    return result_df.sort_values("album_score", ascending=False, kind="stable")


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
        A parent genre is not counted alongside its own subgenre: an artist
        tagged "Indie Rock" and "Rock" counts under "Indie Rock" only (see
        `EFFECTIVE_ARTIST_GENRES_SQL`). Inactive genres are left out.
        `percentage` is a share of that genre-tagged total -- not of plays --
        so it sums to 100%.
    """
    if filtered_df.empty:
        return pd.DataFrame(columns=GENRE_COLUMNS)

    with duck_connection(con, db_path) as con, temp_views(con) as register:
        play_counts = track_play_counts(filtered_df)
        if unique_tracks:
            # Each unique track contributes exactly 1
            play_counts = play_counts.assign(play_count=1)
        if play_counts.empty:
            return pd.DataFrame(columns=GENRE_COLUMNS)

        rel = register("df_play_counts", play_counts)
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
                JOIN {effective_artist_genres_sql(con)} ag ON ag.artist_id = p.artist_id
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
        return pd.DataFrame(columns=GENRE_COLUMNS)

    # A play is counted once per genre tag on its artist, so the genre
    # counts deliberately sum to more than the number of plays. Dividing
    # them by the raw play total mixed two different universes and made
    # the percentages sum to ~244%. Use the genre-count total instead, so
    # each value is a share of all genre tag attributions and the column
    # sums to 100%.
    genre_total = int(out["play_count"].sum())
    out["percentage"] = (out["play_count"] / genre_total * 100).round(2) if genre_total else 0.0
    return out[GENRE_COLUMNS].sort_values(["play_count", "genre"], ascending=[False, True])


def get_genre_sunburst_rows(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
) -> pd.DataFrame:
    """Return rows suitable for a two-level genre sunburst with top artists per wedge.

    Each level-1 genre is a wedge under every parent it has in
    `genre_hierarchy`. A level-0 tag becomes its parent's "<Parent> (direct)"
    wedge, but only for an artist with no subgenre tag under that parent --
    otherwise the artist's plays were in the parent ring twice, once through
    the subgenre and once "direct". A wedge's value counts each play once.
    Inactive genres are left out.

    Columns: 'parent' (level-0 name), 'child' (level-1 name or '<Parent> (direct)'),
    'value' (plays), 'top_artists' (top 2 artists as "Name (plays)" formatted).

    Raises:
        ValueError: If there are plays but neither `con` nor `db_path`, as
            for every other metric here.
    """
    if filtered_df.empty:
        return pd.DataFrame(columns=SUNBURST_COLUMNS)

    with duck_connection(con, db_path) as con, temp_views(con) as register:
        play_counts = track_play_counts(filtered_df)
        if play_counts.empty:
            return pd.DataFrame(columns=SUNBURST_COLUMNS)

        rel = register("df_play_counts", play_counts)
        plays_sql = primary_artist_plays_sql(rel, play_counts)

        # The plays are joined to their genres once, in `tagged`; the earlier
        # version re-ran that join in each of eight CTEs. It also summed child
        # totals across every parent edge before joining the parents back in,
        # so a genre with two parents showed double its plays in each wedge.
        sql = f"""
            WITH tagged AS (
                SELECT p.play_count, a.artist_name, g.genre_id, g.name, g.level
                FROM {plays_sql} p
                JOIN {effective_artist_genres_sql(con)} ag ON ag.artist_id = p.artist_id
                JOIN dim_genres g ON g.genre_id = ag.genre_id
                LEFT JOIN dim_artists a ON a.artist_id = p.artist_id
                WHERE g.level IN (0, 1)
            ),
            wedges AS (
                SELECT pg.name AS parent, t.name AS child, t.play_count, t.artist_name
                FROM tagged t
                JOIN genre_hierarchy gh ON gh.child_genre_id = t.genre_id
                JOIN dim_genres pg ON pg.genre_id = gh.parent_genre_id
                WHERE t.level = 1 AND COALESCE(pg.active, TRUE)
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
                -- Unnamed artists rank last, so they cannot take one of the
                -- two named slots and then be filtered out of it.
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY parent, child
                           ORDER BY artist_name IS NULL, play_count DESC, artist_name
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
        return con.execute(sql).df()[SUNBURST_COLUMNS]


def get_most_played_artists(
    filtered_df: pd.DataFrame,
    *,
    db_path: str | Path | None = None,
    con: Any | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Most played artists with unique track counts using DuckDB.

    Returns the columns in `ARTIST_COLUMNS`: 'artist', 'artist_id',
    'play_count', 'unique_tracks' (distinct recordings), 'percentage' (0-100,
    of the plays that name an artist), 'rank' (dense), 'artist_key' (the
    identity the row was grouped by; the same key `get_artist_trends`
    reports) and 'artist_genres' (a list).

    `filtered_df` needs `master_metadata_album_artist_name` and
    `master_metadata_track_name`; `artist_id`, `track_id` (or
    `spotify_track_uri`) and `artist_genres` are used when present. Plays
    that name no artist at all are left out rather than pooled into one row.
    """
    if filtered_df.empty:
        return pd.DataFrame(columns=ARTIST_COLUMNS)

    genres: dict[str, Any] = {}
    with duck_connection(con, db_path) as con, temp_views(con) as register:
        df = frame_for_sql(with_track_id(filtered_df), (), text=_PLAY_TEXT_COLUMNS)
        rel = register("df_artist_in", df)

        lim, lim_params = _limit_clause(limit)
        # Keyed by artist_id, not by display name: an artist who changed name
        # used to appear as two rows, and two artists sharing a name as one.
        # Rows with no artist_id fall back to the name so they are still
        # counted. unique_tracks counts distinct recordings (ISRC) rather than
        # distinct titles, to match how tracks are keyed.
        isrc_join, recording_key = plays_recording_key(con)
        artist_key = artist_key_sql("p.artist_id", "p.master_metadata_album_artist_name")
        sql = f"""
            WITH keyed AS (
                SELECT
                    {artist_key} AS artist_key,
                    p.master_metadata_album_artist_name AS artist,
                    COALESCE(TRIM(p.artist_id), '') AS artist_id,
                    {recording_key} AS recording_key
                FROM {rel} p
                {isrc_join}
            ), stats AS (
                SELECT
                    artist_key,
                    {REPRESENTATIVE_ARTIST_SQL} AS shown,
                    COUNT(*) AS play_count,
                    COUNT(DISTINCT recording_key) AS unique_tracks
                FROM keyed
                WHERE artist_key IS NOT NULL
                GROUP BY 1
            ), totals AS (
                SELECT SUM(play_count) AS total_plays FROM stats
            )
            SELECT s.shown.artist AS artist, s.shown.artist_id AS artist_id,
                   s.play_count, s.unique_tracks,
                   ROUND((s.play_count::DOUBLE / NULLIF(t.total_plays, 0)) * 100, 2) AS percentage,
                   -- Dense: tied artists share a rank. LIMIT counts rows, not
                   -- ranks, so it can still cut through a tie at the boundary.
                   DENSE_RANK() OVER (ORDER BY s.play_count DESC) AS rank,
                   s.artist_key
            FROM stats s CROSS JOIN totals t
            ORDER BY s.play_count DESC, s.shown.artist, s.artist_key
            {lim}
        """
        res = con.execute(sql, lim_params).df()

        # Genres come from the taxonomy in the database, not the input frame.
        ids = sorted({a for a in res["artist_id"] if a})
        if ids and table_exists(con, "artist_genres") and table_exists(con, "genre_hierarchy"):
            try:
                rel_ids = register(
                    "rel_artist_ids", pd.DataFrame({"artist_id": pd.Series(ids, dtype="string")})
                )
                # artist_genres.artist_id is a foreign key to dim_artists,
                # so it joins on the bare ID; no normalization is needed.
                genres_map = con.execute(
                    f"""
                    SELECT l.artist_id, l.artist_genres
                    FROM ({ARTIST_GENRE_LABELS_SQL}) l
                    JOIN {rel_ids} r ON r.artist_id = l.artist_id
                    """
                ).fetchall()
                genres = dict(genres_map)
            except Exception:
                # Genres are decoration on this result, so keep the rows -- but say
                # so, since a silent miss here reads as "my genres disappeared".
                logger.warning("Could not attach artist genres", exc_info=True)

    lookup = "artist_id"
    if not genres:
        # No taxonomy in this database: fall back to what the frame carries.
        genres = _genres_by_artist(filtered_df)
        lookup = "artist_id" if "artist_id" in filtered_df.columns else "artist"
    res["artist_genres"] = [
        list(v) if isinstance(v, list | tuple | set) else [] for v in map(genres.get, res[lookup])
    ]
    res["percentage"] = res["percentage"].fillna(0.0)
    return res[ARTIST_COLUMNS]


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

    Songs are counted by recording (the key `get_most_played_tracks` uses),
    so one song played from two releases is one song here too, and two songs
    sharing a title are two.

    Args:
        filtered_df: Plays with `ts`, `master_metadata_track_name` and
            `master_metadata_album_artist_name`; `track_id` and `artist_id`
            are used when present.
        db_path: Optional DuckDB database path (if `con` not provided).
        con: Optional DuckDB connection to use.
        max_songs: How many tied songs to name; at least one is always named.

    Returns:
        Columns 'date', 'play_count' (all plays that day), 'top_play_count'
        (plays of the day's most-played song), and 'top_songs' ("Track -
        Artist" for up to `max_songs` songs tied at the top, comma-separated,
        then "and N more" when more tied), ordered by date.
    """
    if filtered_df.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    # Zero or a negative count sliced nothing (or from the wrong end) and
    # still appended "and N more".
    max_songs = max(1, int(max_songs))

    with duck_connection(con, db_path) as con, temp_views(con) as register:
        df = frame_for_sql(with_track_id(filtered_df), ("ts",), text=_PLAY_TEXT_COLUMNS)
        rel = register("df_daily_in", df)
        isrc_join, recording_key = plays_recording_key(con)
        sql = f"""
            WITH keyed AS (
                SELECT CAST(p.ts AS DATE) AS date,
                       {recording_key} AS recording_key,
                       p.master_metadata_track_name AS track_name,
                       p.master_metadata_album_artist_name AS artist,
                       COALESCE(TRIM(p.artist_id), '') AS artist_id
                FROM {rel} p
                {isrc_join}
                WHERE p.ts IS NOT NULL
            ), names AS (
                -- CONCAT_WS skips a missing side; `||` would null the label.
                SELECT recording_key,
                       CONCAT_WS(' - ', shown.track_name, shown.artist) AS song
                FROM (
                    SELECT recording_key, {REPRESENTATIVE_TRACK_SQL} AS shown
                    FROM keyed
                    WHERE recording_key IS NOT NULL
                    GROUP BY 1
                )
            ), songs AS (
                SELECT date, recording_key, COUNT(*) AS plays
                FROM keyed
                GROUP BY 1, 2
            ), days AS (
                -- Plays that identify no song count toward the day, but
                -- cannot be its top song.
                SELECT date,
                       SUM(plays) AS play_count,
                       COALESCE(MAX(plays) FILTER (WHERE recording_key IS NOT NULL), 0)
                           AS top_play_count
                FROM songs
                GROUP BY 1
            ), tops AS (
                SELECT d.date, d.play_count, d.top_play_count,
                       COALESCE(
                           LIST(n.song ORDER BY n.song, s.recording_key)
                               FILTER (WHERE s.plays = d.top_play_count AND n.song <> ''),
                           []
                       ) AS tied
                FROM days d
                JOIN songs s ON s.date = d.date
                LEFT JOIN names n ON n.recording_key = s.recording_key
                GROUP BY 1, 2, 3
            )
            -- On a quiet day every song ties at one play, so the full list
            -- of ties can run to dozens; name the first few and count the rest.
            SELECT date,
                   CAST(play_count AS BIGINT) AS play_count,
                   CAST(top_play_count AS BIGINT) AS top_play_count,
                   ARRAY_TO_STRING(LIST_SLICE(tied, 1, ?), ', ')
                       || CASE WHEN LEN(tied) > ? THEN ' and ' || (LEN(tied) - ?) || ' more'
                               ELSE '' END AS top_songs
            FROM tops
            ORDER BY date
        """
        return con.execute(sql, [max_songs] * 3).df()[DAILY_COLUMNS]
