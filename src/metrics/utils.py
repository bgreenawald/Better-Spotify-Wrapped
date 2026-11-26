from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd

# Each artist's genres as display labels, "Child (Parent1, Parent2)" when the
# genre has parents and the bare name otherwise. One row per artist:
# `artist_id`, `artist_genres` (a list). Sorted, so identical calls return
# identical lists. Shared by `get_filtered_plays` and the top-artists metric.
ARTIST_GENRE_LABELS_SQL = """
    WITH parent_map AS (
        SELECT gh.child_genre_id,
               STRING_AGG(DISTINCT pg.name, ', ' ORDER BY pg.name) AS parent_names
        FROM genre_hierarchy gh
        JOIN dim_genres pg ON pg.genre_id = gh.parent_genre_id
        WHERE COALESCE(pg.active, TRUE)
        GROUP BY gh.child_genre_id
    ), labels AS (
        SELECT DISTINCT ag.artist_id,
               CASE
                   WHEN COALESCE(pm.parent_names, '') = '' THEN g.name
                   ELSE (g.name || ' (' || pm.parent_names || ')')
               END AS label
        FROM artist_genres ag
        JOIN dim_genres g ON g.genre_id = ag.genre_id
        LEFT JOIN parent_map pm ON pm.child_genre_id = g.genre_id
        WHERE COALESCE(g.active, TRUE)
    )
    SELECT artist_id, list(label ORDER BY label) AS artist_genres
    FROM labels
    GROUP BY artist_id
"""

# An artist's genre tags as the metrics count them: one row per
# (`artist_id`, `genre_id`), active genres only, and without a tag that is
# the parent of another tag on the same artist. `link-artist-genres` attaches
# both a subgenre and its parent to nearly every tagged artist, so counting
# every `artist_genres` row credited each play to the child *and* the parent:
# the parent ring of the sunburst was about double its children, and half of
# all genre play counts were the duplicate parent rows. A parent tag still
# counts for an artist who has no child tag under it.
EFFECTIVE_ARTIST_GENRES_SQL = """(
    SELECT ag.artist_id, ag.genre_id
    FROM artist_genres ag
    JOIN dim_genres g ON g.genre_id = ag.genre_id
    WHERE COALESCE(g.active, TRUE)
      AND NOT EXISTS (
          SELECT 1
          FROM genre_hierarchy gh
          JOIN artist_genres cag ON cag.genre_id = gh.child_genre_id
          JOIN dim_genres cg ON cg.genre_id = cag.genre_id
          WHERE gh.parent_genre_id = ag.genre_id
            AND gh.child_genre_id <> gh.parent_genre_id
            AND cag.artist_id = ag.artist_id
            AND COALESCE(cg.active, TRUE)
      )
)"""


def effective_artist_genres_sql(con: Any) -> str:
    """`EFFECTIVE_ARTIST_GENRES_SQL`, degraded to fit a reduced schema.

    Without `genre_hierarchy` there are no parents to leave out, and without
    `dim_genres.active` every genre counts as active.

    Args:
        con: DuckDB connection the query will run on.

    Returns:
        A parenthesized subquery yielding (`artist_id`, `genre_id`).
    """
    has_active = column_exists(con, "dim_genres", "active")
    if has_active and table_exists(con, "genre_hierarchy"):
        return EFFECTIVE_ARTIST_GENRES_SQL
    if not table_exists(con, "genre_hierarchy"):
        active = (
            " JOIN dim_genres g ON g.genre_id = ag.genre_id WHERE COALESCE(g.active, TRUE)"
            if has_active
            else ""
        )
        return f"(SELECT DISTINCT ag.artist_id, ag.genre_id FROM artist_genres ag{active})"
    return EFFECTIVE_ARTIST_GENRES_SQL.replace("COALESCE(g.active, TRUE)", "TRUE").replace(
        "COALESCE(cg.active, TRUE)", "TRUE"
    )


# The (title, artist, artist id) shown for a recording: the most frequent
# *tuple* among its plays, ties broken alphabetically. Taking MODE() of each
# column on its own could pair one release's title with another release's
# artist -- a combination no play ever had. Use over rows exposing
# `track_name`, `artist` and `artist_id`; yields a struct with those fields.
REPRESENTATIVE_TRACK_SQL = (
    "MODE({'track_name': track_name, 'artist': artist, 'artist_id': artist_id} "
    "ORDER BY track_name, artist, artist_id)"
)
# The same for an artist, over rows exposing `artist` and `artist_id`.
REPRESENTATIVE_ARTIST_SQL = (
    "MODE({'artist': artist, 'artist_id': artist_id} ORDER BY artist, artist_id)"
)


def normalized_isrc_sql(column: str) -> str:
    """SQL reducing an ISRC column to its canonical spelling, or NULL if blank.

    ISRCs arrive as `USCGH0941508`, `uscgh0941508` and `US-CGH-09-41508`;
    they are one code. Without this the same recording split into several
    entities.

    Args:
        column: The qualified ISRC column, e.g. "dt.track_isrc".

    Returns:
        A SQL expression: upper case, no hyphens or surrounding blanks.
    """
    return f"NULLIF(UPPER(REPLACE(TRIM({column}), '-', '')), '')"


def recording_key_sql(
    *,
    track_id: str,
    isrc: str | None = None,
    track_name: str | None = None,
    artist: str | None = None,
) -> str:
    """SQL for the identity of a recording. The one definition, used everywhere.

    The normalized ISRC when there is one, so a song released as a single and
    on an album is one entity; otherwise the track id; otherwise, for rows
    with neither, the title *and artist* together -- the title alone merged
    every artist's "Intro".

    Args:
        track_id: Qualified track-id column.
        isrc: Qualified ISRC column, or None when the schema has none.
        track_name: Qualified title column for the last-resort fallback.
        artist: Qualified artist-name column, paired with `track_name`.

    Returns:
        A SQL expression; NULL when the row carries none of these.
    """
    parts = [normalized_isrc_sql(isrc)] if isrc else []
    parts.append(f"NULLIF(TRIM(CAST({track_id} AS VARCHAR)), '')")
    if track_name:
        artist_part = f"COALESCE(CAST({artist} AS VARCHAR), '')" if artist else "''"
        parts.append(
            f"CASE WHEN {track_name} IS NOT NULL "
            f"THEN CONCAT('name:', {track_name}, CHR(31), {artist_part}) END"
        )
    return parts[0] if len(parts) == 1 else f"COALESCE({', '.join(parts)})"


def artist_key_sql(artist_id: str, artist_name: str) -> str:
    """SQL for the identity of an artist: the id, else the display name.

    Args:
        artist_id: Qualified artist-id column.
        artist_name: Qualified artist-name column.

    Returns:
        A SQL expression: 'id:<id>', or 'name:<name>' for rows without an id,
        or NULL when the row names no artist at all (so such plays do not
        collapse into one phantom artist).
    """
    return (
        f"CASE WHEN COALESCE(TRIM(CAST({artist_id} AS VARCHAR)), '') <> '' "
        f"THEN 'id:' || TRIM(CAST({artist_id} AS VARCHAR)) "
        f"WHEN COALESCE(TRIM({artist_name}), '') <> '' THEN 'name:' || {artist_name} END"
    )


def plays_recording_key(con: Any, alias: str = "p") -> tuple[str, str]:
    """The recording key for a registered plays frame, and the join it needs.

    ISRC lives in `dim_tracks`. Against a bare connection holding only the
    registered frame (or a reduced `dim_tracks` without `track_isrc`) the key
    degrades to the track id and then title + artist, so the metrics still run.

    Args:
        con: DuckDB connection the query will run on.
        alias: Alias of the plays frame, which must expose `track_id`,
            `master_metadata_track_name` and `master_metadata_album_artist_name`.

    Returns:
        `(join_sql, key_sql)`: the join aliases `dim_tracks` as `dt` and is
        empty when the schema is absent.
    """
    has_isrc = column_exists(con, "dim_tracks", "track_isrc")
    join = f"LEFT JOIN dim_tracks dt ON dt.track_id = {alias}.track_id" if has_isrc else ""
    key = recording_key_sql(
        isrc="dt.track_isrc" if has_isrc else None,
        track_id=f"{alias}.track_id",
        track_name=f"{alias}.master_metadata_track_name",
        artist=f"{alias}.master_metadata_album_artist_name",
    )
    return join, key


def _clean_text(series: pd.Series) -> pd.Series:
    """Stripped strings with blanks as missing."""
    return series.astype("string").str.strip().replace({"": pd.NA})


def recording_key_series(df: pd.DataFrame) -> pd.Series:
    """The pandas counterpart of `recording_key_sql`, for code with no connection.

    Args:
        df: Plays; any of `track_isrc`, `track_id`/`spotify_track_uri`,
            `master_metadata_track_name` and `master_metadata_album_artist_name`
            may be absent.

    Returns:
        One key per row, missing where the row identifies no recording.
    """
    key = pd.Series(pd.NA, index=df.index, dtype="string")
    if "track_isrc" in df.columns:
        key = _clean_text(df["track_isrc"]).str.replace("-", "", regex=False).str.upper()
        key = key.replace({"": pd.NA})
    if "track_id" in df.columns or "spotify_track_uri" in df.columns:
        key = key.fillna(_clean_text(with_track_id(df)["track_id"]))
    if "master_metadata_track_name" in df.columns:
        name = df["master_metadata_track_name"].astype("string")
        artist = (
            df["master_metadata_album_artist_name"].astype("string").fillna("")
            if "master_metadata_album_artist_name" in df.columns
            else ""
        )
        key = key.fillna("name:" + name + "\x1f" + artist)
    return key


def artist_key_series(df: pd.DataFrame) -> pd.Series:
    """The pandas counterpart of `artist_key_sql`.

    Args:
        df: Plays; `artist_id` and `master_metadata_album_artist_name` may
            each be absent.

    Returns:
        One key per row, missing where the row names no artist.
    """
    key = pd.Series(pd.NA, index=df.index, dtype="string")
    if "artist_id" in df.columns:
        key = "id:" + _clean_text(df["artist_id"])
    if "master_metadata_album_artist_name" in df.columns:
        key = key.fillna("name:" + _clean_text(df["master_metadata_album_artist_name"]))
    return key


_TRACK_URL = re.compile(r"open\.spotify\.com/(?:intl-[A-Za-z-]+/)?track/([^/?#\s]+)")


def extract_track_id(uri: Any) -> str | None:
    """Extract a Spotify track ID from a URI or URL.

    The one parser for track references: ingest and the metrics both use it,
    so a value cannot parse one way on the way in and another on the way out.
    Other entity URIs (`spotify:episode:...`) are rejected rather than having
    their last segment mistaken for a track ID.

    Args:
        uri: A `spotify:track:ID` URI, an open.spotify.com track URL (with or
            without a locale segment such as `/intl-en/`), or any other value.
            Non-strings (including NaN) return None.

    Returns:
        The track ID, or None if it cannot be parsed.
    """
    if not isinstance(uri, str):
        return None
    s = uri.strip()

    if s.startswith("spotify:track:"):
        return s.split(":")[-1].strip() or None

    # https://open.spotify.com/track/<id>[?...], optionally /intl-xx/track/<id>
    match = _TRACK_URL.search(s)
    return match.group(1) if match else None


@contextmanager
def duck_connection(con: Any | None = None, db_path: str | Path | None = None) -> Iterator[Any]:
    """Yield a DuckDB connection, opening (and later closing) one if needed.

    A caller-supplied connection is yielded as is and left open; otherwise a
    connection to `db_path` is opened for the block and closed after it. The
    metrics only read, so that connection is read-only: it cannot take the
    write lock away from an ingest running at the same time.

    Args:
        con: An open connection to reuse.
        db_path: Database to open when `con` is None.

    Yields:
        The connection.

    Raises:
        ValueError: If neither `con` nor `db_path` is given.
    """
    if con is not None:
        yield con
        return
    if db_path is None:
        raise ValueError("A DuckDB connection or db_path is required.")
    # An in-memory database cannot be opened read-only.
    owned = duckdb.connect(str(db_path), read_only=str(db_path) != ":memory:")
    try:
        yield owned
    finally:
        owned.close()


def register_temp(con: Any, name: str, df: pd.DataFrame) -> str:
    """Register a DataFrame under `name`, replacing any earlier registration.

    Args:
        con: DuckDB connection.
        name: Relation name to register.
        df: Frame to expose.

    Returns:
        `name`, for use in SQL.
    """
    with contextlib.suppress(Exception):
        con.unregister(name)
    con.register(name, df)
    return name


def unregister_temp(con: Any, *names: str) -> None:
    """Drop relations registered with `register_temp`; missing ones are ignored."""
    for name in names:
        if name:
            with contextlib.suppress(Exception):
                con.unregister(name)


@contextmanager
def temp_views(con: Any) -> Iterator[Callable[[str, pd.DataFrame], str]]:
    """Register DataFrames for the duration of a block, then unregister them.

    The metrics register their input under fixed names on a connection the
    caller owns. Left registered, each kept its (possibly very large) frame
    alive for the life of the connection and stayed visible to later queries.

    Args:
        con: DuckDB connection.

    Yields:
        `register(name, df) -> name`, with `register_temp`'s behavior.
    """
    names: list[str] = []

    def register(name: str, df: pd.DataFrame) -> str:
        names.append(name)
        return register_temp(con, name, df)

    try:
        yield register
    finally:
        unregister_temp(con, *names)


def register_list_param(con: Any, name: str, values: Iterable[Any] | None) -> str:
    """Register a list as a one-column (`val`, VARCHAR) temp relation.

    Used for exclusion lists. Missing and blank entries are dropped: a NULL in
    the list made `NOT IN` unknown for every row and silently removed all
    plays, and an empty list of no particular type could not be lower-cased.
    Any iterable is accepted, including a generator.

    Args:
        con: DuckDB connection.
        name: Suffix of the relation name (`tmp_<name>`).
        values: The values, or None.

    Returns:
        The relation name, or "" when there are no usable values.
    """
    if values is None:
        return ""
    if isinstance(values, str):
        values = [values]
    cleaned: list[str] = []
    for value in values:
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            continue
        text = str(value)
        if text.strip():
            cleaned.append(text)
    if not cleaned:
        return ""
    frame = pd.DataFrame({"val": pd.Series(cleaned, dtype="string")})
    return register_temp(con, f"tmp_{name}", frame)


def frame_for_sql(
    df: pd.DataFrame, columns: Sequence[str], *, text: Sequence[str] = ()
) -> pd.DataFrame:
    """The columns of `df` a query reads, safe to register with DuckDB.

    A text column that is absent, or present but entirely null, would reach
    DuckDB untyped (as NULL or DOUBLE) and fail to bind in `TRIM()` or a join
    on a VARCHAR key. Such columns are supplied as all-null strings instead.

    Args:
        df: Source frame.
        columns: Columns that must exist in `df`.
        text: Optional text columns, added after `columns`.

    Returns:
        A frame with `columns` then `text`, in that order.

    Raises:
        KeyError: If one of `columns` is missing.
    """
    out = df[[*columns, *(c for c in text if c in df.columns)]]
    untyped = {
        c: pd.Series(pd.NA, index=out.index, dtype="string")
        for c in text
        if c not in out.columns or bool(out[c].isna().all())
    }
    if untyped:
        out = out.assign(**untyped)
    return out[[*columns, *text]]


def with_track_id(df: pd.DataFrame) -> pd.DataFrame:
    """Return `df` with a `track_id` column, deriving it from the URI if absent.

    Args:
        df: Plays, carrying `track_id` or `spotify_track_uri`.

    Returns:
        `df` itself when it already has `track_id`, otherwise a copy with it.
    """
    if "track_id" in df.columns:
        return df
    if "spotify_track_uri" not in df.columns:
        # Typed, so DuckDB sees VARCHAR rather than an untyped all-null column.
        return df.assign(track_id=pd.Series(pd.NA, index=df.index, dtype="string"))
    return df.assign(track_id=df["spotify_track_uri"].map(extract_track_id).astype("string"))


def track_play_counts(df: pd.DataFrame, by: tuple[str, ...] = ()) -> pd.DataFrame:
    """Plays per track: one row per `track_id` (and `by` keys) with a `play_count`.

    The primary `artist_id` is carried along when `df` has it, so the genre
    metrics can join on it directly instead of resolving every track's
    primary artist again through `v_primary_artist_per_track`.

    Args:
        df: Plays, carrying `track_id` or `spotify_track_uri`.
        by: Extra grouping columns, e.g. ("month",).

    Returns:
        Columns `*by`, `track_id`, `artist_id` (when present in `df`),
        `play_count`; plays with no track id are dropped.
    """
    keys = [*by, "track_id"] + (["artist_id"] if "artist_id" in df.columns else [])
    return (
        with_track_id(df)
        .dropna(subset=["track_id"])
        .groupby(keys, dropna=False)
        .size()
        .reset_index(name="play_count")
    )


def primary_artist_plays_sql(rel: str, counts: pd.DataFrame) -> str:
    """A subquery over `rel` (from `track_play_counts`) with each row's primary artist.

    Uses the `artist_id` column when `track_play_counts` carried one, and only
    otherwise resolves it through `v_primary_artist_per_track`.

    Args:
        rel: Registered name of `counts`.
        counts: The frame registered as `rel`.

    Returns:
        A parenthesized subquery with `rel`'s columns plus `artist_id`.
    """
    if "artist_id" in counts.columns:
        # The cast keeps an all-null (hence untyped) column joinable.
        return (
            f"(SELECT * REPLACE (CAST(artist_id AS VARCHAR) AS artist_id) "
            f"FROM {rel} WHERE artist_id IS NOT NULL)"
        )
    return (
        f"(SELECT p.*, pa.artist_id FROM {rel} p "
        "JOIN v_primary_artist_per_track pa ON pa.track_id = p.track_id)"
    )


def top_names_sql(name: str, count: str = "play_count", order: str = "rn") -> str:
    """SQL aggregate rendering ranked rows as "Name (12 plays), Other (1 play)".

    Args:
        name: Column holding the display name.
        count: Column holding the play count.
        order: Column giving the ranking order.

    Returns:
        A STRING_AGG expression to use in a grouped SELECT.
    """
    plays = f"CAST({count} AS BIGINT)"
    unit = f"CASE WHEN {plays} = 1 THEN ' play)' ELSE ' plays)' END"
    return f"STRING_AGG({name} || ' (' || {plays} || {unit}, ', ' ORDER BY {order})"


def inclusive_end_bound(end: Any) -> Any:
    """Normalize a range end so the whole final day is included.

    Callers pass a date-only or midnight timestamp to mean "through this day"
    (a date picker value, or ``datetime(year, 12, 31)``). Comparing
    ``played_at <= midnight`` silently drops every play on that last day, so a
    midnight bound is pushed to the end of the same day. A bound that carries a
    real time of day is honored as given.

    Args:
        end: The end of the range, or None.

    Returns:
        A ``pandas.Timestamp`` covering the full day, or None if ``end`` is None.
    """
    if end is None:
        return None
    ts = pd.to_datetime(end)
    if pd.isna(ts):
        return None
    if (ts.hour, ts.minute, ts.second, ts.microsecond, getattr(ts, "nanosecond", 0)) == (
        0,
        0,
        0,
        0,
        0,
    ):
        return ts + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    return ts


def local_bound_to_utc(value: Any, *, end: bool = False, tz: str | None = None) -> pd.Timestamp:
    """Convert a date-range bound to the naive UTC `fact_plays.played_at` uses.

    Comparing a *converted column* to the bound (`played_at AT TIME ZONE ...
    >= ?`) hides the column from the (user_id, played_at) index, so every
    query scanned the user's whole history. Converting the bound instead
    leaves a plain range predicate on the stored column.

    A naive bound is read as display-local wall time. A tz-aware bound names
    an instant and is converted as such; bound as a TIMESTAMPTZ parameter it
    was interpreted in the DuckDB session zone rather than the display zone.

    Args:
        value: The bound; anything `pandas.Timestamp` accepts.
        end: True for an upper bound. Only matters at a DST change: an
            ambiguous or nonexistent wall time resolves outward, so the range
            never loses the hour.
        tz: IANA timezone name; defaults to `display_timezone()`.

    Returns:
        The bound as a naive UTC timestamp.
    """
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        return ts.tz_convert("UTC").tz_localize(None)
    zone = tz or display_timezone()
    if zone.upper() == "UTC":
        return ts
    localized = ts.tz_localize(
        _quote_tz(zone),
        ambiguous=not end,  # the first (DST) occurrence for a start, the second for an end
        nonexistent="shift_backward" if end else "shift_forward",
    )
    return localized.tz_convert("UTC").tz_localize(None)


def display_timezone() -> str:
    """The timezone day/month bucketing should use for display.

    `fact_plays.played_at` is stored as naive UTC, but listening happens in
    local time: on the live data 13.6% of plays fall on a different calendar
    day once converted, and a late-evening play can land in the wrong month
    or even the wrong year. Set `DISPLAY_TIMEZONE` to an IANA name to override;
    "UTC" keeps the old behavior.

    Returns:
        An IANA timezone name, defaulting to the machine's local zone.
    """
    configured = os.getenv("DISPLAY_TIMEZONE")
    if configured:
        return configured

    # datetime.now().astimezone() yields an abbreviation like "EDT", which is
    # not an IANA name, so resolve the platform's zoneinfo link instead.
    try:
        link = os.path.realpath("/etc/localtime")
        if "zoneinfo" in link:
            name = link.split("zoneinfo/", 1)[1]
            ZoneInfo(name)
            return name
    except (OSError, ValueError, KeyError):
        # No /etc/localtime, or it names a zone this platform lacks; try the
        # interpreter's own view next.
        pass

    try:
        name = getattr(datetime.now().astimezone().tzinfo, "key", None)
        if name:
            ZoneInfo(name)
            return name
    except (ValueError, KeyError):
        pass
    return "UTC"


def local_ts_sql(column: str, tz: str | None = None) -> str:
    """SQL converting a naive-UTC timestamp column to display-local time.

    Args:
        column: The qualified column expression, e.g. "p.played_at".
        tz: IANA timezone name; defaults to `display_timezone()`.

    Returns:
        A SQL expression yielding a naive local timestamp. When the zone is
        UTC the column is returned untouched, so no ICU work is done.
    """
    zone = tz or display_timezone()
    if zone.upper() == "UTC":
        return column
    return f"(({column}) AT TIME ZONE 'UTC' AT TIME ZONE '{_quote_tz(zone)}')"


# IANA names are letters, digits and "_ + - /" ("America/Port-au-Prince",
# "Etc/GMT+5"). Nothing else may be interpolated into SQL.
_TZ_NAME = re.compile(r"[A-Za-z0-9_+\-]+(?:/[A-Za-z0-9_+\-]+)*")


def _quote_tz(zone: str) -> str:
    """Reject anything that is not a plain IANA zone name.

    The zone is interpolated into SQL, so it must not carry a quote. It comes
    from the environment rather than from user input, but validating keeps the
    interpolation obviously safe: the name must match an allowlist of
    characters *and* resolve as a zone, so safety does not rest on what
    `ZoneInfo` happens to accept.

    Args:
        zone: Candidate timezone name.

    Returns:
        The zone, unchanged.

    Raises:
        ValueError: If the name is not a valid IANA zone.
    """
    if not isinstance(zone, str) or _TZ_NAME.fullmatch(zone) is None:
        raise ValueError(f"Invalid DISPLAY_TIMEZONE {zone!r}")
    try:
        ZoneInfo(zone)
    except Exception as exc:
        raise ValueError(f"Invalid DISPLAY_TIMEZONE {zone!r}") from exc
    return zone


def table_exists(con: Any, name: str) -> bool:
    """Whether a table or view is present in the connected database.

    Several metrics can use the normalized schema when it is there (to key
    entities by ISRC, say) but must still work against a bare connection
    holding only a registered DataFrame.

    Args:
        con: DuckDB connection.
        name: Unqualified table or view name.

    Returns:
        True when the object exists and can be queried.
    """
    try:
        row = con.execute(
            "SELECT 1 FROM duckdb_tables() WHERE LOWER(table_name) = LOWER(?) "
            "UNION ALL SELECT 1 FROM duckdb_views() WHERE LOWER(view_name) = LOWER(?) LIMIT 1",
            [name, name],
        ).fetchall()
        return bool(row)
    except Exception:
        return False


def column_exists(con: Any, table: str, column: str) -> bool:
    """Whether a table exists and has the given column.

    Checking the table alone is not enough: a caller may attach a reduced
    `dim_tracks` that lacks `track_isrc`, and referencing a missing column
    fails at bind time.

    Args:
        con: DuckDB connection.
        table: Unqualified table or view name.
        column: Column name to look for.

    Returns:
        True when both the object and the column are present.
    """
    try:
        row = con.execute(
            "SELECT 1 FROM information_schema.columns "
            "WHERE LOWER(table_name) = LOWER(?) AND LOWER(column_name) = LOWER(?) LIMIT 1",
            [table, column],
        ).fetchall()
        return bool(row)
    except Exception:
        return False
