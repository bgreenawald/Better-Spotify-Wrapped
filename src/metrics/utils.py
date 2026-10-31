from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable, Iterator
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


def extract_track_id(uri: Any) -> str | None:
    """Extract a Spotify track ID from a URI or URL.

    The one parser for track references: ingest and the metrics both use it,
    so a value cannot parse one way on the way in and another on the way out.
    Other entity URIs (`spotify:episode:...`) are rejected rather than having
    their last segment mistaken for a track ID.

    Args:
        uri: A `spotify:track:ID` URI, an open.spotify.com track URL, or any
            other value. Non-strings (including NaN) return None.

    Returns:
        The track ID, or None if it cannot be parsed.
    """
    if not isinstance(uri, str):
        return None
    s = uri.strip()

    if s.startswith("spotify:track:"):
        return s.split(":")[-1].strip() or None

    # https://open.spotify.com/track/<id>[?...]
    if "open.spotify.com/track/" in s:
        part = s.split("open.spotify.com/track/")[-1]
        return part.split("?")[0].split("/")[0].strip() or None

    return None


@contextmanager
def duck_connection(con: Any | None = None, db_path: str | Path | None = None) -> Iterator[Any]:
    """Yield a DuckDB connection, opening (and later closing) one if needed.

    A caller-supplied connection is yielded as is and left open; otherwise a
    connection to `db_path` is opened for the block and closed after it.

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
    owned = duckdb.connect(str(db_path))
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


def register_list_param(con: Any, name: str, values: Iterable[str] | None) -> str:
    """Register a list as a one-column (`val`) temp relation.

    Used for exclusion lists, which are matched with `IN (SELECT val ...)`.

    Args:
        con: DuckDB connection.
        name: Suffix of the relation name (`tmp_<name>`).
        values: The values, or None.

    Returns:
        The relation name, or "" when there are no values.
    """
    if not values:
        return ""
    return register_temp(con, f"tmp_{name}", pd.DataFrame({"val": list(values)}))


def with_track_id(df: pd.DataFrame) -> pd.DataFrame:
    """Return `df` with a `track_id` column, deriving it from the URI if absent.

    Args:
        df: Plays, carrying `track_id` or `spotify_track_uri`.

    Returns:
        `df` itself when it already has `track_id`, otherwise a copy with it.
    """
    if "track_id" in df.columns:
        return df
    uris = df["spotify_track_uri"] if "spotify_track_uri" in df.columns else pd.Series(dtype=str)
    return df.assign(track_id=uris.apply(extract_track_id))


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
        return f"(SELECT * FROM {rel} WHERE artist_id IS NOT NULL)"
    return (
        f"(SELECT p.*, pa.artist_id FROM {rel} p "
        "JOIN v_primary_artist_per_track pa ON pa.track_id = p.track_id)"
    )


def top_names_sql(name: str, count: str = "play_count", order: str = "rn") -> str:
    """SQL aggregate rendering ranked rows as "Name (12 plays), Other (9 plays)".

    Args:
        name: Column holding the display name.
        count: Column holding the play count.
        order: Column giving the ranking order.

    Returns:
        A STRING_AGG expression to use in a grouped SELECT.
    """
    return (
        f"STRING_AGG({name} || ' (' || CAST({count} AS BIGINT) || ' plays)', ', ' ORDER BY {order})"
    )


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


def _quote_tz(zone: str) -> str:
    """Reject anything that is not a plain IANA zone name.

    The zone is interpolated into SQL, so it must not carry a quote. It comes
    from the environment rather than from user input, but validating keeps the
    interpolation obviously safe.

    Args:
        zone: Candidate timezone name.

    Returns:
        The zone, unchanged.

    Raises:
        ValueError: If the name is not a valid IANA zone.
    """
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
