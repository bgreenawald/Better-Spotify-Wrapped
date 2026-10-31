"""The one definition of which plays count, shared by every tab.

`get_filtered_plays` (Wrapped, Trends) and `compute_social_regions` (Social)
used to build this WHERE clause separately. The copies drifted -- one kept
skipped plays, one compared exclusions case-sensitively -- so the same filter
meant different things on different tabs. Both now call `build_play_filter`.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.metrics.utils import (
    inclusive_end_bound,
    local_ts_sql,
    register_list_param,
    table_exists,
)

# The joins the filter's predicates refer to: `p` is fact_plays, `t` the
# track, `ar` its primary artist and `al` its album.
#
# v_primary_artist_per_track, not the raw bridge: the DDL's PK is
# (track_id, artist_id, role), so two 'primary' rows for one track are
# permitted and would duplicate every play of it. The view picks exactly one.
_BASE_JOINS = """
    LEFT JOIN dim_tracks t ON t.track_id = p.track_id
    LEFT JOIN v_primary_artist_per_track b ON b.track_id = p.track_id
    LEFT JOIN dim_artists ar ON ar.artist_id = b.artist_id"""
_ALBUM_JOIN = """
    LEFT JOIN dim_albums al ON al.album_id = t.album_id"""


@dataclass(frozen=True)
class PlayFilter:
    """The joins and WHERE clause selecting counted plays, and its parameters.

    Use as `FROM fact_plays p {joins} WHERE {where}`.

    Attributes:
        joins: The joins `where` refers to (`t`, `ar`, and `al` when present).
        where: The predicates, joined with AND.
        params: One positional parameter per `?` in `where`, in order.
    """

    joins: str
    where: str
    params: list[Any]


def to_datetime(value: object) -> dt.datetime | None:
    """Coerce a date-like value to a datetime, or None if it is missing or invalid."""
    if value is None:
        return None
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.to_pydatetime()


def build_play_filter(
    con: Any,
    *,
    user_ids: Sequence[str],
    start_date: object = None,
    end_date: object = None,
    exclude_december: bool = True,
    remove_incognito: bool = True,
    excluded_tracks: Sequence[str] | None = None,
    excluded_artists: Sequence[str] | None = None,
    excluded_albums: Sequence[str] | None = None,
    excluded_genres: Sequence[str] | None = None,
    join_albums: bool = True,
) -> PlayFilter:
    """Build the filter selecting the plays that count as listens.

    Always dropped: plays with no listening time, unknown start or end
    reasons, and skipped plays (median ~10s against ~200s for the rest). Date
    bounds and December are judged in display-local time, and an end date is
    inclusive of its whole day. Name exclusions are case-insensitive. A genre
    exclusion drops tracks whose primary artist carries that genre or a child
    of it.

    Exclusion lists are registered on `con` as temp relations, so the filter
    must be used on the connection that built it.

    Args:
        con: DuckDB connection the query will run on.
        user_ids: One or more users whose plays to keep.
        start_date: Inclusive lower bound, or None.
        end_date: Inclusive upper bound (whole day when date-only), or None.
        exclude_december: Drop December plays.
        remove_incognito: Drop private-session plays.
        excluded_tracks: Track names to drop.
        excluded_artists: Primary-artist names to drop.
        excluded_albums: Album names to drop.
        excluded_genres: Genre names to drop.
        join_albums: Join `dim_albums` as `al` even without an album
            exclusion, for callers that select the album name.

    Returns:
        The WHERE clause and its parameters.
    """
    if not user_ids:
        raise ValueError("at least one user id is required")

    local_ts = local_ts_sql("p.played_at")
    placeholders = ", ".join("?" for _ in user_ids)
    filters = [f"p.user_id IN ({placeholders})"]
    params: list[Any] = [str(u) for u in user_ids]

    start = to_datetime(start_date)
    end = to_datetime(end_date)
    if start is not None:
        filters.append(f"{local_ts} >= ?")
        params.append(start)
    if end is not None:
        filters.append(f"{local_ts} <= ?")
        params.append(inclusive_end_bound(end).to_pydatetime())
    if exclude_december:
        filters.append(f"EXTRACT(month FROM {local_ts}) <> 12")
    filters += [
        "COALESCE(p.duration_ms, 0) > 0",
        "COALESCE(p.reason_start, 'unknown') <> 'unknown'",
        "COALESCE(p.reason_end, 'unknown') <> 'unknown'",
        "COALESCE(p.skipped, FALSE) = FALSE",
    ]
    if remove_incognito:
        filters.append("COALESCE(p.incognito_mode, FALSE) = FALSE")

    for column, name, values in (
        ("t.track_name", "excluded_tracks", excluded_tracks),
        ("ar.artist_name", "excluded_artists", excluded_artists),
        ("al.album_name", "excluded_albums", excluded_albums),
    ):
        rel = register_list_param(con, name, values)
        if rel:
            filters.append(f"LOWER(COALESCE({column}, '')) NOT IN (SELECT LOWER(val) FROM {rel})")

    rel_genres = register_list_param(con, "excluded_genres", excluded_genres)
    if rel_genres and all(
        table_exists(con, name) for name in ("dim_genres", "artist_genres", "bridge_track_artists")
    ):
        parent_match = ""
        if table_exists(con, "genre_hierarchy"):
            parent_match = (
                " OR EXISTS (SELECT 1 FROM genre_hierarchy gh"
                " JOIN dim_genres pg ON pg.genre_id = gh.parent_genre_id"
                " WHERE gh.child_genre_id = ag.genre_id"
                f" AND LOWER(pg.name) IN (SELECT LOWER(val) FROM {rel_genres}))"
            )
        filters.append(
            "NOT EXISTS (SELECT 1 FROM bridge_track_artists xb"
            " JOIN artist_genres ag ON ag.artist_id = xb.artist_id"
            " JOIN dim_genres g ON g.genre_id = ag.genre_id"
            " WHERE xb.role = 'primary' AND xb.track_id = p.track_id"
            f" AND (LOWER(g.name) IN (SELECT LOWER(val) FROM {rel_genres}){parent_match}))"
        )

    joins = _BASE_JOINS + (_ALBUM_JOIN if join_albums or excluded_albums else "")
    return PlayFilter(joins=joins, where=" AND\n      ".join(filters), params=params)
