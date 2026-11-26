"""The one definition of which plays count, shared by every tab.

`get_filtered_plays` (Wrapped, Trends) and `compute_social_regions` (Social)
used to build this WHERE clause separately. The copies drifted -- one kept
skipped plays, one compared exclusions case-sensitively -- so the same filter
meant different things on different tabs. Both now call `build_play_filter`.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.metrics.utils import (
    inclusive_end_bound,
    local_bound_to_utc,
    local_ts_sql,
    register_list_param,
    table_exists,
    unregister_temp,
)

logger = logging.getLogger(__name__)

# The joins the filter's predicates refer to: `p` is fact_plays, `t` the
# track, `ar` its primary artist (`artist_id`, `artist_name`) and `al` its
# album.
#
# v_primary_artist_per_track, not the raw bridge: the DDL's PK is
# (track_id, artist_id, role), so two 'primary' rows for one track are
# permitted and would duplicate every play of it. The view picks exactly one,
# and already carries the artist's name, so dim_artists is not joined again.
_BASE_JOINS = """
    LEFT JOIN dim_tracks t ON t.track_id = p.track_id
    LEFT JOIN v_primary_artist_per_track ar ON ar.track_id = p.track_id"""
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
        temp_relations: Exclusion lists registered on the connection, which
            the query needs while it runs. Call `release` afterwards.
    """

    joins: str
    where: str
    params: list[Any]
    temp_relations: tuple[str, ...] = ()

    def release(self, con: Any) -> None:
        """Unregister the exclusion lists once the query has run.

        Args:
            con: The connection the filter was built on.
        """
        unregister_temp(con, *self.temp_relations)


def to_datetime(value: object) -> dt.datetime | None:
    """Coerce a date-like value to a datetime; None when there is no value.

    Raises:
        ValueError: If a value is given but is not a date. It used to be
            dropped silently, which turned a mistyped bound into no bound and
            returned the whole history as if it were the requested range.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Not a valid date: {value!r}") from exc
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
    inclusive of its whole day; a tz-aware bound is an instant and is honored
    as one. Name exclusions are case-insensitive and ignore missing or blank
    entries. A genre exclusion drops tracks whose primary artist carries that
    (active) genre or a child of it.

    Exclusion lists are registered on `con` as temp relations, so the filter
    must be used on the connection that built it; call `PlayFilter.release`
    when the query is done.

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

    Raises:
        ValueError: If no user is given, or a date bound is not a date.
    """
    if not user_ids:
        raise ValueError("at least one user id is required")

    local_ts = local_ts_sql("p.played_at")
    placeholders = ", ".join("?" for _ in user_ids)
    filters = [f"p.user_id IN ({placeholders})"]
    params: list[Any] = [str(u) for u in user_ids]

    start = to_datetime(start_date)
    end = to_datetime(end_date)
    # The bounds are converted to stored (naive UTC) time rather than the
    # column to local time, so these stay range predicates the
    # (user_id, played_at) index can serve.
    if start is not None:
        filters.append("p.played_at >= ?")
        params.append(local_bound_to_utc(start).to_pydatetime())
    if end is not None:
        filters.append("p.played_at <= ?")
        params.append(local_bound_to_utc(inclusive_end_bound(end), end=True).to_pydatetime())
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

    relations: list[str] = []
    joined_albums = False
    for column, name, values in (
        ("t.track_name", "excluded_tracks", excluded_tracks),
        ("ar.artist_name", "excluded_artists", excluded_artists),
        ("al.album_name", "excluded_albums", excluded_albums),
    ):
        rel = register_list_param(con, name, values)
        if rel:
            relations.append(rel)
            joined_albums = joined_albums or column.startswith("al.")
            # NOT EXISTS, not NOT IN: one NULL on either side makes NOT IN
            # unknown, which dropped the row (or, with a NULL in the list,
            # every row). A play whose name is unknown matches no exclusion.
            filters.append(
                f"NOT EXISTS (SELECT 1 FROM {rel} x WHERE LOWER(x.val) = LOWER({column}))"
            )

    rel_genres = register_list_param(con, "excluded_genres", excluded_genres)
    if rel_genres:
        relations.append(rel_genres)
        if all(table_exists(con, name) for name in ("dim_genres", "artist_genres")):
            parent_match = ""
            if table_exists(con, "genre_hierarchy"):
                parent_match = (
                    " OR EXISTS (SELECT 1 FROM genre_hierarchy gh"
                    " JOIN dim_genres pg ON pg.genre_id = gh.parent_genre_id"
                    " WHERE gh.child_genre_id = ag.genre_id AND COALESCE(pg.active, TRUE)"
                    f" AND LOWER(pg.name) IN (SELECT LOWER(val) FROM {rel_genres}))"
                )
            # Judged on `ar`, the one primary artist the rest of the filter
            # (and every metric) attributes the play to.
            filters.append(
                "NOT EXISTS (SELECT 1 FROM artist_genres ag"
                " JOIN dim_genres g ON g.genre_id = ag.genre_id"
                " WHERE ag.artist_id = ar.artist_id AND COALESCE(g.active, TRUE)"
                f" AND (LOWER(g.name) IN (SELECT LOWER(val) FROM {rel_genres}){parent_match}))"
            )
        else:
            logger.warning(
                "Genre exclusions ignored: dim_genres/artist_genres are not in this database"
            )

    joins = _BASE_JOINS + (_ALBUM_JOIN if join_albums or joined_albums else "")
    return PlayFilter(
        joins=joins,
        where=" AND\n      ".join(filters),
        params=params,
        temp_relations=tuple(relations),
    )
