from __future__ import annotations

import heapq
import itertools
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any, Literal

import pandas as pd

from src.metrics.play_filter import PlayFilter, build_play_filter
from src.metrics.utils import column_exists, recording_key_sql

Mode = Literal["tracks", "artists", "genres"]

# The most items a region will ever list, per mode. A display bound only:
# region membership and `totals` are exact and never depend on it.
CONSIDER_LIMITS: dict[Mode, int] = {"tracks": 250, "artists": 100, "genres": 50}


@dataclass(frozen=True)
class RegionItem:
    id: str
    name: str
    joint_rank: float
    ranks: dict[str, int]
    counts: dict[str, int]
    # Only for genre mode: top 1–2 artist names relevant to the region
    top_artists: list[str] | None = None


@dataclass(frozen=True)
class _GenreArtist:
    """One artist's standing within a genre for one user."""

    name: str
    plays: int
    rnk: int


def _base_plays_sql(play_filter: PlayFilter) -> str:
    """The "WITH base AS (...)" prefix: the filtered plays, one row each.

    Args:
        play_filter: From `build_play_filter`; its params bind to this SQL.

    Returns:
        The CTE prefix, to be followed by more CTEs or a SELECT.
    """
    # MATERIALIZED: the query reads `base` twice (ranks and per-user totals)
    # and the filter must not be re-evaluated for each reference.
    return (
        "WITH base AS MATERIALIZED (\n"
        "  SELECT p.user_id, p.track_id, p.played_at\n"
        "  FROM fact_plays p\n"
        f"  {play_filter.joins}\n"
        f"  WHERE {play_filter.where}\n"
        ")\n"
    )


def _ranks_sql(
    mode: Mode,
    *,
    hide_parent_genres: bool = False,
    has_isrc: bool = False,
    has_genre_active: bool = True,
    has_genre_level: bool = True,
) -> str:
    """Return the CTEs for per-user counts and ranks, prefixed with a comma.

    Ranks are dense and share a value on a genuine tie. This matters because
    `joint_rank` is the mean of a region's per-user ranks: while the window
    carried an alphabetical tiebreaker, two entities on the same play count
    got different ranks, so the cross-user ordering followed the alphabet
    rather than listening. Display order still breaks ties by name, but that
    happens when sorting rows, not when assigning the rank.

    Genre mode also returns each genre's artists (`artist_id`, `artist_name`,
    `artist_plays`, `artist_rnk`), one row per (user, genre, artist), and
    leaves out genres deactivated in `dim_genres`.

    Must follow immediately after "WITH base AS (...)".

    Args:
        mode: Which entity is ranked.
        hide_parent_genres: In genre mode, drop level-0 genres.
        has_isrc: Whether `dim_tracks.track_isrc` exists to key recordings by.
        has_genre_active: Whether `dim_genres.active` exists (a reduced
            schema may lack it; every genre then counts as active).
        has_genre_level: Whether `dim_genres.level` exists.

    Returns:
        The CTEs, ending with `ranks`.
    """
    # The shared recording key, so Social agrees with Wrapped and Trends on
    # what one song is (ISRC compared without case or hyphens).
    track_entity_id = recording_key_sql(
        track_id="t.track_id", isrc="t.track_isrc" if has_isrc else None
    )
    if mode == "tracks":
        return "".join(
            [
                ",\n",
                # Keyed by recording (ISRC, falling back to track_id) so the
                # same song reaches the overlap as one entity however it was
                # released. Keying by track_id meant two users who both played
                # a song -- one from the single, one from the album -- did not
                # register as sharing it, and the same song counted twice in
                # Wrapped's terms.
                "counts AS (\n",
                f"  SELECT b.user_id, {track_entity_id} AS entity_id,\n",
                "         MODE(t.track_name ORDER BY t.track_name) AS entity_name,\n",
                "         COUNT(*) AS play_count\n",
                "  FROM base b\n",
                "  JOIN dim_tracks t ON t.track_id = b.track_id\n",
                "  GROUP BY 1,2\n",
                "),\n",
                "ranks AS (\n",
                "  SELECT user_id, entity_id, entity_name, play_count,\n",
                "         DENSE_RANK() OVER (PARTITION BY user_id ORDER BY play_count DESC) AS rnk\n",
                "  FROM counts\n",
                ")\n",
            ]
        )
    # Both remaining modes take the artist from v_primary_artist_per_track, not
    # the raw bridge. The bridge's key is (track_id, artist_id, role), so a
    # track may carry two 'primary' rows; joining it directly counted every
    # play of such a track once per row, while the play filter (which joins
    # the view) judged exclusions against only one of them.
    if mode == "artists":
        return "".join(
            [
                ",\n",
                "counts AS (\n",
                "  SELECT b.user_id, pa.artist_id AS entity_id, pa.artist_name AS entity_name,\n",
                "         COUNT(*) AS play_count\n",
                "  FROM base b\n",
                "  JOIN v_primary_artist_per_track pa ON pa.track_id = b.track_id\n",
                "  GROUP BY 1,2,3\n",
                "),\n",
                "ranks AS (\n",
                "  SELECT user_id, entity_id, entity_name, play_count,\n",
                "         DENSE_RANK() OVER (PARTITION BY user_id ORDER BY play_count DESC) AS rnk\n",
                "  FROM counts\n",
                ")\n",
            ]
        )
    # genres: one row per (user, genre, artist). A play has exactly one primary
    # artist, so a genre's plays are the sum over its artists; carrying the
    # artist grain here is what lets one query serve both the genre ranks and
    # each region's top artists.
    conds = ""
    if has_genre_active:
        conds += " AND COALESCE(dg.active, TRUE)"
    if hide_parent_genres and has_genre_level:
        conds += " AND COALESCE(dg.level, 1) <> 0"
    return "".join(
        [
            ",\n",
            "genre_artist AS (\n",
            "  SELECT b.user_id, dg.genre_id AS entity_id, dg.name AS entity_name,\n",
            "         pa.artist_id, pa.artist_name, COUNT(*) AS artist_plays\n",
            "  FROM base b\n",
            "  JOIN v_primary_artist_per_track pa ON pa.track_id = b.track_id\n",
            "  JOIN artist_genres g ON g.artist_id = pa.artist_id\n",
            f"  JOIN dim_genres dg ON dg.genre_id = g.genre_id{conds}\n",
            "  GROUP BY 1,2,3,4,5\n",
            "),\n",
            "counts AS (\n",
            "  SELECT *,\n",
            "         SUM(artist_plays) OVER (PARTITION BY user_id, entity_id) AS play_count,\n",
            "         DENSE_RANK() OVER (\n",
            "           PARTITION BY user_id, entity_id ORDER BY artist_plays DESC\n",
            "         ) AS artist_rnk\n",
            "  FROM genre_artist\n",
            "),\n",
            "ranks AS (\n",
            "  SELECT user_id, entity_id, entity_name, play_count,\n",
            "         DENSE_RANK() OVER (PARTITION BY user_id ORDER BY play_count DESC) AS rnk,\n",
            "         artist_id, artist_name, artist_plays, artist_rnk\n",
            "  FROM counts\n",
            ")\n",
        ]
    )


def _social_sql(base: str, ranks: str, mode: Mode) -> str:
    """One statement returning the ranked entities and each user's play total.

    `base` is materialized and read twice here, so the filtered plays are
    scanned once per call. Rows with a NULL `entity_id` are the per-user
    totals (`play_count` holds the total); the artist columns are NULL
    outside genre mode.
    """
    artist_cols = (
        "artist_id, artist_name, artist_plays, artist_rnk"
        if mode == "genres"
        else "NULL AS artist_id, NULL AS artist_name, NULL AS artist_plays, NULL AS artist_rnk"
    )
    return (
        base
        + ranks
        + f"SELECT user_id, entity_id, entity_name, play_count, rnk, {artist_cols} FROM ranks\n"
        + "UNION ALL\n"
        + "SELECT user_id, NULL, NULL, COUNT(*), NULL, NULL, NULL, NULL, NULL\n"
        + "FROM base GROUP BY user_id;"
    )


def _user_labels(con: Any, users: list[str]) -> dict[str, str]:
    """Display name per user id, falling back to the id itself."""
    labels = {str(u): str(u) for u in users}
    # A reduced schema (tests, a bare connection) may have no dim_users.
    if not column_exists(con, "dim_users", "display_name"):
        return labels
    rows = con.execute(
        "SELECT user_id, COALESCE(display_name, user_id) FROM dim_users "
        f"WHERE user_id IN ({', '.join('?' for _ in users)})",
        [str(u) for u in users],
    ).fetchall()
    labels.update({str(user_id): str(label) for user_id, label in rows})
    return labels


def _region_key(required: tuple[str, ...]) -> str:
    """ "U_only" for one user, the ids joined by "_" for an intersection."""
    return f"{required[0]}_only" if len(required) == 1 else "_".join(required)


def _top_artists_for_genre(
    genre_artists: dict[tuple[str, str], dict[str, _GenreArtist]],
    genre_id: str,
    required: tuple[str, ...],
    top_n: int = 2,
) -> list[str]:
    """The artists that best represent a genre for the region's users.

    For one user, their most-played artists in the genre. For several, the
    artists every one of them played, by mean per-user rank; when they share
    none, the most-played artists across them.
    """
    per_user = [genre_artists.get((u, genre_id), {}) for u in required]
    if len(per_user) == 1:
        ranked = sorted(per_user[0].values(), key=lambda a: (a.rnk, a.name))
        return [a.name for a in ranked[:top_n]]
    common = set.intersection(*(set(artists) for artists in per_user))
    if common:
        by_rank = sorted(
            (sum(artists[aid].rnk for artists in per_user) / len(per_user), per_user[0][aid].name)
            for aid in common
        )
        return [name for _, name in by_rank[:top_n]]
    plays: dict[str, int] = {}
    names: dict[str, str] = {}
    for artists in per_user:
        for aid, artist in artists.items():
            plays[aid] = plays.get(aid, 0) + artist.plays
            names[aid] = artist.name
    by_plays = sorted(plays, key=lambda aid: (-plays[aid], names[aid]))
    return [names[aid] for aid in by_plays[:top_n]]


def compute_social_regions(
    *,
    con: Any,
    users: list[str],
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
    mode: Mode = "tracks",
    exclude_december: bool = True,
    remove_incognito: bool = True,
    excluded_tracks: Iterable[str] | None = None,
    excluded_artists: Iterable[str] | None = None,
    excluded_albums: Iterable[str] | None = None,
    excluded_genres: Iterable[str] | None = None,
    hide_parent_genres: bool = False,
    limit_per_region: int = 10,
) -> dict:
    """Compute Venn regions for 2-3 users with per-user ranks and joint ranks.

    The regions partition the entities any selected user played: an entity is
    in exactly one region, the one naming precisely the users who played it.
    `regions[key]` lists that region's best-ranked members and `totals[key]`
    is its full size, so the two always describe the same set.

    Region keys use the user ids in the order given. For 2 users: "U1_U2",
    "U1_only", "U2_only". For 3 users: "U1_U2_U3", "U1_U2", "U1_U3", "U2_U3",
    "U1_only", "U2_only", "U3_only".

    Args:
        con: DuckDB connection.
        users: Two or three distinct user ids.
        start: Inclusive lower date bound, or None.
        end: Inclusive upper date bound, or None.
        mode: Which entity to compare: tracks, artists or genres.
        exclude_december: Drop December plays.
        remove_incognito: Drop private-session plays.
        excluded_tracks: Track names to drop.
        excluded_artists: Primary-artist names to drop.
        excluded_albums: Album names to drop.
        excluded_genres: Genre names to drop.
        hide_parent_genres: In genre mode, leave out level-0 genres.
        limit_per_region: Most items listed per region (also bounded by
            `CONSIDER_LIMITS[mode]`). Does not affect `totals`.

    Returns:
        A dict with `users`, `mode`, `regions` (region key -> list of item
        dicts shaped like `RegionItem`, ordered by joint rank then name),
        `totals` (region key -> uncapped region size), `user_counts` (user id
        -> filtered plays, 0 for a user with none) and `user_labels`. When no
        selected user has any ranked entity, `regions` and `totals` are empty.

    Raises:
        ValueError: If `users` is not 2 or 3 distinct ids.
    """
    if not users or len(users) < 2 or len(users) > 3:
        raise ValueError("users must contain 2 or 3 user ids")
    if len(users) != len(set(users)):
        raise ValueError("users must contain 2 or 3 unique user ids")

    play_filter = build_play_filter(
        con,
        user_ids=users,
        start_date=start,
        end_date=end,
        exclude_december=exclude_december,
        remove_incognito=remove_incognito,
        excluded_tracks=list(excluded_tracks or []),
        excluded_artists=list(excluded_artists or []),
        excluded_albums=list(excluded_albums or []),
        excluded_genres=list(excluded_genres or []),
        join_albums=False,
    )
    ranks = _ranks_sql(
        mode,
        hide_parent_genres=hide_parent_genres,
        has_isrc=column_exists(con, "dim_tracks", "track_isrc"),
        has_genre_active=mode == "genres" and column_exists(con, "dim_genres", "active"),
        has_genre_level=mode == "genres" and column_exists(con, "dim_genres", "level"),
    )
    rows = con.execute(
        _social_sql(_base_plays_sql(play_filter), ranks, mode), play_filter.params
    ).fetchall()

    # Index the rows once. Everything below is dict and set lookups, so the
    # cost is linear in the rows rather than (items listed) x (rows).
    user_ids = [str(u) for u in users]
    # Seeded with 0 so a user with no plays in range is reported, not absent.
    user_counts: dict[str, int] = dict.fromkeys(user_ids, 0)
    # user -> entity -> (rank, plays)
    per_user: dict[str, dict[str, tuple[int, int]]] = {u: {} for u in user_ids}
    # entity -> title -> plays under that title, across users
    name_plays: dict[str, dict[str, int]] = {}
    # (user, genre) -> artist -> that artist's standing in the genre
    genre_artists: dict[tuple[str, str], dict[str, _GenreArtist]] = {}
    for (
        user_id,
        entity_id,
        entity_name,
        play_count,
        rnk,
        artist_id,
        artist_name,
        artist_plays,
        artist_rnk,
    ) in rows:
        user = str(user_id)
        if entity_id is None:
            user_counts[user] = int(play_count)
            continue
        entity = str(entity_id)
        if entity not in per_user[user]:
            per_user[user][entity] = (int(rnk), int(play_count))
            titles = name_plays.setdefault(entity, {})
            title = "" if entity_name is None else str(entity_name)
            titles[title] = titles.get(title, 0) + int(play_count)
        if artist_id is not None:
            genre_artists.setdefault((user, entity), {})[str(artist_id)] = _GenreArtist(
                name=str(artist_name), plays=int(artist_plays), rnk=int(artist_rnk)
            )

    user_labels = _user_labels(con, users)
    if not name_plays:
        return {
            "users": users,
            "mode": mode,
            "regions": {},
            "totals": {},
            "user_counts": user_counts,
            "user_labels": user_labels,
        }

    # One display name per entity across all users. The name is chosen per
    # user in SQL, so two users who played one recording under different
    # titles (the single and the remastered album cut share an ISRC) carry
    # different names for the same entity. The most-played title wins, ties
    # broken alphabetically.
    names = {
        entity: min(titles, key=lambda title: (-titles[title], title))
        for entity, titles in name_plays.items()
    }
    entity_sets = {u: set(per_user[u]) for u in user_ids}
    # CONSIDER_LIMITS bounds the list length only. It used to decide which
    # shared items were removed from the "only" regions too, which is how a
    # shared item ranked past the limit ended up listed as exclusive.
    shown = max(0, min(int(limit_per_region), CONSIDER_LIMITS[mode]))

    regions: dict[str, list[dict]] = {}
    # Totals are the true Venn region sizes and are deliberately NOT capped:
    # the cap governs how many items are listed, not how many exist.
    totals: dict[str, int] = {}
    # Most specific region first: the full intersection, then pairs, then
    # each user alone. Every region is the strict one -- played by all of
    # `required` and by none of the others -- so the regions are disjoint and
    # each list is drawn from exactly the set its total counts.
    for size in range(len(user_ids), 0, -1):
        for required in itertools.combinations(user_ids, size):
            members = set.intersection(*(entity_sets[u] for u in required)).difference(
                *(entity_sets[u] for u in user_ids if u not in required)
            )
            key = _region_key(required)
            totals[key] = len(members)
            # Rank every member (cheap), but build items only for those shown.
            best = heapq.nsmallest(
                shown,
                (
                    (sum(per_user[u][entity][0] for u in required) / size, names[entity], entity)
                    for entity in members
                ),
            )
            regions[key] = [
                asdict(
                    RegionItem(
                        id=entity,
                        name=name,
                        joint_rank=float(joint_rank),
                        ranks={u: per_user[u][entity][0] for u in required},
                        counts={u: per_user[u][entity][1] for u in required},
                        top_artists=(
                            _top_artists_for_genre(genre_artists, entity, required)
                            if mode == "genres"
                            else None
                        ),
                    )
                )
                for joint_rank, name, entity in best
            ]

    return {
        "users": users,
        "mode": mode,
        "regions": regions,
        "totals": totals,
        "user_counts": user_counts,
        "user_labels": user_labels,
    }
