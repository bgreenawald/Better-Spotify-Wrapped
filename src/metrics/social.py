from __future__ import annotations

import contextlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from src.metrics.utils import column_exists, inclusive_end_bound, local_ts_sql

Mode = Literal["tracks", "artists", "genres"]

# How many ranked items are considered per region when building disjoint
# selections. These govern which items are excluded from less-specific regions.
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


def _register_list_param(con, name: str, values: Iterable[str] | None) -> str:
    """Register a small list as a temp relation and return its table name."""
    if not values:
        return ""
    df = pd.DataFrame({"val": list(values)})
    relname = f"tmp_{name}"
    with contextlib.suppress(Exception):
        con.unregister(relname)
    con.register(relname, df)
    return relname


def _base_plays_sql(
    *,
    users_rel: str,
    exclude_december: bool,
    remove_incognito: bool,
    rel_tracks: str,
    rel_artists: str,
    rel_albums: str,
    rel_genres: str,
    has_genre_hierarchy: bool,
    date_clause: str = "",
) -> str:
    """Build the base plays CTE.

    Args:
        users_rel: Temp relation holding the user ids.
        exclude_december: Drop December plays.
        remove_incognito: Drop private-session plays.
        rel_tracks: Temp relation of excluded track names, or "".
        rel_artists: Temp relation of excluded artist names, or "".
        rel_albums: Temp relation of excluded album names, or "".
        rel_genres: Temp relation of excluded genre names, or "".
        has_genre_hierarchy: Whether genre_hierarchy is available.
        date_clause: Extra predicates, each already prefixed with " AND ",
            holding one positional parameter per placeholder. Passed in rather
            than string-replaced into the finished SQL: the caller used to do
            .replace("WHERE ", ..., 1), which worked only because this function
            happened to emit exactly one WHERE first, and any refactor would
            have silently dropped the date filter and misaligned the params.

    Returns:
        The "WITH base AS (...)" prefix.
    """
    # Build optional WHERE fragments
    filters = [
        f"p.user_id IN (SELECT val FROM {users_rel})",
        "COALESCE(p.skipped, FALSE) = FALSE",
        "COALESCE(p.duration_ms, 0) > 0",
        "COALESCE(p.reason_start, 'unknown') <> 'unknown'",
        "COALESCE(p.reason_end, 'unknown') <> 'unknown'",
    ]
    if exclude_december:
        filters.append(f"EXTRACT(MONTH FROM {local_ts_sql('p.played_at')}) <> 12")
    if remove_incognito:
        filters.append("COALESCE(p.incognito_mode, FALSE) = FALSE")

    extra_exclusions: list[str] = []
    if rel_tracks:
        extra_exclusions.append(
            f"LOWER(COALESCE(t.track_name, '')) NOT IN (SELECT LOWER(val) FROM {rel_tracks})"
        )
    if rel_artists:
        extra_exclusions.append(
            f"LOWER(COALESCE(ar.artist_name, '')) NOT IN (SELECT LOWER(val) FROM {rel_artists})"
        )
    if rel_albums:
        extra_exclusions.append(
            f"LOWER(COALESCE(al.album_name, '')) NOT IN (SELECT LOWER(val) FROM {rel_albums})"
        )
    # Genre exclusions (by name) via artist_genres + genre_hierarchy when present
    if rel_genres:
        genre_exclusion_sql = (
            "NOT EXISTS (\n"
            "  SELECT 1\n"
            "  FROM bridge_track_artists b\n"
            "  JOIN artist_genres ag ON ag.artist_id = b.artist_id\n"
            "  JOIN dim_genres g ON g.genre_id = ag.genre_id\n"
            "  WHERE b.role = 'primary' AND b.track_id = p.track_id\n"
            f"    AND lower(g.name) IN (SELECT lower(val) FROM {rel_genres})\n"
            ")"
        )
        if has_genre_hierarchy:
            genre_exclusion_sql = (
                "NOT EXISTS (\n"
                "  SELECT 1\n"
                "  FROM bridge_track_artists b\n"
                "  JOIN artist_genres ag ON ag.artist_id = b.artist_id\n"
                "  JOIN dim_genres g ON g.genre_id = ag.genre_id\n"
                "  LEFT JOIN genre_hierarchy gh ON gh.child_genre_id = g.genre_id\n"
                "  LEFT JOIN dim_genres pg ON pg.genre_id = gh.parent_genre_id\n"
                "  WHERE b.role = 'primary' AND b.track_id = p.track_id\n"
                f"    AND (lower(g.name) IN (SELECT lower(val) FROM {rel_genres})\n"
                f"         OR lower(COALESCE(pg.name, '')) IN (SELECT lower(val) FROM {rel_genres}))\n"
                ")"
            )
        extra_exclusions.append(genre_exclusion_sql)

    where_clause = " AND\n          ".join(filters + extra_exclusions)

    # Build JOINs, including albums only if album exclusions are provided
    joins = [
        "LEFT JOIN dim_tracks t ON t.track_id = p.track_id",
        # One row per track; see the note in preprocessing.get_filtered_plays.
        "LEFT JOIN v_primary_artist_per_track b ON b.track_id = p.track_id",
        "LEFT JOIN dim_artists ar ON ar.artist_id = b.artist_id",
    ]
    if rel_albums:
        joins.append("LEFT JOIN dim_albums al ON al.album_id = t.album_id")

    joins_sql = "\n        ".join(joins)

    return (
        "WITH base AS (\n"
        "  SELECT p.user_id, p.track_id, p.played_at\n"
        "  FROM fact_plays p\n"
        f"  {joins_sql}\n"
        f"  WHERE {where_clause}{date_clause}\n"
        ")\n"
    )


def _ranks_sql(mode: Mode, *, hide_parent_genres: bool = False, has_isrc: bool = False) -> str:
    """Return the CTEs for per-user counts and ranks, prefixed with a comma.

    Ranks are dense and share a value on a genuine tie. This matters because
    `joint_rank` is the mean of a region's per-user ranks: while the window
    carried an alphabetical tiebreaker, two entities on the same play count
    got different ranks, so the cross-user ordering followed the alphabet
    rather than listening. Display order still breaks ties by name, but that
    happens when sorting rows, not when assigning the rank.

    Must follow immediately after "WITH base AS (...)".
    """
    track_entity_id = (
        "COALESCE(NULLIF(TRIM(t.track_isrc), ''), t.track_id)" if has_isrc else "t.track_id"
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
                "         MODE(t.track_name) AS entity_name,\n",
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
    if mode == "artists":
        return "".join(
            [
                ",\n",
                "track_primary AS (\n",
                "  SELECT b.user_id, b.track_id, a.artist_id, ar.artist_name\n",
                "  FROM base b\n",
                "  JOIN bridge_track_artists a ON a.track_id = b.track_id AND a.role = 'primary'\n",
                "  JOIN dim_artists ar ON ar.artist_id = a.artist_id\n",
                "),\n",
                "counts AS (\n",
                "  SELECT user_id, artist_id AS entity_id, artist_name AS entity_name, COUNT(*) AS play_count\n",
                "  FROM track_primary\n",
                "  GROUP BY 1,2,3\n",
                "),\n",
                "ranks AS (\n",
                "  SELECT user_id, entity_id, entity_name, play_count,\n",
                "         DENSE_RANK() OVER (PARTITION BY user_id ORDER BY play_count DESC) AS rnk\n",
                "  FROM counts\n",
                ")\n",
            ]
        )
    # genres
    cond = " AND COALESCE(dg.level, 1) <> 0" if hide_parent_genres else ""
    return "".join(
        [
            ",\n",
            "track_primary AS (\n",
            "  SELECT b.user_id, b.track_id, a.artist_id\n",
            "  FROM base b\n",
            "  JOIN bridge_track_artists a ON a.track_id = b.track_id AND a.role = 'primary'\n",
            "),\n",
            "artist_genre AS (\n",
            "  SELECT tp.user_id, g.genre_id AS entity_id, dg.name AS entity_name\n",
            "  FROM track_primary tp\n",
            "  JOIN artist_genres g ON g.artist_id = tp.artist_id\n",
            "  JOIN dim_genres dg ON dg.genre_id = g.genre_id",
            cond,
            "\n",
            "),\n",
            "counts AS (\n",
            "  SELECT user_id, entity_id, entity_name, COUNT(*) AS play_count\n",
            "  FROM artist_genre\n",
            "  GROUP BY 1,2,3\n",
            "),\n",
            "ranks AS (\n",
            "  SELECT user_id, entity_id, entity_name, play_count,\n",
            "         DENSE_RANK() OVER (PARTITION BY user_id ORDER BY play_count DESC) AS rnk\n",
            "  FROM counts\n",
            ")\n",
        ]
    )


def _build_users_rel(con, users: Iterable[str]) -> str:
    df = pd.DataFrame({"val": list(users)})
    rel = "tmp_users"
    with contextlib.suppress(Exception):
        con.unregister(rel)
    con.register(rel, df)
    return rel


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
    """Compute Venn regions for 2–3 users with per-user ranks and joint ranks.

    Returns a dict with keys: users, mode, regions -> mapping of region_key to data.
    Region keys for 2 users: "U1_only", "U2_only", "U1_U2". For 3 users, adds
    "U1_only", "U2_only", "U3_only", "U1_U2", "U1_U3", "U2_U3", "U1_U2_U3".
    Keys include the actual user_id values in order.
    """
    if not users or len(users) < 2 or len(users) > 3:
        raise ValueError("users must contain 2 or 3 user ids")
    if len(users) != len(set(users)):
        raise ValueError("users must contain 2 or 3 unique user ids")

    # Prepare parameter relations
    users_rel = _build_users_rel(con, users)
    rel_tracks = _register_list_param(con, "excluded_tracks", excluded_tracks)
    rel_artists = _register_list_param(con, "excluded_artists", excluded_artists)
    rel_albums = _register_list_param(con, "excluded_albums", excluded_albums)
    rel_genres = _register_list_param(con, "excluded_genres", excluded_genres)

    # Resolve display names for selected users
    try:
        labels_sql = f"SELECT val as user_id, COALESCE(d.display_name, val) AS label FROM {users_rel} u LEFT JOIN dim_users d ON d.user_id = u.val"
        labels_df = con.execute(labels_sql).df()
        user_labels = {str(r.user_id): str(r.label) for r in labels_df.itertuples(index=False)}
    except Exception:
        user_labels = {str(u): str(u) for u in users}

    # Register date bounds if provided
    params: list[Any] = []
    date_clause = ""
    if start is not None:
        date_clause += f" AND {local_ts_sql('p.played_at')} >= ?"
        params.append(pd.to_datetime(start).to_pydatetime())
    if end is not None:
        date_clause += f" AND {local_ts_sql('p.played_at')} <= ?"
        params.append(inclusive_end_bound(end).to_pydatetime())

    has_genre_hierarchy = False
    if rel_genres:
        with contextlib.suppress(Exception):
            has_genre_hierarchy = (
                con.execute(
                    "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'genre_hierarchy'"
                ).fetchall()[0][0]
                > 0
            )

    base = _base_plays_sql(
        users_rel=users_rel,
        exclude_december=exclude_december,
        remove_incognito=remove_incognito,
        rel_tracks=rel_tracks,
        rel_artists=rel_artists,
        rel_albums=rel_albums,
        rel_genres=rel_genres,
        has_genre_hierarchy=has_genre_hierarchy,
        date_clause=date_clause,
    )

    ranks = _ranks_sql(
        mode,
        hide_parent_genres=hide_parent_genres,
        has_isrc=column_exists(con, "dim_tracks", "track_isrc"),
    )

    # Per-user play counts in the filtered base
    counts_sql = base + "SELECT user_id, COUNT(*) AS plays FROM base GROUP BY 1;"
    user_counts_df = con.execute(counts_sql, params).df()
    user_counts = {str(r.user_id): int(r.plays) for r in user_counts_df.itertuples(index=False)}

    sql = base + ranks + "SELECT user_id, entity_id, entity_name, play_count, rnk FROM ranks;"

    df = con.execute(sql, params).df()
    if df.empty:
        return {
            "users": users,
            "mode": mode,
            "regions": {},
            "totals": {},
            "user_counts": user_counts,
            "user_labels": user_labels,
        }

    # Build per-user rankings and sets
    per_user = {u: df[df.user_id == u].copy() for u in users}
    for u in users:
        per_user[u].sort_values(["rnk", "entity_name"], inplace=True)

    # Build per-user entity sets for strict Venn totals
    entity_sets: dict[str, set[str]] = {
        u: set(per_user[u]["entity_id"].astype(str).unique().tolist()) for u in users
    }

    # Helper to collect items for a set of users
    def _region_entities(required: tuple[str, ...], excluded: tuple[str, ...]) -> pd.DataFrame:
        req_sets = []
        for u in required:
            req_sets.append(set(per_user[u]["entity_id"].unique().tolist()))
        if not req_sets:
            return pd.DataFrame(columns=df.columns)
        entities = set.intersection(*req_sets)
        for u in excluded:
            entities -= set(per_user[u]["entity_id"].unique().tolist())
        if not entities:
            return pd.DataFrame(columns=df.columns)
        subset = df[df["entity_id"].isin(list(entities)) & df["user_id"].isin(list(required))]
        # Compute joint rank
        agg = (
            subset.groupby(["entity_id", "entity_name"], as_index=False)
            .agg(joint_rank=("rnk", "mean"))
            .sort_values(["joint_rank", "entity_name"])
        )
        return agg

    regions: dict[str, list[RegionItem]] = {}
    totals: dict[str, int] = {}

    # For genres, pre-compute per-user per-genre artist ranks to surface top artists per region
    genre_artist_ranks: pd.DataFrame | None = None
    if mode == "genres":
        gar_sql = (
            base
            + """
            ,
            track_primary AS (
              SELECT b.user_id, b.track_id, a.artist_id
              FROM base b
              JOIN bridge_track_artists a ON a.track_id = b.track_id AND a.role = 'primary'
            ),
            genre_artist AS (
              SELECT tp.user_id,
                     g.genre_id,
                     ar.artist_id,
                     ar.artist_name,
                     COUNT(*) AS play_count
              FROM track_primary tp
              JOIN artist_genres ag ON ag.artist_id = tp.artist_id
              JOIN dim_genres g ON g.genre_id = ag.genre_id
              JOIN dim_artists ar ON ar.artist_id = tp.artist_id
              GROUP BY 1,2,3,4
            ),
            ranked AS (
              SELECT user_id, genre_id, artist_id, artist_name, play_count,
                     DENSE_RANK() OVER (PARTITION BY user_id, genre_id ORDER BY play_count DESC) AS rnk
              FROM genre_artist
            )
            SELECT user_id, genre_id, artist_id, artist_name, play_count, rnk FROM ranked
            ;
            """
        )
        with contextlib.suppress(Exception):
            genre_artist_ranks = con.execute(gar_sql, params).df()

        def _top_artists_for_genre(
            genre_id: str, req_users: tuple[str, ...], top_n: int = 2
        ) -> list[str]:
            if genre_artist_ranks is None or genre_artist_ranks.empty:
                return []
            g = genre_artist_ranks
            sub = g[
                (g["genre_id"].astype(str) == str(genre_id)) & (g["user_id"].isin(list(req_users)))
            ].copy()
            if sub.empty:
                return []
            if len(req_users) == 1:
                u = req_users[0]
                subu = sub[sub["user_id"] == u].sort_values(["rnk", "artist_name"]).head(top_n)
                return subu["artist_name"].astype(str).tolist()
            # Multi-user: prefer artists present for all required users, sorted by average rank
            present_by_user = {
                u: set(sub[sub["user_id"] == u]["artist_id"].astype(str)) for u in req_users
            }
            common = set.intersection(*present_by_user.values()) if present_by_user else set()
            if common:
                cand = sub[sub["artist_id"].astype(str).isin(common)]
                avg_rank = (
                    cand.groupby(["artist_id", "artist_name"], as_index=False)["rnk"]
                    .mean()
                    .rename(columns={"rnk": "avg_rnk"})
                )
                nunique = cand.groupby(["artist_id"]).agg(n=("user_id", "nunique")).reset_index()
                avg_rank = avg_rank.merge(nunique, on="artist_id")
                avg_rank = avg_rank[avg_rank["n"] == len(req_users)]
                out = avg_rank.sort_values(["avg_rnk", "artist_name"]).head(top_n)
                return out["artist_name"].astype(str).tolist()
            # Fallback: top by total plays across required users within the genre
            plays = sub.groupby(["artist_id", "artist_name"], as_index=False)["play_count"].sum()
            out = plays.sort_values(["play_count", "artist_name"], ascending=[False, True]).head(
                top_n
            )
            return out["artist_name"].astype(str).tolist()

    # Build region keys using actual user ids for clarity
    consider_k_mode = CONSIDER_LIMITS[mode]
    if len(users) == 2:
        u1, u2 = users
        # Strict Venn totals using sets
        s1, s2 = entity_sets[u1], entity_sets[u2]
        totals[f"{u1}_{u2}"] = len(s1 & s2)
        totals[f"{u1}_only"] = len(s1 - s2)
        totals[f"{u2}_only"] = len(s2 - s1)

        # Intersection: take top-K considered for exclusion/region population
        inter = _region_entities((u1, u2), ())
        inter_considered = inter.head(consider_k_mode)
        selected_intersection_ids = set(inter_considered["entity_id"].astype(str))
        items: list[RegionItem] = []
        for row in inter_considered.itertuples(index=False):
            eid = str(row.entity_id)
            nm = str(row.entity_name)
            # gather counts/ranks per user
            ranks_counts: dict[str, tuple[int, int]] = {}
            for u in (u1, u2):
                r = per_user[u]
                rr = r[r.entity_id == row.entity_id].sort_values(["rnk", "entity_name"]).iloc[0]
                ranks_counts[u] = (int(rr.rnk), int(rr.play_count))
            top_art = None
            if mode == "genres":
                with contextlib.suppress(Exception):
                    top_art = _top_artists_for_genre(eid, (u1, u2))
            items.append(
                RegionItem(
                    id=eid,
                    name=nm,
                    joint_rank=float(row.joint_rank),
                    ranks={k: v[0] for k, v in ranks_counts.items()},
                    counts={k: v[1] for k, v in ranks_counts.items()},
                    top_artists=top_art,
                )
            )
        regions[f"{u1}_{u2}"] = [item.__dict__ for item in items]

        # Non-intersections: per-user ranks excluding only the considered intersection picks
        for u in (u1, u2):
            ru = per_user[u]
            ru_exclusive = ru[~ru.entity_id.astype(str).isin(selected_intersection_ids)]
            ru_sorted = ru_exclusive.sort_values(["rnk", "entity_name"]).head(limit_per_region)
            u_items: list[RegionItem] = []
            for rr in ru_sorted.itertuples(index=False):
                u_items.append(
                    RegionItem(
                        id=str(rr.entity_id),
                        name=str(rr.entity_name),
                        joint_rank=float(rr.rnk),
                        ranks={u: int(rr.rnk)},
                        counts={u: int(rr.play_count)},
                        top_artists=(
                            _top_artists_for_genre(str(rr.entity_id), (u,))
                            if mode == "genres"
                            else None
                        ),
                    )
                )
            regions[f"{u}_only"] = [ri.__dict__ for ri in u_items]
    else:
        u1, u2, u3 = users
        # Strict Venn totals using sets
        s1, s2, s3 = entity_sets[u1], entity_sets[u2], entity_sets[u3]
        totals[f"{u1}_{u2}_{u3}"] = len(s1 & s2 & s3)
        totals[f"{u1}_{u2}"] = len((s1 & s2) - s3)
        totals[f"{u1}_{u3}"] = len((s1 & s3) - s2)
        totals[f"{u2}_{u3}"] = len((s2 & s3) - s1)
        totals[f"{u1}_only"] = len(s1 - s2 - s3)
        totals[f"{u2}_only"] = len(s2 - s1 - s3)
        totals[f"{u3}_only"] = len(s3 - s1 - s2)

        # 3-way intersection: take top-K considered for exclusion/region population
        inter3 = _region_entities((u1, u2, u3), ())
        inter3_considered = inter3.head(consider_k_mode)
        selected_3way_ids = set(inter3_considered["entity_id"].astype(str))
        items3 = []
        for row in inter3_considered.itertuples(index=False):
            ranks_counts: dict[str, tuple[int, int]] = {}
            for u in (u1, u2, u3):
                r = per_user[u]
                rr = r[r.entity_id == row.entity_id].sort_values(["rnk", "entity_name"]).iloc[0]
                ranks_counts[u] = (int(rr.rnk), int(rr.play_count))
            items3.append(
                RegionItem(
                    id=str(row.entity_id),
                    name=str(row.entity_name),
                    joint_rank=float(row.joint_rank),
                    ranks={k: v[0] for k, v in ranks_counts.items()},
                    counts={k: v[1] for k, v in ranks_counts.items()},
                    top_artists=(
                        _top_artists_for_genre(str(row.entity_id), (u1, u2, u3))
                        if mode == "genres"
                        else None
                    ),
                ).__dict__
            )
        regions[f"{u1}_{u2}_{u3}"] = items3

        # Exactly-two intersections
        pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
            ((u1, u2), (u3,)),
            ((u1, u3), (u2,)),
            ((u2, u3), (u1,)),
        ]
        # Track which entity_ids have been selected (considered) for each user via pair/3-way
        selected_pair_ids_by_user: dict[str, set[str]] = {u1: set(), u2: set(), u3: set()}
        for req, exc in pairs:
            dfp = _region_entities(req, exc)
            # Consider top-K for this pair (exact intersection), independent of 3-way list
            dfp_considered = dfp.head(consider_k_mode)
            items_pair = []
            for row in dfp_considered.itertuples(index=False):
                ranks_counts: dict[str, tuple[int, int]] = {}
                for u in req:
                    r = per_user[u]
                    rr = r[r.entity_id == row.entity_id].sort_values(["rnk", "entity_name"]).iloc[0]
                    ranks_counts[u] = (int(rr.rnk), int(rr.play_count))
                items_pair.append(
                    RegionItem(
                        id=str(row.entity_id),
                        name=str(row.entity_name),
                        joint_rank=float(row.joint_rank),
                        ranks={k: v[0] for k, v in ranks_counts.items()},
                        counts={k: v[1] for k, v in ranks_counts.items()},
                        top_artists=(
                            _top_artists_for_genre(str(row.entity_id), tuple(req))
                            if mode == "genres"
                            else None
                        ),
                    ).__dict__
                )
                # Record selections for users in this pair
                for u in req:
                    selected_pair_ids_by_user[u].add(str(row.entity_id))
            regions["_".join(req)] = items_pair

        # Non-intersections per user: ranks excluding any entity selected
        # in the 3-way intersection or in any pair (considered lists) that includes the user.
        for u in (u1, u2, u3):
            ru = per_user[u]
            to_exclude = set(selected_3way_ids) | selected_pair_ids_by_user[u]
            ru_excl = ru[~ru["entity_id"].astype(str).isin(to_exclude)]
            ru_sorted = ru_excl.sort_values(["rnk", "entity_name"]).head(limit_per_region)
            u_items: list[RegionItem] = []
            for rr in ru_sorted.itertuples(index=False):
                u_items.append(
                    RegionItem(
                        id=str(rr.entity_id),
                        name=str(rr.entity_name),
                        joint_rank=float(rr.rnk),
                        ranks={u: int(rr.rnk)},
                        counts={u: int(rr.play_count)},
                        top_artists=(
                            _top_artists_for_genre(str(rr.entity_id), (u,))
                            if mode == "genres"
                            else None
                        ),
                    )
                )
            regions[f"{u}_only"] = [ri.__dict__ for ri in u_items]

    # Ensure each region list contains at most limit_per_region items for display
    for k, v in list(regions.items()):
        if isinstance(v, list) and len(v) > limit_per_region:
            regions[k] = v[:limit_per_region]

    # Totals are the true Venn region sizes and are deliberately NOT capped.
    # They were previously clamped to CONSIDER_LIMITS, so a pair sharing 6,781
    # recordings displayed 250 -- the cap governs how many items are ranked and
    # listed, which is a display concern, not how many exist.
    totals = {k: int(v) for k, v in totals.items()}

    return {
        "users": users,
        "mode": mode,
        "regions": regions,
        "totals": totals,
        "user_counts": user_counts,
        "user_labels": user_labels,
    }
