"""Load the genre taxonomy into `dim_genres`, `map_genre` and `genre_hierarchy`.

The taxonomy file (`genre_taxonomy_results.json`, produced by
`llm/get_subgenre_taxonomy.py`) maps every Spotify genre tag to the parent
genres it belongs to. The file is the single source of truth: loading it
*synchronizes* the three tables, so a tag whose parents changed is re-pointed
and a genre that left the file is deactivated, rather than only ever adding
rows. Run via `slopify load-genre-taxonomy`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)

# The level-0 taxonomy. This is the one definition: the LLM script that
# generates the taxonomy file imports it, so the classifier can never again
# hand out a parent ("hip hop") that the loader then drops into "other".
PARENT_GENRES: list[str] = [
    "blues",
    "children's music",
    "classical",
    "comedy",
    "country",
    "edm",
    "electronica",
    "folk",
    "funk",
    "gospel",
    "hip hop",
    "jazz",
    "metal",
    "new age",
    "opera",
    "pop",
    "r&b",
    "rap",
    "reggae",
    "rock",
    "soul",
    "soundtrack",
    "world",
]

# Catch-all parent for tags whose listed parents are all unknown (or absent).
OTHER = "other"


def _slugify(name: str) -> str:
    """Create a slug by replacing spaces with underscores only.

    Punctuation is kept as-is; `link-artist-genres` relies on this exact rule
    to find a genre from a raw tag.
    """
    return name.replace(" ", "_")


def _display_name(name: str) -> str:
    """Capitalize genre for display in `dim_genres.name`.

    Use simple sentence-style capitalization to avoid odd Title-Case like "Children'S".
    """
    s = name.strip()
    return s[:1].upper() + s[1:] if s else s


def _load_mapping_file(path: Path) -> dict[str, list[str]]:
    """Read the taxonomy JSON as `{tag: [parents]}`, lowercased and stripped.

    Blank tags are skipped (a blank `dim_genres` row is unreachable and its
    slug collides with nothing useful). Tags that differ only by case or
    surrounding whitespace are merged, keeping every parent.

    Raises:
        ValueError: If the file is not a JSON object.
        TypeError: If a value is neither a list, a string nor null.
    """
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object mapping child -> [parents], got {type(data).__name__}"
        )
    norm: dict[str, list[str]] = {}
    blank = 0
    for child, parents in data.items():
        c = str(child).strip().lower()
        if not c:
            blank += 1
            continue
        if parents is None:
            parents_list: list[object] = []
        elif isinstance(parents, str):
            parents_list = [parents]
        elif isinstance(parents, list):
            parents_list = parents
        else:
            raise TypeError(
                f"Invalid parents type for '{child}': "
                f"{type(parents).__name__} (expected list or str)"
            )
        merged = norm.setdefault(c, [])
        for p in parents_list:
            p_lc = str(p).strip().lower() if p is not None else ""
            if p_lc and p_lc not in merged:
                merged.append(p_lc)
    if blank:
        logger.warning("Skipped %d blank genre tag(s) in %s", blank, path)
    return norm


@dataclass
class _Plan:
    """What the three tables should contain for one taxonomy.

    Attributes:
        genres: slug -> (display name, level) for every genre.
        tag_parent: raw tag -> slug of the level-0 genre `map_genre` points at.
        edges: (parent slug, child slug) pairs for `genre_hierarchy`.
    """

    genres: dict[str, tuple[str, int]] = field(default_factory=dict)
    tag_parent: dict[str, str] = field(default_factory=dict)
    edges: set[tuple[str, str]] = field(default_factory=set)


def _plan_taxonomy(
    child_to_parents: dict[str, list[str]], parents_lc: list[str], *, multi_parent: bool
) -> _Plan:
    """Turn the tag -> parents mapping into the desired table contents.

    Rules:
    - A tag that is itself a parent (by name or by slug) maps to that parent
      and gets no level-1 row.
    - Otherwise the tag becomes a level-1 genre. `map_genre` points it at its
      first valid parent in `parents_lc` order, or "other" when it has none.
    - `genre_hierarchy` gets an edge from every valid parent (or only the
      first when `multi_parent` is False).
    - Tags whose slugs collide ("lo fi" / "lo_fi") share one level-1 genre
      instead of violating `UNIQUE(slug)`; their parents are combined.
    """
    plan = _Plan()
    roots = [*parents_lc, OTHER] if OTHER not in parents_lc else list(parents_lc)
    root_slug = {p: _slugify(p) for p in roots}
    slug_root = {s: p for p, s in root_slug.items()}
    for p in roots:
        plan.genres[root_slug[p]] = (_display_name(p), 0)
        plan.tag_parent[p] = root_slug[p]

    merged_slugs: dict[str, list[str]] = {}
    for tag in sorted(child_to_parents):
        slug = _slugify(tag)
        if slug in slug_root:
            plan.tag_parent[tag] = slug
            continue
        listed = set(child_to_parents[tag])
        valid = [p for p in parents_lc if p in listed] or [OTHER]
        plan.tag_parent[tag] = root_slug[valid[0]]
        if slug in plan.genres:
            merged_slugs.setdefault(slug, []).append(tag)
        else:
            plan.genres[slug] = (_display_name(tag), 1)
        for p in valid if multi_parent else valid[:1]:
            plan.edges.add((root_slug[p], slug))

    for slug, tags in merged_slugs.items():
        logger.warning(
            "Genre tags %s share the slug %r with %r; loaded as one genre",
            tags,
            slug,
            plan.genres[slug][0],
        )
    # A merged genre may have picked up "other" from one tag and a real parent
    # from another; the real parent wins.
    for slug in merged_slugs:
        real = {(p, c) for (p, c) in plan.edges if c == slug and p != root_slug[OTHER]}
        if real:
            plan.edges.discard((root_slug[OTHER], slug))
    return plan


def _count(conn: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> int:
    return int(conn.execute(sql, params or []).fetchall()[0][0])


def load_genre_taxonomy(
    *,
    db_path: str | Path,
    mapping_file: str | Path,
    parents: list[str] | None = None,
    source: str = "spotify",
    multi_parent: bool = True,
) -> dict[str, int]:
    """Synchronize `dim_genres`, `map_genre` and `genre_hierarchy` with a taxonomy file.

    Safe to re-run: a second load of the same file changes nothing. After the
    file changes, tags are re-pointed, hierarchy links that no longer hold are
    removed, and genres that left the file are set `active = FALSE` (they are
    not deleted, because `artist_genres` may still reference them).

    Args:
        db_path: DuckDB database with the schema from DDL.sql applied.
        mapping_file: JSON object mapping each genre tag to its parent genres.
        parents: Level-0 genres. Defaults to `PARENT_GENRES`.
        source: `map_genre.source` these tags belong to.
        multi_parent: Link a subgenre under every parent the file lists for
            it. False keeps only the first, in `parents` order.

    Returns:
        Row counts: `inserted_dim_genres` (new level-0 rows),
        `inserted_subgenres_level1`, `updated_genres`, `deactivated_genres`,
        `inserted_map_genre`, `updated_map_genre`, `deleted_map_genre`,
        `inserted_genre_hierarchy`, `deleted_genre_hierarchy`.

    Raises:
        FileNotFoundError: If `mapping_file` does not exist.
        ValueError: If no parent genre is given or the file is not an object.
    """
    mapping_path = Path(mapping_file)
    if not mapping_path.exists():
        raise FileNotFoundError(f"Mapping file not found: {mapping_path}")

    if parents is None:
        parents = PARENT_GENRES
    parents_lc = list(dict.fromkeys(p.strip().lower() for p in parents if p and p.strip()))
    if not parents_lc:
        raise ValueError("At least one parent genre must be provided")

    plan = _plan_taxonomy(_load_mapping_file(mapping_path), parents_lc, multi_parent=multi_parent)

    genres_df = pd.DataFrame(
        [(slug, name, level) for slug, (name, level) in plan.genres.items()],
        columns=["slug", "name", "level"],
    )
    tags_df = pd.DataFrame(list(plan.tag_parent.items()), columns=["tag_raw", "slug"])
    edges_df = pd.DataFrame(sorted(plan.edges), columns=["parent_slug", "child_slug"])

    conn = duckdb.connect(str(db_path))
    try:
        conn.register("tx_genres", genres_df)
        conn.register("tx_tags", tags_df)
        conn.register("tx_edges", edges_df)
        conn.execute("BEGIN TRANSACTION")

        # --- dim_genres -------------------------------------------------
        new_by_level = dict(
            conn.execute(
                """
                SELECT g.level, COUNT(*)
                FROM tx_genres g ANTI JOIN dim_genres d ON d.slug = g.slug
                GROUP BY g.level
                """
            ).fetchall()
        )
        changed = (
            "(d.name IS DISTINCT FROM g.name OR d.level IS DISTINCT FROM g.level"
            " OR NOT COALESCE(d.active, TRUE))"
        )
        updated_genres = _count(
            conn,
            f"SELECT COUNT(*) FROM dim_genres d JOIN tx_genres g ON g.slug = d.slug WHERE {changed}",
        )
        if updated_genres:
            conn.execute(
                f"""
                UPDATE dim_genres AS d
                SET name = g.name, level = g.level, active = TRUE
                FROM tx_genres g
                WHERE g.slug = d.slug AND {changed}
                """
            )
        stale = "slug NOT IN (SELECT slug FROM tx_genres) AND COALESCE(active, TRUE)"
        deactivated = _count(conn, f"SELECT COUNT(*) FROM dim_genres WHERE {stale}")
        if deactivated:
            conn.execute(f"UPDATE dim_genres SET active = FALSE WHERE {stale}")
        conn.execute(
            """
            INSERT INTO dim_genres (slug, name, level, active)
            SELECT g.slug, g.name, g.level, TRUE
            FROM tx_genres g ANTI JOIN dim_genres d ON d.slug = g.slug
            ORDER BY g.level, g.slug
            """
        )

        # --- map_genre --------------------------------------------------
        conn.execute(
            """
            CREATE OR REPLACE TEMP TABLE tx_map AS
            SELECT t.tag_raw, d.genre_id
            FROM tx_tags t JOIN dim_genres d ON d.slug = t.slug
            """
        )
        stale_map = "source = ? AND tag_raw NOT IN (SELECT tag_raw FROM tx_map)"
        deleted_map = _count(conn, f"SELECT COUNT(*) FROM map_genre WHERE {stale_map}", [source])
        if deleted_map:
            conn.execute(f"DELETE FROM map_genre WHERE {stale_map}", [source])
        updated_map = _count(
            conn,
            """
            SELECT COUNT(*) FROM map_genre m JOIN tx_map t ON t.tag_raw = m.tag_raw
            WHERE m.source = ? AND m.genre_id <> t.genre_id
            """,
            [source],
        )
        if updated_map:
            conn.execute(
                """
                UPDATE map_genre AS m
                SET genre_id = t.genre_id, confidence = 1.0
                FROM tx_map t
                WHERE m.source = ? AND t.tag_raw = m.tag_raw AND m.genre_id <> t.genre_id
                """,
                [source],
            )
        missing_map = """
            FROM tx_map t
            ANTI JOIN (SELECT tag_raw FROM map_genre WHERE source = ?) m ON m.tag_raw = t.tag_raw
        """
        inserted_map = _count(conn, f"SELECT COUNT(*) {missing_map}", [source])
        conn.execute(
            "INSERT INTO map_genre (source, tag_raw, genre_id, confidence) "
            f"SELECT ?, t.tag_raw, t.genre_id, 1.0 {missing_map}",
            [source, source],
        )

        # --- genre_hierarchy --------------------------------------------
        conn.execute(
            """
            CREATE OR REPLACE TEMP TABLE tx_hier AS
            SELECT p.genre_id AS parent_genre_id, c.genre_id AS child_genre_id
            FROM tx_edges e
            JOIN dim_genres p ON p.slug = e.parent_slug
            JOIN dim_genres c ON c.slug = e.child_slug
            """
        )
        stale_hier = (
            "(parent_genre_id, child_genre_id) NOT IN "
            "(SELECT (parent_genre_id, child_genre_id) FROM tx_hier)"
        )
        deleted_hier = _count(conn, f"SELECT COUNT(*) FROM genre_hierarchy WHERE {stale_hier}")
        if deleted_hier:
            conn.execute(f"DELETE FROM genre_hierarchy WHERE {stale_hier}")
        missing_hier = """
            FROM tx_hier h
            ANTI JOIN genre_hierarchy g
              ON g.parent_genre_id = h.parent_genre_id AND g.child_genre_id = h.child_genre_id
        """
        inserted_hier = _count(conn, f"SELECT COUNT(*) {missing_hier}")
        conn.execute(
            "INSERT INTO genre_hierarchy (parent_genre_id, child_genre_id) "
            f"SELECT h.parent_genre_id, h.child_genre_id {missing_hier}"
        )

        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

    return {
        "inserted_dim_genres": int(new_by_level.get(0, 0)),
        "inserted_subgenres_level1": int(new_by_level.get(1, 0)),
        "updated_genres": updated_genres,
        "deactivated_genres": deactivated,
        "inserted_map_genre": inserted_map,
        "updated_map_genre": updated_map,
        "deleted_map_genre": deleted_map,
        "inserted_genre_hierarchy": inserted_hier,
        "deleted_genre_hierarchy": deleted_hier,
    }


__all__ = ["OTHER", "PARENT_GENRES", "load_genre_taxonomy"]
