"""Tests for `src.load_genre_taxonomy`: parents, reload, collisions, counts."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from src.load_genre_taxonomy import PARENT_GENRES, load_genre_taxonomy

ROOT = Path(__file__).resolve().parents[1]
DDL_PATH = ROOT / "DDL.sql"
TAXONOMY = ROOT / "genre_taxonomy_results.json"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "t.db"
    with duckdb.connect(str(path)) as c:
        c.execute(DDL_PATH.read_text(encoding="utf-8"))
    return path


def _load(db: Path, tmp_path: Path, mapping: dict, **kwargs) -> dict[str, int]:
    f = tmp_path / "taxonomy.json"
    f.write_text(json.dumps(mapping), encoding="utf-8")
    return load_genre_taxonomy(db_path=db, mapping_file=f, **kwargs)


def _rows(db: Path, sql: str) -> list[tuple]:
    with duckdb.connect(str(db), read_only=True) as c:
        return c.execute(sql).fetchall()


EDGES = """
    SELECT p.slug, c.slug
    FROM genre_hierarchy h
    JOIN dim_genres p ON p.genre_id = h.parent_genre_id
    JOIN dim_genres c ON c.genre_id = h.child_genre_id
    ORDER BY 1, 2
"""
TAG_PARENTS = """
    SELECT m.tag_raw, g.slug
    FROM map_genre m JOIN dim_genres g ON g.genre_id = m.genre_id
    ORDER BY 1
"""


def test_every_parent_in_the_checked_in_taxonomy_is_a_known_parent() -> None:
    """H7: the file named "hip hop" as a parent the loader did not know."""
    data = json.loads(TAXONOMY.read_text(encoding="utf-8"))
    used = {p for parents in data.values() for p in parents}
    assert used <= set(PARENT_GENRES), sorted(used - set(PARENT_GENRES))


def test_checked_in_taxonomy_sends_no_parented_tag_to_other(db: Path) -> None:
    """A tag that lists a parent must map to a parent, never to "other"."""
    load_genre_taxonomy(db_path=db, mapping_file=TAXONOMY)
    data = json.loads(TAXONOMY.read_text(encoding="utf-8"))
    tag_parent = dict(_rows(db, TAG_PARENTS))

    assert tag_parent["brockton hip hop"] == "hip_hop"
    wrongly_other = [t for t, parents in data.items() if parents and tag_parent[t] == "other"]
    assert wrongly_other == []


def test_hip_hop_only_tag_maps_to_hip_hop(db: Path, tmp_path: Path) -> None:
    _load(db, tmp_path, {"estonian hip hop": ["hip hop"]})
    assert ("estonian hip hop", "hip_hop") in _rows(db, TAG_PARENTS)
    assert ("hip_hop", "estonian_hip_hop") in _rows(db, EDGES)


def test_counts_report_new_rows_only(db: Path, tmp_path: Path) -> None:
    """`inserted_dim_genres` used to be the parent total on every run."""
    mapping = {"indie rock": ["rock"], "bebop": ["jazz"], "rock": []}
    first = _load(db, tmp_path, mapping)
    again = _load(db, tmp_path, mapping)

    assert first["inserted_dim_genres"] == len(PARENT_GENRES) + 1  # + "other"
    assert first["inserted_subgenres_level1"] == 2
    assert first["inserted_genre_hierarchy"] == 2
    assert set(again.values()) == {0}, again


def test_reload_after_a_change_removes_stale_links(db: Path, tmp_path: Path) -> None:
    """Insert-only loading left the old parent and the dropped genre in place."""
    _load(db, tmp_path, {"indie rock": ["rock"], "bebop": ["jazz"], "skiffle": ["folk"]})
    with duckdb.connect(str(db)) as c:
        # A link to the genre that is about to leave the taxonomy.
        gid = c.execute("SELECT genre_id FROM dim_genres WHERE slug = 'skiffle'").fetchall()[0][0]
        c.execute("INSERT INTO dim_artists VALUES ('ar1', 'A')")
        c.execute("INSERT INTO artist_genres VALUES ('ar1', ?)", [gid])

    counts = _load(db, tmp_path, {"indie rock": ["pop"], "bebop": ["jazz"]})

    assert _rows(db, EDGES) == [("jazz", "bebop"), ("pop", "indie_rock")]
    tag_parent = dict(_rows(db, TAG_PARENTS))
    assert tag_parent["indie rock"] == "pop"
    assert "skiffle" not in tag_parent
    assert _rows(db, "SELECT active FROM dim_genres WHERE slug = 'skiffle'") == [(False,)]
    assert _rows(db, "SELECT COUNT(*) FROM artist_genres") == [(1,)]
    assert counts["updated_map_genre"] == 1
    assert counts["deleted_map_genre"] == 1
    assert counts["deleted_genre_hierarchy"] == 2
    assert counts["inserted_genre_hierarchy"] == 1
    assert counts["deactivated_genres"] == 1

    # ...and the genre comes back, reactivated, if the file names it again.
    back = _load(db, tmp_path, {"indie rock": ["pop"], "bebop": ["jazz"], "skiffle": ["folk"]})
    assert back["updated_genres"] == 1
    assert _rows(db, "SELECT active FROM dim_genres WHERE slug = 'skiffle'") == [(True,)]


def test_subgenre_promoted_to_parent_is_releveled(db: Path, tmp_path: Path) -> None:
    """What happens to an existing database when "hip hop" becomes a parent."""
    old_parents = [p for p in PARENT_GENRES if p != "hip hop"]
    mapping = {"hip hop": ["rap"], "trap": ["hip hop", "rap"], "czsk hip hop": ["hip hop"]}
    _load(db, tmp_path, mapping, parents=old_parents)
    assert dict(_rows(db, TAG_PARENTS))["czsk hip hop"] == "other"

    _load(db, tmp_path, mapping)

    assert _rows(db, "SELECT level FROM dim_genres WHERE slug = 'hip_hop'") == [(0,)]
    assert dict(_rows(db, TAG_PARENTS))["czsk hip hop"] == "hip_hop"
    assert _rows(db, EDGES) == [
        ("hip_hop", "czsk_hip_hop"),
        ("hip_hop", "trap"),
        ("rap", "trap"),
    ]


def test_multi_parent_edges_are_kept(db: Path, tmp_path: Path) -> None:
    _load(db, tmp_path, {"pop country": ["pop", "country"]})
    assert _rows(db, EDGES) == [("country", "pop_country"), ("pop", "pop_country")]
    # map_genre holds one row per tag: the first parent in PARENT_GENRES order.
    assert dict(_rows(db, TAG_PARENTS))["pop country"] == "country"


def test_single_parent_mode_keeps_only_the_first(db: Path, tmp_path: Path) -> None:
    _load(db, tmp_path, {"pop country": ["pop", "country"]}, multi_parent=False)
    assert _rows(db, EDGES) == [("country", "pop_country")]


def test_slug_collisions_merge_instead_of_crashing(db: Path, tmp_path: Path) -> None:
    """ "lo fi" and "lo_fi" both slugify to lo_fi; UNIQUE(slug) used to abort."""
    _load(db, tmp_path, {"lo fi": ["pop"], "lo_fi": ["rock"], "Lo Fi ": ["jazz"]})

    assert _rows(db, "SELECT COUNT(*) FROM dim_genres WHERE slug = 'lo_fi'") == [(1,)]
    assert _rows(db, EDGES) == [("jazz", "lo_fi"), ("pop", "lo_fi"), ("rock", "lo_fi")]
    tag_parent = dict(_rows(db, TAG_PARENTS))
    assert tag_parent["lo fi"] == "jazz"
    assert tag_parent["lo_fi"] == "rock"


def test_blank_keys_are_skipped(db: Path, tmp_path: Path) -> None:
    _load(db, tmp_path, {"": ["rock"], "   ": ["pop"], "bebop": ["jazz"]})

    assert _rows(db, "SELECT COUNT(*) FROM dim_genres WHERE trim(slug) = ''") == [(0,)]
    assert _rows(db, "SELECT COUNT(*) FROM map_genre WHERE trim(tag_raw) = ''") == [(0,)]
    assert _rows(db, EDGES) == [("jazz", "bebop")]


def test_unknown_or_missing_parents_fall_back_to_other(db: Path, tmp_path: Path) -> None:
    _load(db, tmp_path, {"mystery": ["not a parent"], "void": None, "solo": "rock"})
    assert _rows(db, EDGES) == [("other", "mystery"), ("other", "void"), ("rock", "solo")]


def test_a_failed_load_rolls_back(db: Path, tmp_path: Path) -> None:
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_genre_taxonomy(db_path=db, mapping_file=f)
    with pytest.raises(TypeError):
        _load(db, tmp_path, {"x": 3})
    assert _rows(db, "SELECT COUNT(*) FROM dim_genres") == [(0,)]


def test_other_sources_are_left_alone(db: Path, tmp_path: Path) -> None:
    _load(db, tmp_path, {"bebop": ["jazz"]}, source="lastfm")
    _load(db, tmp_path, {"indie rock": ["rock"]}, source="spotify")
    assert _rows(db, "SELECT COUNT(*) FROM map_genre WHERE source = 'lastfm' AND tag_raw = 'bebop'")
    assert _rows(db, "SELECT COUNT(*) FROM map_genre WHERE source = 'lastfm'")[0][0] > 0
