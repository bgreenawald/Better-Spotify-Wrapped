"""The synthetic demo database: scripts/make_demo_db.py."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest
from click.testing import CliRunner

from scripts.make_demo_db import USERS, build
from src.cli import main
from src.status import collect_status

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db = tmp_path_factory.mktemp("demo") / "demo.db"
    build(db, years=1)
    return db


def _scalar(db: Path, sql: str) -> int:
    with duckdb.connect(str(db), read_only=True) as con:
        return con.execute(sql).fetchall()[0][0]


def test_demo_database_is_populated_and_healthy(demo_db: Path) -> None:
    assert _scalar(demo_db, "SELECT COUNT(*) FROM dim_users") == len(USERS)
    assert _scalar(demo_db, "SELECT COUNT(*) FROM fact_plays") > 1000

    report = collect_status(demo_db)
    assert report.ok, [(c.name, c.value) for c in report.problems]


def test_same_seed_gives_the_same_database(demo_db: Path, tmp_path: Path) -> None:
    other = tmp_path / "again.db"
    build(other, years=1)

    query = "SELECT COUNT(*), MIN(played_at), MAX(played_at), SUM(duration_ms) FROM fact_plays"
    with duckdb.connect(str(demo_db), read_only=True) as a, duckdb.connect(str(other)) as b:
        assert a.execute(query).fetchall() == b.execute(query).fetchall()


def test_genre_sequence_is_past_the_demo_genres(demo_db: Path, tmp_path: Path) -> None:
    """Explicit genre ids left the sequence at 1, so the next insert collided."""
    db = tmp_path / "copy.db"
    db.write_bytes(demo_db.read_bytes())

    with duckdb.connect(str(db)) as con:
        highest = con.execute("SELECT MAX(genre_id) FROM dim_genres").fetchall()[0][0]
        new_id = con.execute(
            "INSERT INTO dim_genres (slug, name, level) VALUES ('x', 'X', 1) RETURNING genre_id"
        ).fetchall()[0][0]
    assert new_id > highest


@pytest.mark.parametrize("taxonomy", ["small", "checked-in"])
def test_load_genre_taxonomy_works_on_the_demo_database(
    demo_db: Path, tmp_path: Path, taxonomy: str
) -> None:
    db = tmp_path / "copy.db"
    db.write_bytes(demo_db.read_bytes())
    if taxonomy == "small":
        mapping = tmp_path / "taxonomy.json"
        mapping.write_text(json.dumps({"dream pop": ["pop", "rock"], "hard bop": ["jazz"]}))
    else:
        mapping = REPO_ROOT / "genre_taxonomy_results.json"

    result = CliRunner().invoke(
        main, ["load-genre-taxonomy", "--db", str(db), "--json", str(mapping)]
    )

    assert result.exit_code == 0, result.output
    assert _scalar(db, "SELECT COUNT(*) FROM dim_genres WHERE slug = 'dream_pop'") == 1
    assert _scalar(db, "SELECT COUNT(*) - COUNT(DISTINCT genre_id) FROM dim_genres") == 0


def test_rebuild_removes_a_stale_wal(tmp_path: Path) -> None:
    db = tmp_path / "demo.db"
    wal = tmp_path / "demo.db.wal"
    db.write_bytes(b"not a database")
    wal.write_bytes(b"left over from a crashed session")

    build(db, years=1)

    assert not wal.exists() or wal.read_bytes() != b"left over from a crashed session"
    assert _scalar(db, "SELECT COUNT(*) FROM dim_users") == len(USERS)


@pytest.mark.parametrize("years", [0, -1])
def test_years_must_be_positive(tmp_path: Path, years: int) -> None:
    db = tmp_path / "demo.db"

    with pytest.raises(ValueError, match="at least 1"):
        build(db, years=years)

    assert not db.exists(), "a rejected build must not touch the target"


def test_a_failed_build_leaves_no_partial_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.make_demo_db as demo

    monkeypatch.setattr(demo, "USERS", {"demo.alex": ["No such genre"], "demo.bad": None})
    db = tmp_path / "demo.db"

    with pytest.raises(TypeError):
        build(db, years=1)

    # The connection was closed (the file can be reopened) and nothing stuck.
    assert _scalar(db, "SELECT COUNT(*) FROM dim_artists") == 0
    assert _scalar(db, "SELECT COUNT(*) FROM fact_plays") == 0
