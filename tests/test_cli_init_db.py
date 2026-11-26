"""Tests for `slopify init-db` schema application."""

from __future__ import annotations

from pathlib import Path

import duckdb
from click.testing import CliRunner

from src.cli import main

DDL_PATH = Path(__file__).resolve().parents[1] / "DDL.sql"


def test_init_db_creates_schema(tmp_path: Path) -> None:
    """A fresh database gets every object declared in DDL.sql."""
    db = tmp_path / "fresh.db"
    result = CliRunner().invoke(main, ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)])

    assert result.exit_code == 0, result.output
    assert db.exists()

    conn = duckdb.connect(str(db))
    try:
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    finally:
        conn.close()

    # The semicolon-split bug used to abort partway through the file, so assert
    # on tables declared near the start, middle and end of DDL.sql.
    for expected in ("dim_users", "fact_plays", "dim_genres", "tag_evidence"):
        assert expected in tables


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    """Re-running init-db on an existing database succeeds unchanged."""
    db = tmp_path / "fresh.db"
    runner = CliRunner()
    args = ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)]

    first = runner.invoke(main, args)
    assert first.exit_code == 0, first.output

    second = runner.invoke(main, args)
    assert second.exit_code == 0, second.output


def test_init_db_rejects_missing_ddl(tmp_path: Path) -> None:
    """A missing DDL file is reported rather than silently ignored."""
    result = CliRunner().invoke(
        main,
        ["init-db", "--db", str(tmp_path / "x.db"), "--ddl", str(tmp_path / "nope.sql")],
    )
    assert result.exit_code != 0


# The schema a fresh init-db produces. Every name here is written and read by
# code; the mood tables, the agg_* rollups and track_genres were removed in
# 2026-10 as unreachable.
EXPECTED_OBJECTS = {
    "artist_genres",
    "bridge_track_artists",
    "dim_albums",
    "dim_artists",
    "dim_genres",
    "dim_tracks",
    "dim_users",
    "fact_plays",
    "genre_hierarchy",
    "map_genre",
    "tag_evidence",
    "v_plays_enriched",
    "v_primary_artist_per_track",
}


def test_schema_contains_exactly_the_live_objects(tmp_path: Path) -> None:
    """DDL.sql declares no table that code does not use, and none is missing.

    This is the guard against the schema drifting back into describing a
    system that does not exist. If you add a table, add it here too -- and if
    that feels wrong because nothing reads it yet, that is the point.
    """
    db = tmp_path / "fresh.db"
    result = CliRunner().invoke(main, ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)])
    assert result.exit_code == 0, result.output

    conn = duckdb.connect(str(db))
    try:
        actual = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    finally:
        conn.close()

    assert actual == EXPECTED_OBJECTS


def test_no_mood_or_rollup_tables_came_back(tmp_path: Path) -> None:
    """The deleted tables stay deleted unless someone also writes to them."""
    db = tmp_path / "fresh.db"
    CliRunner().invoke(main, ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)])

    conn = duckdb.connect(str(db))
    try:
        actual = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    finally:
        conn.close()

    removed = {
        "dim_moods",
        "map_mood",
        "track_moods",
        "track_genres",
        "agg_user_genre_daily",
        "agg_user_genre_monthly",
        "agg_user_mood_daily",
        "agg_user_mood_monthly",
    }
    assert not (actual & removed)


# --------------------------------------------------------------------------
# slopify pipeline
# --------------------------------------------------------------------------


def _history(tmp_path: Path) -> Path:
    """A one-file Spotify export with two plays of one track."""
    import json

    hist = tmp_path / "history"
    hist.mkdir()
    play = {
        "ts": "2024-06-01T10:00:00Z",
        "ms_played": 200000,
        "spotify_track_uri": "spotify:track:abc",
        "master_metadata_track_name": "Song",
        "master_metadata_album_artist_name": "Artist",
        "reason_start": "trackdone",
        "reason_end": "trackdone",
    }
    later = {**play, "ts": "2024-06-02T10:00:00Z"}
    (hist / "Streaming_History_Audio_0.json").write_text(json.dumps([play, later]))
    return hist


def test_pipeline_dry_run_executes_nothing(tmp_path: Path) -> None:
    db = tmp_path / "p.db"
    result = CliRunner().invoke(main, ["pipeline", "--db", str(db), "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "fetch-artist-cache (Spotify API)" in result.output
    # The taxonomy must be in place before genres are linked through it.
    steps = result.output.splitlines()
    taxonomy = next(i for i, line in enumerate(steps) if "load-genre-taxonomy" in line)
    link = next(i for i, line in enumerate(steps) if "link-artist-genres" in line)
    assert taxonomy < link
    assert not db.exists()


def test_pipeline_skip_api_runs_cache_steps_then_status(tmp_path: Path) -> None:
    """With --skip-api the schema, history and cache-only steps run, then status.

    Status reports the unenriched tracks and exits 1, which the pipeline
    passes through so it can gate a script.
    """
    db = tmp_path / "p.db"
    result = CliRunner().invoke(
        main,
        [
            "pipeline",
            "--db",
            str(db),
            "--ddl",
            str(DDL_PATH),
            "--user-id",
            "u1",
            "--history-dir",
            str(_history(tmp_path)),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--skip-api",
        ],
    )

    assert "ingest-track-metadata" not in result.output.split("Skipping API steps:")[0]
    assert "==> status" in result.output
    assert result.exit_code == 1, result.output
    with duckdb.connect(str(db), read_only=True) as c:
        assert c.execute("SELECT COUNT(*) FROM fact_plays").fetchall()[0][0] == 2


def test_pipeline_requires_user_and_history_together(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main, ["pipeline", "--db", str(tmp_path / "p.db"), "--user-id", "u1"]
    )
    assert result.exit_code != 0
    assert "go together" in result.output


# --------------------------------------------------------------------------
# slopify load-genre-taxonomy
# --------------------------------------------------------------------------


def test_load_genre_taxonomy_fills_genres_and_is_idempotent(tmp_path: Path) -> None:
    import json

    db = tmp_path / "t.db"
    mapping = tmp_path / "taxonomy.json"
    mapping.write_text(json.dumps({"indie rock": ["rock"], "bebop": ["jazz"], "rock": ["rock"]}))
    runner = CliRunner()
    assert runner.invoke(main, ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)]).exit_code == 0

    args = ["load-genre-taxonomy", "--db", str(db), "--json", str(mapping)]
    first = runner.invoke(main, args)
    again = runner.invoke(main, args)

    assert first.exit_code == 0, first.output
    assert "Subgenres inserted: 2" in first.output
    assert again.exit_code == 0, again.output
    assert "Subgenres inserted: 0 | Tag mappings inserted: 0" in again.output
    with duckdb.connect(str(db), read_only=True) as c:
        parents = c.execute(
            """
            SELECT child.name, parent.name
            FROM genre_hierarchy h
            JOIN dim_genres child ON child.genre_id = h.child_genre_id
            JOIN dim_genres parent ON parent.genre_id = h.parent_genre_id
            ORDER BY 1
            """
        ).fetchall()
    assert [(c.lower(), p.lower()) for c, p in parents] == [
        ("bebop", "jazz"),
        ("indie rock", "rock"),
    ]


def test_checked_in_taxonomy_loads(tmp_path: Path) -> None:
    """The repository's own taxonomy file is what a new user loads."""
    db = tmp_path / "t.db"
    taxonomy = DDL_PATH.parent / "genre_taxonomy_results.json"
    runner = CliRunner()
    runner.invoke(main, ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)])

    result = runner.invoke(main, ["load-genre-taxonomy", "--db", str(db), "--json", str(taxonomy)])

    assert result.exit_code == 0, result.output
    with duckdb.connect(str(db), read_only=True) as c:
        assert c.execute("SELECT COUNT(*) FROM map_genre").fetchall()[0][0] > 1000


# --------------------------------------------------------------------------
# Schema details (DDL.sql, SEED.sql)
# --------------------------------------------------------------------------

LEGACY_INDEXES = {
    "idx_fact_plays_user_track_played": "fact_plays(user_id, track_id, played_at)",
    "idx_dim_albums_album_id": "dim_albums(album_id)",
    "idx_dim_tracks_album": "dim_tracks(album_id)",
}


def _columns(conn: duckdb.DuckDBPyConnection, name: str) -> list[str]:
    return [r[0] for r in conn.execute(f"DESCRIBE {name}").fetchall()]


def test_init_db_upgrades_a_database_created_by_the_old_schema(tmp_path: Path) -> None:
    """Redundant indexes go and the views are redefined, without losing data."""
    db = tmp_path / "old.db"
    runner = CliRunner()
    assert runner.invoke(main, ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)]).exit_code == 0
    with duckdb.connect(str(db)) as conn:
        for name, target in LEGACY_INDEXES.items():
            conn.execute(f"CREATE INDEX {name} ON {target}")
        # The view as it was before the tie-breaker and the dropped join.
        conn.execute("CREATE OR REPLACE VIEW v_plays_enriched AS SELECT 1 AS stale")
        conn.execute("INSERT INTO dim_users (user_id) VALUES ('u1')")

    result = runner.invoke(main, ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)])

    assert result.exit_code == 0, result.output
    with duckdb.connect(str(db), read_only=True) as conn:
        indexes = {r[0] for r in conn.execute("SELECT index_name FROM duckdb_indexes()").fetchall()}
        assert not (indexes & set(LEGACY_INDEXES))
        assert "stale" not in _columns(conn, "v_plays_enriched")
        assert conn.execute("SELECT COUNT(*) FROM dim_users").fetchall()[0][0] == 1


def test_view_columns_are_stable(tmp_path: Path) -> None:
    """Metric queries select these by name."""
    db = tmp_path / "t.db"
    CliRunner().invoke(main, ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)])

    with duckdb.connect(str(db), read_only=True) as conn:
        assert _columns(conn, "v_primary_artist_per_track") == [
            "track_id",
            "artist_id",
            "artist_name",
        ]
        assert _columns(conn, "v_plays_enriched") == [
            "user_id",
            "played_at",
            "duration_ms",
            "reason_start",
            "reason_end",
            "skipped",
            "incognito_mode",
            "track_id",
            "track_name",
            "album_id",
            "album_name",
            "artist_id",
            "artist_name",
        ]


def test_primary_artist_tie_is_broken_by_artist_id(tmp_path: Path) -> None:
    """Two primary artists with the same name: the lower id wins, every time."""
    db = tmp_path / "t.db"
    CliRunner().invoke(main, ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)])
    with duckdb.connect(str(db)) as conn:
        conn.execute("INSERT INTO dim_users (user_id) VALUES ('u1')")
        conn.execute("INSERT INTO dim_tracks (track_id, track_name) VALUES ('t1', 'Song')")
        # Inserted high id first, so insertion order cannot explain the result.
        conn.execute("INSERT INTO dim_artists VALUES ('a9', 'Twin'), ('a1', 'Twin')")
        conn.execute(
            "INSERT INTO bridge_track_artists VALUES ('t1', 'a9', 'primary'), "
            "('t1', 'a1', 'primary')"
        )
        conn.execute(
            "INSERT INTO fact_plays (play_id, user_id, track_id, played_at) "
            "VALUES ('p1', 'u1', 't1', TIMESTAMP '2024-01-01 00:00:00')"
        )

        primary = conn.execute("SELECT artist_id FROM v_primary_artist_per_track").fetchall()
        enriched = conn.execute(
            "SELECT artist_id, artist_name, track_name FROM v_plays_enriched"
        ).fetchall()

    assert primary == [("a1",)]
    assert enriched == [("a1", "Twin", "Song")]


def test_seed_sql_can_be_applied_twice(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    seed = (DDL_PATH.parent / "SEED.sql").read_text(encoding="utf-8")
    CliRunner().invoke(main, ["init-db", "--db", str(db), "--ddl", str(DDL_PATH)])

    with duckdb.connect(str(db)) as conn:
        conn.execute(seed)
        conn.execute("UPDATE dim_users SET display_name = 'Renamed' WHERE user_id = 'user_one'")
        conn.execute(seed)
        rows = conn.execute("SELECT COUNT(*), COUNT(DISTINCT user_id) FROM dim_users").fetchall()
        name = conn.execute(
            "SELECT display_name FROM dim_users WHERE user_id = 'user_one'"
        ).fetchall()

    assert rows == [(4, 4)]
    assert name == [("Renamed",)], "re-seeding must not overwrite an existing user"
