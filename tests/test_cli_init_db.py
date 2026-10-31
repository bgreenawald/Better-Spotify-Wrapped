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
