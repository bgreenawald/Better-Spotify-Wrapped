"""Tests for the `slopify` CLI plumbing: pipeline gate, options, defaults."""

from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import pytest
from click.testing import CliRunner

from src.api.cache import ApiCache
from src.cli import main
from src.status import collect_status

ROOT = Path(__file__).resolve().parents[1]
DDL_PATH = ROOT / "DDL.sql"

PLAYED = "1" * 22
SIBLINGS = [str(n) * 22 for n in range(2, 8)]
ALBUM = "a" * 22
ARTIST = "b" * 22


def _track(track_id: str) -> dict:
    return {
        "id": track_id,
        "name": f"Song {track_id[0]}",
        "duration_ms": 200000,
        "explicit": False,
        "external_ids": {"isrc": f"ISRC{track_id[0]}"},
        "album": {"id": ALBUM, "name": "Album", "release_date": "2019-05-01"},
        "artists": [{"id": ARTIST, "name": "Alpha"}],
    }


@pytest.fixture
def fresh_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """One played track, whose album has six tracks nobody played, all cached."""
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "test-id")
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "test-secret")
    monkeypatch.delenv("MUSIC_DB", raising=False)
    history = tmp_path / "history"
    history.mkdir()
    plays = [
        {
            "ts": f"2024-06-0{day}T10:00:00Z",
            "ms_played": 200000,
            "spotify_track_uri": f"spotify:track:{PLAYED}",
            "master_metadata_track_name": "Song 1",
            "reason_start": "trackdone",
            "reason_end": "trackdone",
        }
        for day in (1, 2)
    ]
    (history / "Streaming_History_Audio_0.json").write_text(json.dumps(plays), encoding="utf-8")

    cache_dir = tmp_path / "cache"
    with ApiCache(cache_dir) as cache:
        cache.put_many("tracks", [_track(t) for t in [PLAYED, *SIBLINGS]])
        tracklist = [
            {"id": t, "name": f"Song {t[0]}", "duration_ms": 200000} for t in [PLAYED, *SIBLINGS]
        ]
        cache.put_many(
            "albums", [{"id": ALBUM, "name": "Album", "tracks": {"items": tracklist, "next": None}}]
        )
        cache.put_many("artists", [{"id": ARTIST, "name": "Alpha", "genres": ["indie rock"]}])

    taxonomy = tmp_path / "taxonomy.json"
    taxonomy.write_text(json.dumps({"indie rock": ["rock"]}), encoding="utf-8")
    return {
        "db": tmp_path / "nested" / "dir" / "p.db",
        "history": history,
        "cache": cache_dir,
        "taxonomy": taxonomy,
    }


def test_pipeline_on_a_fresh_database_passes_its_own_status_gate(fresh_build) -> None:
    """M10: unplayed album siblings (no ISRC, by design) used to fail the gate.

    `ingest-tracks-from-albums` runs after `ingest-track-metadata` and adds
    every sibling track without an ISRC. Status measured all of dim_tracks,
    so a complete first build exited 1.
    """
    result = CliRunner().invoke(
        main,
        [
            "pipeline",
            "--db",
            str(fresh_build["db"]),
            "--user-id",
            "u1",
            "--history-dir",
            str(fresh_build["history"]),
            "--cache-dir",
            str(fresh_build["cache"]),
            "--taxonomy",
            str(fresh_build["taxonomy"]),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "All checks passed" in result.output
    with duckdb.connect(str(fresh_build["db"]), read_only=True) as c:
        tracks, without_isrc = c.execute(
            "SELECT COUNT(*), COUNT(*) FILTER (track_isrc IS NULL) FROM dim_tracks"
        ).fetchall()[0]
        played_isrc = c.execute(
            "SELECT track_isrc FROM dim_tracks WHERE track_id = ?", [PLAYED]
        ).fetchall()
    # The premise: most of dim_tracks is unplayed siblings with no ISRC.
    assert tracks == 7
    assert without_isrc > tracks / 2
    assert played_isrc == [("ISRC1",)]


def _status_db(path: Path, *, played_enriched: bool, siblings: int) -> None:
    with duckdb.connect(str(path)) as c:
        c.execute(DDL_PATH.read_text(encoding="utf-8"))
        c.execute("INSERT INTO dim_users (user_id) VALUES ('u1')")
        c.execute("INSERT INTO dim_artists VALUES ('ar1', 'A'), ('ar2', 'B')")
        c.execute("INSERT INTO dim_albums (album_id, album_name) VALUES ('al1', 'Alb')")
        if played_enriched:
            c.execute(
                "INSERT INTO dim_tracks (track_id, track_name, album_id, duration_ms, explicit, "
                "track_isrc) VALUES ('t1', 'S', 'al1', 1000, false, 'I1')"
            )
            c.execute("INSERT INTO bridge_track_artists VALUES ('t1', 'ar1', 'primary')")
        else:
            c.execute("INSERT INTO dim_tracks (track_id, track_name) VALUES ('t1', 'S')")
        for n in range(siblings):
            c.execute(
                "INSERT INTO dim_tracks (track_id, track_name, album_id) VALUES (?, 'x', 'al1')",
                [f"s{n}"],
            )
        c.execute(
            "INSERT INTO fact_plays (play_id, user_id, track_id, played_at) "
            "VALUES ('p1', 'u1', 't1', '2024-06-01 10:00:00')"
        )
        c.execute(
            "INSERT INTO dim_genres (genre_id, slug, name, level) VALUES "
            "(1, 'pop', 'Pop', 0), (2, 'rock', 'Rock', 0), (3, 'jazz', 'Jazz', 0)"
        )
        c.execute("INSERT INTO artist_genres VALUES ('ar1', 1), ('ar1', 2), ('ar1', 3)")
        c.execute(
            "INSERT INTO tag_evidence VALUES "
            "('artist', 'ar1', 'spotify', 'pop', 'genre', 1.0, '2024-01-01 00:00:00')"
        )


def test_status_measures_enrichment_on_played_tracks_only(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    _status_db(db, played_enriched=True, siblings=9)

    report = collect_status(db)

    assert report.ok, [f"{c.name}: {c.value}" for c in report.problems]
    values = {c.name: c.value for c in report.checks}
    assert values["Played tracks missing ISRC"] == "0 (0.0%)"
    assert values["Tracks"] == "10 (1 played)"


def test_status_still_flags_unenriched_played_tracks(tmp_path: Path) -> None:
    """Scoping must not turn the check off: a played track with nothing fails."""
    db = tmp_path / "s.db"
    _status_db(db, played_enriched=False, siblings=0)

    problems = {c.name: c.hint for c in collect_status(db).problems}

    assert "ingest-track-metadata" in problems["Played tracks missing ISRC"]
    assert "ingest-track-albums" in problems["Played tracks missing album"]
    assert "ingest-track-artists" in problems["Played tracks missing primary artist"]


def test_status_counts_linked_artists_not_links(tmp_path: Path) -> None:
    """One artist with three genres was reported as "3" artists linked."""
    db = tmp_path / "s.db"
    _status_db(db, played_enriched=True, siblings=0)

    values = {c.name: c.value for c in collect_status(db).checks}

    assert values["Artists linked to genres"] == "1 of 2 (3 links)"


@pytest.mark.parametrize("view", ["v_plays_enriched", "v_primary_artist_per_track"])
def test_status_requires_the_views(tmp_path: Path, view: str) -> None:
    db = tmp_path / "s.db"
    _status_db(db, played_enriched=True, siblings=0)
    with duckdb.connect(str(db)) as c:
        c.execute("DROP VIEW v_plays_enriched")
        if view == "v_primary_artist_per_track":
            c.execute("DROP VIEW v_primary_artist_per_track")

    schema = collect_status(db).checks[0]

    assert not schema.ok
    assert "v_plays_enriched" in schema.value
    assert "init-db" in (schema.hint or "")


# --------------------------------------------------------------------------
# Options and defaults
# --------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["fetch-album-cache", "fetch-artist-cache", "pipeline"])
@pytest.mark.parametrize("workers", ["0", "-2"])
def test_workers_must_be_positive(tmp_path: Path, command: str, workers: str) -> None:
    db = tmp_path / "w.db"
    result = CliRunner().invoke(main, [command, "--db", str(db), "--workers", workers])

    assert result.exit_code == 2, result.output
    assert "--workers" in result.output
    assert not db.exists()


def test_db_defaults_to_music_db_envvar(tmp_path: Path) -> None:
    """Every command's --db falls back to MUSIC_DB, as the dashboard does."""
    db = tmp_path / "from_env.db"
    runner = CliRunner()

    created = runner.invoke(main, ["init-db"], env={"MUSIC_DB": str(db)})
    status = runner.invoke(main, ["status"], env={"MUSIC_DB": str(db)})

    assert created.exit_code == 0, created.output
    assert db.exists()
    assert f"Database: {db}" in status.output


def test_explicit_db_wins_over_music_db(tmp_path: Path) -> None:
    env_db, flag_db = tmp_path / "env.db", tmp_path / "flag.db"
    result = CliRunner().invoke(
        main, ["init-db", "--db", str(flag_db)], env={"MUSIC_DB": str(env_db)}
    )

    assert result.exit_code == 0, result.output
    assert flag_db.exists()
    assert not env_db.exists()


def test_every_db_option_reads_music_db() -> None:
    for name, command in main.commands.items():
        option = next(p for p in command.params if p.name == "db_path")
        assert option.envvar == "MUSIC_DB", name


def test_default_ddl_and_taxonomy_do_not_depend_on_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MUSIC_DB", raising=False)
    runner = CliRunner()

    init = runner.invoke(main, ["init-db", "--db", "elsewhere.db"])
    taxonomy = runner.invoke(main, ["load-genre-taxonomy", "--db", "elsewhere.db"])

    assert init.exit_code == 0, init.output
    assert taxonomy.exit_code == 0, taxonomy.output
    with duckdb.connect(str(tmp_path / "elsewhere.db"), read_only=True) as c:
        assert c.execute("SELECT COUNT(*) FROM map_genre").fetchall()[0][0] > 1000


def test_ingest_history_apply_ddl_creates_the_database_directory(fresh_build) -> None:
    db = fresh_build["db"]
    assert not db.parent.exists()

    result = CliRunner().invoke(
        main,
        [
            "ingest-history",
            "--db",
            str(db),
            "--user-id",
            "u1",
            "--history-dir",
            str(fresh_build["history"]),
            "--apply-ddl",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "inserted_plays=2" in result.output


def test_help_text_names_no_real_users() -> None:
    runner = CliRunner()
    text = "".join(
        runner.invoke(main, [name, "--help"]).output for name in ["--help", *main.commands]
    )
    # Example paths use placeholders, never a real user's data folder.
    assert set(re.findall(r"data/[^\s\])]*", text)) <= {
        "data/<user-id>/listening_history",
        "data/api/cache",
        "data/db/music.db",
    }
    # No first.last style handle (the shape Spotify user folders take).
    assert set(re.findall(r"\b[a-z]+\.[a-z]+\b", text)) <= {"music.db", "e.g"}


def test_load_genre_taxonomy_reports_a_changed_taxonomy(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    mapping = tmp_path / "taxonomy.json"
    runner = CliRunner()
    args = ["load-genre-taxonomy", "--db", str(db), "--json", str(mapping)]
    runner.invoke(main, ["init-db", "--db", str(db)])

    mapping.write_text(json.dumps({"indie rock": ["rock"]}), encoding="utf-8")
    first = runner.invoke(main, args)
    mapping.write_text(json.dumps({"indie rock": ["pop"]}), encoding="utf-8")
    second = runner.invoke(main, args)

    assert first.exit_code == 0, first.output
    assert "re-pointed" not in first.output
    assert "Tag mappings re-pointed: 1" in second.output
    assert "Hierarchy links removed: 1" in second.output
