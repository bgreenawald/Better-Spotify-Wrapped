"""The `slopify` CLI: build and enrich the DuckDB database (see DDL.sql).

One command per pipeline step, `pipeline` to run them all in order, and
`status` to report what is populated.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import click
import duckdb

from .api.api import (
    MissingCredentialsError,
    SpotifyFetchError,
    fetch_album_cache,
    fetch_artist_cache,
    populate_artist_genre_evidence_from_cache,
    populate_artist_genres_from_cache,
    populate_track_albums,
    populate_track_artists,
    populate_track_metadata,
    populate_tracks_from_cached_albums,
)
from .db_ingest import IngestResult, load_history_into_fact_plays
from .load_genre_taxonomy import load_genre_taxonomy
from .status import collect_status

# Defaults that name files shipped with the repository are anchored to it, so
# the CLI works from any working directory. The database path is the
# exception: it is where *your* data lives, so it stays relative to the
# working directory unless --db or MUSIC_DB says otherwise.
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DDL = REPO_ROOT / "DDL.sql"
DEFAULT_TAXONOMY = REPO_ROOT / "genre_taxonomy_results.json"
DEFAULT_DB = Path("data/db/music.db")

# Every command takes the database the same way: --db, else MUSIC_DB (the
# variable the dashboard reads), else the default.
db_option = click.option(
    "--db",
    "db_path",
    type=click.Path(path_type=Path),
    default=DEFAULT_DB,
    envvar="MUSIC_DB",
    show_default=True,
    show_envvar=True,
    help="Path to DuckDB database file.",
)


@contextmanager
def _api_errors() -> Iterator[None]:
    """Turn an API step's expected failures into a one-line error and exit 1.

    A partial fetch failure is raised only after what was fetched has been
    applied, so the message is all the user needs: re-running retries the rest.
    """
    try:
        yield
    except (SpotifyFetchError, MissingCredentialsError) as e:
        raise click.ClickException(str(e)) from e


def _maybe_apply_ddl(db_path: Path, ddl_path: Path) -> None:
    if not ddl_path.exists():
        raise click.ClickException(f"DDL file not found: {ddl_path}")
    sql = ddl_path.read_text(encoding="utf-8")
    # DuckDB creates the file but not the directory it lives in.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))
    try:
        # DuckDB accepts multi-statement strings, so hand it the whole file.
        # Splitting on ";" breaks on semicolons inside comments and string
        # literals. The transaction keeps a failure from leaving a partial
        # schema behind.
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute(sql)
        except Exception:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
    finally:
        conn.close()


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Increase log verbosity (-v for INFO, -vv for DEBUG).",
)
def main(verbose: int) -> None:
    """Slopify Wrapped CLI."""
    # Without this, every logging.info/warning in the codebase is discarded,
    # so a failed batch or a skipped row leaves no trace anywhere.
    level = logging.WARNING if verbose == 0 else logging.INFO if verbose == 1 else logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@main.command("init-db")
@db_option
@click.option(
    "--ddl",
    "ddl_path",
    type=click.Path(path_type=Path),
    default=DEFAULT_DDL,
    show_default="DDL.sql at the repository root",
    help="Path to DDL file with schema definitions.",
)
def init_db(db_path: Path, ddl_path: Path) -> None:
    """Initialize a new database with the schema from DDL.sql.

    Creates all tables, indexes, and views defined in DDL.sql.
    Safe to run on existing databases (uses IF NOT EXISTS for most objects).
    """
    click.echo(f"Initializing database {db_path} with schema from {ddl_path}...")

    _maybe_apply_ddl(db_path, ddl_path)

    # Verify initialization
    conn = duckdb.connect(str(db_path))
    try:
        tables = conn.execute("SHOW TABLES").fetchall()
        table_count = len(tables)
        click.echo(f"✓ Database initialized successfully with {table_count} tables")
        if table_count > 0:
            click.echo(
                f"  Tables: {', '.join(t[0] for t in tables[:5])}"
                + (f" and {table_count - 5} more..." if table_count > 5 else "")
            )
    except Exception as e:
        click.echo(f"✗ Verification failed: {e}", err=True)
        raise
    finally:
        conn.close()


@main.command("ingest-history")
@db_option
@click.option(
    "--user-id",
    type=str,
    required=True,
    help="User id (required), e.g. alice.",
)
@click.option(
    "--history-dir",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    required=True,
    help="Directory containing Spotify JSON exports (listening_history).",
)
@click.option(
    "--apply-ddl/--no-apply-ddl",
    default=False,
    show_default=True,
    help="Apply DDL.sql to the database before ingest.",
)
@click.option(
    "--ddl",
    "ddl_path",
    type=click.Path(path_type=Path),
    default=DEFAULT_DDL,
    show_default="DDL.sql at the repository root",
    help="Path to DDL file (used with --apply-ddl).",
)
def ingest_history(
    db_path: Path,
    user_id: str,
    history_dir: Path,
    apply_ddl: bool,
    ddl_path: Path,
) -> None:
    """Load listening history JSON files into `fact_plays`.

    Example:
      slopify ingest-history --user-id <user-id> \
        --db data/db/music.db \
        --history-dir data/<user-id>/listening_history \
        --apply-ddl
    """
    if apply_ddl:
        click.echo(f"Applying DDL from {ddl_path} to {db_path}...")
        _maybe_apply_ddl(db_path, ddl_path)

    click.echo(f"Ingesting history from {history_dir} into {db_path} for user {user_id}")

    res: IngestResult = load_history_into_fact_plays(
        db_path=db_path,
        user_id=user_id,
        history_dir=history_dir,
    )

    click.echo(
        " | ".join(
            [
                f"inserted_plays={res.inserted_plays}",
                f"deduped_plays={res.deduped_plays}",
                f"inserted_tracks={res.inserted_tracks}",
                f"existing_tracks={res.existing_tracks}",
            ]
        )
    )
    if res.skipped_episodes:
        click.echo(f"Skipped {res.skipped_episodes} podcast episode row(s) (not modelled).")
    if res.skipped_rows:
        # Loud, because these rows are simply gone from the database.
        click.echo(
            f"WARNING: dropped {res.skipped_rows} row(s) with an unparseable timestamp "
            "or no Spotify track URI. Re-run with -v for details.",
            err=True,
        )


@main.command("ingest-track-metadata")
@db_option
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Optional cap on number of tracks to process.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override cache directory (defaults env SPOTIFY_API_CACHE_DIR or data/api/cache).",
)
def ingest_track_metadata(db_path: Path, limit: int | None, cache_dir: Path | None) -> None:
    """Populate ISRC, duration_ms, and explicit in one batch."""
    click.echo(
        f"Populating track metadata (isrc, duration, explicit) in {db_path}"
        + (f" (limit={limit})" if limit else "")
    )

    with _api_errors():
        counts = populate_track_metadata(
            db_path=db_path,
            cache_dir=str(cache_dir) if cache_dir else None,
            limit=limit,
        )

    click.echo(
        f"Updated isrc: {counts['isrc']} | duration_ms: {counts['duration_ms']} | "
        f"explicit: {counts['explicit']}"
    )


@main.command("ingest-track-albums")
@db_option
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Optional cap on number of tracks to process.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override cache directory (defaults env SPOTIFY_API_CACHE_DIR or data/api/cache).",
)
def ingest_track_albums(db_path: Path, limit: int | None, cache_dir: Path | None) -> None:
    """Populate dim_tracks.album_id and upsert dim_albums."""
    click.echo(
        f"Populating album_id and dim_albums in {db_path}" + (f" (limit={limit})" if limit else "")
    )

    with _api_errors():
        counts = populate_track_albums(
            db_path=db_path,
            cache_dir=str(cache_dir) if cache_dir else None,
            limit=limit,
        )

    click.echo(
        f"Inserted albums: {counts['albums_inserted']} | Tracks updated: {counts['tracks_updated']}"
    )


@main.command("ingest-track-artists")
@db_option
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Optional cap on number of tracks to process.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override cache directory (defaults env SPOTIFY_API_CACHE_DIR or data/api/cache).",
)
def ingest_track_artists(db_path: Path, limit: int | None, cache_dir: Path | None) -> None:
    """Populate dim_artists and bridge_track_artists from track metadata."""
    click.echo(
        f"Populating artists and track-artist bridges in {db_path}"
        + (f" (limit={limit})" if limit else "")
    )

    with _api_errors():
        counts = populate_track_artists(
            db_path=db_path,
            cache_dir=str(cache_dir) if cache_dir else None,
            limit=limit,
        )

    click.echo(
        f"Inserted artists: {counts['artists_inserted']} | "
        f"Bridges inserted: {counts['bridges_inserted']} | "
        f"Tracks from album cache: {counts['tracks_from_album_cache']}"
    )


@main.command("fetch-album-cache")
@db_option
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Optional cap on number of albums to fetch.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override cache directory (defaults env SPOTIFY_API_CACHE_DIR or data/api/cache).",
)
@click.option(
    "--workers",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Concurrent worker threads for API requests.",
)
def fetch_album_cache_cmd(
    db_path: Path, limit: int | None, cache_dir: Path | None, workers: int
) -> None:
    """Fetch album JSONs from Spotify into the local cache.

    Run this after `ingest-track-albums` and before
    `ingest-tracks-from-albums`, which reads the cache this command fills.
    """
    with _api_errors():
        counts = fetch_album_cache(
            db_path=db_path,
            cache_dir=str(cache_dir) if cache_dir else None,
            limit=limit,
            max_workers=workers,
        )
    click.echo(
        f"Albums in DB: {counts['albums_in_db']} | "
        f"Already cached: {counts['already_cached']} | Fetched: {counts['fetched']} | "
        f"Tracklists completed: {counts['tracklists_completed']}"
    )


@main.command("fetch-artist-cache")
@db_option
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Optional cap on number of artists to fetch.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override cache directory (defaults env SPOTIFY_API_CACHE_DIR or data/api/cache).",
)
@click.option(
    "--workers",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Concurrent worker threads for API requests.",
)
def fetch_artist_cache_cmd(
    db_path: Path, limit: int | None, cache_dir: Path | None, workers: int
) -> None:
    """Fetch artist JSONs from Spotify into the local cache.

    Run this after `ingest-track-artists` and before `ingest-artist-genres`,
    which reads the cache this command fills.
    """
    with _api_errors():
        counts = fetch_artist_cache(
            db_path=db_path,
            cache_dir=str(cache_dir) if cache_dir else None,
            limit=limit,
            max_workers=workers,
        )
    click.echo(
        f"Artists in DB: {counts['artists_in_db']} | "
        f"Already cached: {counts['already_cached']} | Fetched: {counts['fetched']}"
    )


@main.command("ingest-artist-genres")
@db_option
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Optional cap on number of artist JSON files to scan.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override cache directory (defaults env SPOTIFY_API_CACHE_DIR or data/api/cache).",
)
def ingest_artist_genres(db_path: Path, limit: int | None, cache_dir: Path | None) -> None:
    """Load artist genres from cached artist JSONs into tag_evidence."""
    counts = populate_artist_genre_evidence_from_cache(
        db_path=db_path,
        cache_dir=str(cache_dir) if cache_dir else None,
        limit=limit,
    )
    click.echo(
        f"Artists scanned: {counts['artists_scanned']} | Rows inserted: {counts['rows_inserted']}"
    )


@main.command("load-genre-taxonomy")
@db_option
@click.option(
    "--json",
    "mapping_file",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=DEFAULT_TAXONOMY,
    show_default="genre_taxonomy_results.json at the repository root",
    help="Taxonomy JSON mapping each Spotify genre tag to its parent genres.",
)
@click.option(
    "--multi-parent/--single-parent",
    default=True,
    show_default=True,
    help="Link a subgenre under every parent the taxonomy lists for it, or only the first.",
)
def load_genre_taxonomy_cmd(db_path: Path, mapping_file: Path, multi_parent: bool) -> None:
    """Load the genre taxonomy that `link-artist-genres` maps tags onto.

    Synchronizes `dim_genres`, `map_genre` and `genre_hierarchy` with the
    JSON checked in at the repository root. Re-running with the same file
    changes nothing; after the file changes, tags are re-pointed, stale
    hierarchy links are removed and genres no longer in the file are
    deactivated (never deleted).
    """
    counts = load_genre_taxonomy(
        db_path=db_path, mapping_file=mapping_file, multi_parent=multi_parent
    )
    click.echo(
        " | ".join(
            [
                f"Subgenres inserted: {counts['inserted_subgenres_level1']}",
                f"Tag mappings inserted: {counts['inserted_map_genre']}",
                f"Hierarchy links inserted: {counts['inserted_genre_hierarchy']}",
                f"Parent genres inserted: {counts['inserted_dim_genres']}",
            ]
        )
    )
    changed = {
        "Genres updated": counts["updated_genres"],
        "Genres deactivated": counts["deactivated_genres"],
        "Tag mappings re-pointed": counts["updated_map_genre"],
        "Tag mappings removed": counts["deleted_map_genre"],
        "Hierarchy links removed": counts["deleted_genre_hierarchy"],
    }
    if any(changed.values()):
        click.echo(" | ".join(f"{label}: {n}" for label, n in changed.items() if n))
        click.echo(
            "The taxonomy changed for existing genres. `link-artist-genres` only adds "
            "links, so artists keep any link made through the old mapping."
        )


@main.command("link-artist-genres")
@db_option
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Optional cap on number of artist JSON files to scan.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override cache directory (defaults env SPOTIFY_API_CACHE_DIR or data/api/cache).",
)
def link_artist_genres(db_path: Path, limit: int | None, cache_dir: Path | None) -> None:
    """Link artists to canonical genres using cached artist JSONs and map_genre."""
    counts = populate_artist_genres_from_cache(
        db_path=db_path,
        cache_dir=str(cache_dir) if cache_dir else None,
        limit=limit,
    )
    click.echo(
        " | ".join(
            [
                f"Artists scanned: {counts['artists_scanned']}",
                f"Links inserted: {counts['links_inserted']}",
                f"Unmapped tags: {counts['unmapped_tags']}",
                f"Artists missing in dim_artists: {counts['artists_missing_dim']}",
            ]
        )
    )


@main.command("ingest-tracks-from-albums")
@db_option
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Optional cap on number of album JSON files to scan.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override cache directory (defaults env SPOTIFY_API_CACHE_DIR or data/api/cache).",
)
def ingest_tracks_from_albums(db_path: Path, limit: int | None, cache_dir: Path | None) -> None:
    """Load tracks from cached album JSONs into dim_tracks."""
    counts = populate_tracks_from_cached_albums(
        db_path=db_path,
        cache_dir=str(cache_dir) if cache_dir else None,
        limit=limit,
    )
    click.echo(
        f"Albums scanned: {counts['albums_scanned']} | "
        f"Tracks inserted: {counts['tracks_inserted']} | "
        f"Tracks updated: {counts['tracks_updated']} | "
        f"Albums truncated: {counts['albums_truncated']}"
    )


@main.command("status")
@db_option
def status_cmd(db_path: Path) -> None:
    """Report what is populated in the database and what is missing.

    Exits non-zero when something needs attention, so it can gate a pipeline.
    """
    try:
        report = collect_status(db_path)
    except FileNotFoundError as e:
        raise click.ClickException(str(e)) from e

    width = max(len(c.name) for c in report.checks)
    click.echo(f"Database: {report.db_path}\n")
    for check in report.checks:
        mark = "ok  " if check.ok else "WARN"
        click.echo(f"  [{mark}] {check.name.ljust(width)}  {check.value}")

    if report.ok:
        click.echo("\nAll checks passed.")
        return

    click.echo("\nNeeds attention:")
    for check in report.problems:
        click.echo(f"  - {check.name}: {check.hint or check.value}")
    raise SystemExit(1)


@main.command("pipeline")
@db_option
@click.option(
    "--ddl",
    "ddl_path",
    type=click.Path(path_type=Path),
    default=DEFAULT_DDL,
    show_default="DDL.sql at the repository root",
    help="Schema applied first (idempotent).",
)
@click.option("--user-id", type=str, default=None, help="Ingest this user's history first.")
@click.option(
    "--history-dir",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    default=None,
    help="Spotify JSON exports for --user-id.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Override cache directory (defaults env SPOTIFY_API_CACHE_DIR or data/api/cache).",
)
@click.option(
    "--workers",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Concurrent worker threads for the fetch-* steps.",
)
@click.option(
    "--skip-api",
    is_flag=True,
    help=(
        "Make no Spotify API calls: skip every step that can reach Spotify. That "
        "includes the ingest-track-* steps, which read the cache but fetch what it lacks."
    ),
)
@click.option(
    "--taxonomy",
    "taxonomy_file",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=DEFAULT_TAXONOMY,
    show_default="genre_taxonomy_results.json at the repository root",
    help="Genre taxonomy JSON for the load-genre-taxonomy step.",
)
@click.option("--dry-run", is_flag=True, help="List the steps that would run, and stop.")
@click.pass_context
def pipeline_cmd(
    ctx: click.Context,
    db_path: Path,
    ddl_path: Path,
    user_id: str | None,
    history_dir: Path | None,
    cache_dir: Path | None,
    workers: int,
    skip_api: bool,
    taxonomy_file: Path,
    dry_run: bool,
) -> None:
    """Run the whole documented sequence, in order, then `status`.

    Applies the schema, optionally ingests one user's history, enriches
    tracks, albums and artists, fills both API caches before the steps that
    read them, loads the genre taxonomy, links genres, and finishes with the
    status report (whose exit code it returns). Every step only fills what is
    missing, so re-running is safe and cheap.
    """
    if (user_id is None) != (history_dir is None):
        raise click.UsageError("--user-id and --history-dir go together.")

    cache = {"db_path": db_path, "limit": None, "cache_dir": cache_dir}
    fetch = {**cache, "workers": workers}
    # (name, calls the Spotify API, command, its arguments)
    steps: list[tuple[str, bool, click.Command, dict]] = [
        ("init-db", False, init_db, {"db_path": db_path, "ddl_path": ddl_path}),
    ]
    if user_id is not None:
        steps.append(
            (
                "ingest-history",
                False,
                ingest_history,
                {
                    "db_path": db_path,
                    "user_id": user_id,
                    "history_dir": history_dir,
                    "apply_ddl": False,
                    "ddl_path": ddl_path,
                },
            )
        )
    steps += [
        ("ingest-track-metadata", True, ingest_track_metadata, cache),
        ("ingest-track-albums", True, ingest_track_albums, cache),
        ("fetch-album-cache", True, fetch_album_cache_cmd, fetch),
        ("ingest-tracks-from-albums", False, ingest_tracks_from_albums, cache),
        ("ingest-track-artists", True, ingest_track_artists, cache),
        ("fetch-artist-cache", True, fetch_artist_cache_cmd, fetch),
        ("ingest-artist-genres", False, ingest_artist_genres, cache),
        (
            "load-genre-taxonomy",
            False,
            load_genre_taxonomy_cmd,
            {"db_path": db_path, "mapping_file": taxonomy_file, "multi_parent": True},
        ),
        ("link-artist-genres", False, link_artist_genres, cache),
    ]
    selected = [step for step in steps if not (skip_api and step[1])]

    for number, (name, uses_api, _command, _kwargs) in enumerate(selected, 1):
        suffix = " (Spotify API)" if uses_api else ""
        click.echo(f"{number:>2}. {name}{suffix}")
    if skip_api:
        skipped = [name for name, uses_api, _c, _k in steps if uses_api]
        click.echo(f"Skipping API steps: {', '.join(skipped)}")
    if dry_run:
        click.echo("Dry run: nothing executed.")
        return

    for number, (name, _uses_api, command, kwargs) in enumerate(selected, 1):
        click.echo(f"\n==> [{number}/{len(selected)}] {name}")
        ctx.invoke(command, **kwargs)

    click.echo("\n==> status")
    ctx.invoke(status_cmd, db_path=db_path)


if __name__ == "__main__":
    main()
