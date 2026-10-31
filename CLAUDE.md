# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Slopify Wrapped is a tool for analyzing Spotify listening history with more detailed insights than the standard Spotify Wrapped. The project consists of:

1. **Data ingestion pipeline**: Loads Spotify listening history JSON exports into a normalized DuckDB database
2. **Spotify API integration**: Fetches track metadata, artist info, album details, and genres with local caching
3. **Metrics calculation**: Computes listening trends, social listening patterns, and genre analysis
4. **Interactive dashboard**: Dash web application for visualizing listening patterns over time

## Development Commands

### Environment Setup
```bash
# Install dependencies using uv (recommended)
uv sync

# Run with uv
uv run <command>
```

### Testing
```bash
# Run all tests
uv run python -m pytest tests/

# Run specific test file
uv run python -m pytest tests/test_metrics.py

# Run specific test function
uv run python -m pytest tests/test_metrics.py::test_function_name

# Run with verbose output
uv run python -m pytest tests/ -v
```

### Linting and Formatting
```bash
# Run ruff linter (with autofix)
uv run ruff check --fix

# Run ruff formatter
uv run ruff format

# Pre-commit hooks (linting + pytest, excluding test_app_starts)
pre-commit run --all-files
```

### CLI Commands

The project provides a `slopify` CLI tool (defined in src/cli.py):

```bash
# Initialize database schema
uv run slopify init-db --db data/db/music.db --ddl DDL.sql

# Ingest listening history from Spotify export JSON files
uv run slopify ingest-history --user-id <user-id> --history-dir data/<user>/listening_history --db data/db/music.db --apply-ddl

# Populate track metadata (ISRC, duration, explicit flag)
uv run slopify ingest-track-metadata --db data/db/music.db

# Populate album information
uv run slopify ingest-track-albums --db data/db/music.db

# Populate artist information and bridge tables
uv run slopify ingest-track-artists --db data/db/music.db

# Fetch artist JSONs from Spotify into the local cache
# (must run after ingest-track-artists and before ingest-artist-genres)
uv run slopify fetch-artist-cache --db data/db/music.db

# Fetch album JSONs into the local cache
# (must run after ingest-track-albums and before ingest-tracks-from-albums)
uv run slopify fetch-album-cache --db data/db/music.db

# Load artist genre evidence from cache
uv run slopify ingest-artist-genres --db data/db/music.db

# Link artists to canonical genres
uv run slopify link-artist-genres --db data/db/music.db

# Populate tracks from cached album data
uv run slopify ingest-tracks-from-albums --db data/db/music.db

# All of the above in order, then `status` (see `uv run slopify --help` for all 12 commands)
uv run slopify pipeline --db data/db/music.db --user-id <user-id> --history-dir data/<user>/listening_history
uv run slopify pipeline --dry-run   # list the steps; --skip-api runs only cache-reading steps
```

```bash
# Report what is populated and what is missing; exits non-zero if
# anything needs attention, so it can gate a pipeline
uv run slopify status --db data/db/music.db
```

### Dashboard

```bash
# Run dashboard locally
uv run python dashboard/application.py

# Synthetic demo database (invented users/artists; safe to screenshot)
uv run python scripts/make_demo_db.py --db data/db/demo.db
MUSIC_DB=data/db/demo.db uv run python dashboard/application.py
```

The dashboard runs on http://localhost:8050 by default.

## Architecture

### Database Schema (DuckDB)

The project uses a normalized DuckDB schema defined in `DDL.sql`:

- **Dimension tables**: `dim_users`, `dim_tracks`, `dim_albums`, `dim_artists`, `dim_genres`
- **Fact table**: `fact_plays` (listening history events)
- **Bridge tables**: `bridge_track_artists` (handles features, remixers with role field)
- **Genre mapping**: `tag_evidence` (raw tags from APIs), `map_genre` (mapping to canonical IDs)
- **Relationship tables**: `artist_genres`, `genre_hierarchy`
- **Views**: `v_primary_artist_per_track`, `v_plays_enriched` (denormalized plays with track/album/artist)

That is the full set of 13 objects. Genre data comes from `artist_genres` only. There are no mood, `track_genres`, or pre-aggregated rollup tables (removed: no data source or writer/reader; aggregate from `fact_plays` directly).

### Data Flow

1. **Ingestion** (`src/db_ingest.py`): Loads raw Spotify JSON exports into `fact_plays` and minimal `dim_tracks`/`dim_users` records
2. **Enrichment** (`src/api/api.py`): Uses Spotify API (via spotipy) to fetch metadata; results cached in `data/api/cache/`. Order matters: `ingest-track-artists` -> `fetch-artist-cache` -> `ingest-artist-genres` -> `link-artist-genres`
3. **Genre taxonomy** (`src/load_genre_taxonomy.py`): Loads hierarchical genre structure with parent-child relationships
4. **Metrics** (`src/metrics/`): Computes trends, social listening patterns, and statistics
5. **Dashboard** (`dashboard/`): Dash application with callbacks, components, and layouts for visualization

### Key Modules

**src/cli.py**: CLI entry point with Click commands for database operations

**src/api/api.py**:
- `SpotifyDataCollector`: Fetches and caches track/artist/album data from Spotify API
- Functions like `populate_track_metadata()`, `populate_track_albums()`, `populate_track_artists()` populate database tables from cached API responses
- Caching goes through `src/api/cache.py` (`ApiCache`): one SQLite file, `cache.sqlite`, under the cache root, holding zlib-compressed JSON keyed by (category, id). Writes are transactional (SQLite locking also covers concurrent processes); an undecodable entry counts as a miss and is refetched; IDs Spotify cannot resolve go in a `dead` table and are not re-requested. A legacy one-file-per-ID cache is imported once per category on first use and its files are never modified

**src/load_genre_taxonomy.py**: Loads the hierarchical genre taxonomy into `dim_genres`/`genre_hierarchy`

**src/io.py**: `load_spotify_history()` reads raw export JSON into a DataFrame (legacy path)

**src/wrapped.py**: Standalone script that exports top played tracks per year to Excel (legacy)

**llm/**: Offline scripts that generate the genre subgenre taxonomy via an LLM (`get_subgenre_taxonomy.py`). Their SDKs (`openai`, `google-genai`) are the optional `llm` extra: `uv sync --extra llm`

**scripts/bootstrap_worktree.sh**: Symlinks shared untracked paths (data, `.env`, etc.) into a new git worktree

**scripts/make_demo_db.py**: Builds a synthetic database for trying the dashboard (and the README screenshots)

**src/metrics/play_filter.py**: `build_play_filter()`, the single definition of which plays count (date bounds, December, private sessions, skipped/zero/unknown-reason plays, name and genre exclusions). Both `get_filtered_plays` and the Social tab use it, so the tabs cannot drift apart again

**src/metrics/utils.py**: Shared helpers: `duck_connection()` (open/close or reuse a connection), `register_temp()`, `extract_track_id()` (the one track-URI parser, used by ingest too), `track_play_counts()`, `top_names_sql()`, `ARTIST_GENRE_LABELS_SQL`, and the timezone helpers

**src/db_ingest.py**:
- `load_history_into_fact_plays()`: Main function to load Spotify JSON exports into database
- Returns `IngestResult` with counts of inserted/deduped plays and tracks

**src/preprocessing.py**:
- Legacy data preparation utilities (now partially superseded by DB-backed approach)
- `add_api_data()`: Merges API data with listening history DataFrames

**src/metrics/metrics.py**:
- Core metrics calculations for listening patterns
- Entities are keyed by identity, not display name: recordings by
  `dim_tracks.track_isrc` (falling back to `track_id`, then the title) and
  artists by `artist_id`. ISRC is what makes a song released as both a
  single and an album track one entity. Ranks are dense, so genuine ties
  share a rank.
- Functions operate on pandas DataFrames loaded from database

**src/metrics/social.py**:
- Social listening metrics (e.g., group listening patterns)

**src/metrics/trends.py**:
- Trend analysis over time (monthly/daily aggregations)

**dashboard/application.py**:
- `create_app()`: Initializes Dash app, reads user ids and date bounds from DuckDB via `_load_layout_bounds()`; also opts DMC 3 into React 19
- Uses `dashboard.conn.get_db_connection()` to connect to database

**dashboard/conn.py**:
- `get_db_connection()`: Returns DuckDB connection (read-only by default)
- Database path from `MUSIC_DB` environment variable (default: `data/db/music.db`)

**dashboard/callbacks/**:
- `callbacks.py`: `register_callbacks()` only wires the modules below together
- `wrapped.py`, `trends.py`, `social.py`: one module per tab. Each tab builds one
  filtered `dcc.Store` and per-chart callbacks read it
- `search.py`: typed search for every filter dropdown (one factory, one query each)
- `date_range.py`: reset/preset/manual-change controls, registered once per tab
- `shell.py`: filter-panel collapse, the always-visible active-filter bar with "Reset all filters" and the `role="status"` data line, URL state (`?tab=&user=&year=` read once on load, then kept in step), tab chrome and the light/dark theme
- `cache.py`: thread-safe LRU caches and their filter-hash keys
- `helpers.py`: formatting, axis labels, `empty_chart()`, and
  `register_highcharts_renderer()`, which wires an options store to its clientside chart
- Server callbacks emit light-theme Highcharts options; the clientside renderer
  (`assets/highcharts_renderer.js`) merges the active theme over them, so
  `theme-store` is never a server-callback input

**dashboard/components/**:
- UI components (filters, graphs, stats cards)

**dashboard/layouts/layouts.py**:
- Page layouts and tab structures

### Environment Variables

The project uses a `.env` file with the following keys:

- `SPOTIFY_CLIENT_ID`: Spotify API client ID (required for API calls)
- `SPOTIFY_CLIENT_SECRET`: Spotify API client secret (required for API calls)
- `DATA_DIR`: Optional, legacy only. Base directory for user data (e.g., `data/ben.greenawald`), read by `src/wrapped.py`. The `ingest-*` commands do not need it.
- `MUSIC_DB`: Path to DuckDB database (default: `data/db/music.db`)
- `SPOTIFY_API_CACHE_DIR`: Override for API cache directory (default: `data/api/cache`)
- `DISPLAY_TIMEZONE`: IANA zone used to bucket plays by day/month (default: the
  machine's local zone; `UTC` groups by UTC days). `fact_plays.played_at` is
  stored as naive UTC and converted at query time in `get_filtered_plays` and
  `social.py`, so all tabs share one basis.
- `ENVIRONMENT`: set to "local", "dev", "development", or "test" to let `.env` override existing environment variables. Applied consistently in `dashboard/application.py`, `dashboard/conn.py` and `src/api/api.py`, so a shell variable wins over `.env` unless you opt in

### API Caching

Spotify API responses are cached in `data/api/cache/cache.sqlite` (`src/api/cache.py`): tables `items` (category `tracks`/`artists`/`albums`, id, zlib-compressed JSON payload), `dead` (IDs Spotify cannot resolve; never re-requested) and `imported`. Populate commands stream a category with `iter_cached()`. An older cache of one JSON file per ID in `tracks/`, `artists/`, `albums/` (with `_dead/` markers) is imported automatically the first time each category is used; the files are left in place and can be deleted afterwards.

### Code Style

- Python 3.10+ (uses modern type hints like `str | None`)
- Ruff for linting and formatting (config in `ruff.toml`)
- Line length: 100 characters
- Double quotes for strings
- Type hints required (uses `from __future__ import annotations`)
- Pre-commit hooks run ruff and pytest (excluding `test_app_starts`)

### Testing Conventions

- Tests in `tests/` directory
- Use pytest for all tests
- `conftest.py` holds shared fixtures; the Chrome/ChromeDriver setup lives in `test_application.py`, the only browser test, so unit-test runs do not pay for it
- Test files: `test_*.py` pattern
- Pre-commit hook runs tests but skips `test_app_starts` (slow integration test)
