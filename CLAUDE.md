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

On macOS with the checkout in iCloud Drive (Desktop & Documents), `uv run slopify` can fail with
`ModuleNotFoundError: No module named 'src'`: iCloud sets the hidden flag on the editable-install
`.pth`, which Python skips. Use `uv run python -m src.cli ...`, run `chflags -R nohidden .venv`, or
point `UV_PROJECT_ENVIRONMENT` at a directory outside iCloud.

### Testing
```bash
# Run all tests except the Selenium browser test (marker `e2e`, needs Chrome)
uv run python -m pytest tests/ -m "not e2e"

# Include it (builds its own demo DB; never touches data/db/music.db)
uv run python -m pytest tests/

# Run specific test file
uv run python -m pytest tests/test_metrics.py

# Run specific test function
uv run python -m pytest tests/test_metrics.py::test_function_name

# Optional: coverage, and the advisory type check (not in CI or pre-commit)
uv run python -m pytest tests/ -m "not e2e" --cov
uv run mypy
```

Pytest config lives in `pyproject.toml` (`--strict-markers`, so register new markers there).

### Linting and Formatting
```bash
# Run ruff linter (with autofix)
uv run ruff check --fix

# Run ruff formatter
uv run ruff format

# Pre-commit hooks (ruff + pytest -m "not e2e")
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

# Load the genre taxonomy from genre_taxonomy_results.json (tracked at the repo root)
# (must run before link-artist-genres, which maps tags through it)
uv run slopify load-genre-taxonomy --db data/db/music.db

# Link artists to canonical genres
uv run slopify link-artist-genres --db data/db/music.db

# Populate tracks from cached album data
uv run slopify ingest-tracks-from-albums --db data/db/music.db

# All of the above in order, then `status` (see `uv run slopify --help` for all 13 commands)
uv run slopify pipeline --db data/db/music.db --user-id <user-id> --history-dir data/<user>/listening_history
uv run slopify pipeline --dry-run   # list the steps; --skip-api runs only cache-reading steps
```

- Every `--db` option falls back to `MUSIC_DB`, then `data/db/music.db`. Default `--ddl` and
  taxonomy paths resolve from the repo root, so commands work from any directory.
- `--workers` (on `fetch-*` and `pipeline`) must be >= 1.
- Spotify credentials are needed only when something must actually be requested; a fully
  cached step runs without them.
- API steps that fail to fetch some IDs apply what they did fetch, then exit non-zero with a
  one-line error. Re-running retries only the failures.
- `ingest-track-metadata` targets played tracks only (those in `fact_plays`), as `status` does.
- `fetch-album-cache` pages tracklists past 50 tracks and repairs truncated cached albums;
  `--limit` counts albums still to fetch.
- `load-genre-taxonomy` syncs: re-points tags, removes stale hierarchy links and deactivates
  (never deletes) genres no longer in the file. `--multi-parent/--single-parent` (default multi).
- `tag_evidence` is provenance only; `link-artist-genres` does not read it.
- `pipeline --skip-api` also skips the `ingest-track-*` steps (they fetch what the cache lacks).

```bash
# Report what is populated and what is missing (enrichment is checked for
# played tracks only); exits non-zero if anything needs attention
uv run slopify status --db data/db/music.db
```

### Dashboard

```bash
# Run dashboard locally (DASH_DEBUG=1 for Dash debug mode; off by default)
uv run python dashboard/application.py

# Synthetic demo database (invented users/artists; safe to screenshot; --years N, default 3)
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

That is the full set of 13 objects. `init-db` is idempotent: it also drops three legacy indexes and replaces the views. Columns nothing writes are marked `unused` in `DDL.sql` (e.g. `fact_plays.ip_addr`: the export's IP address is not stored). `SEED.sql` is optional, idempotent example users; ingest creates the user rows it needs. Genre data comes from `artist_genres` only. There are no mood, `track_genres`, or pre-aggregated rollup tables (removed: no data source or writer/reader; aggregate from `fact_plays` directly).

### Data Flow

1. **Ingestion** (`src/db_ingest.py`): Loads raw Spotify JSON exports into `fact_plays` and minimal `dim_tracks`/`dim_users` records. Non-history JSON files in the folder are skipped; `offline_timestamp` is parsed, and a re-ingest backfills it on existing plays
2. **Enrichment** (`src/api/api.py`): Uses Spotify API (via spotipy) to fetch metadata; results cached in `data/api/cache/`. Order matters: `ingest-track-artists` -> `fetch-artist-cache` -> `ingest-artist-genres` -> `load-genre-taxonomy` -> `link-artist-genres`
3. **Genre taxonomy** (`src/load_genre_taxonomy.py`): Loads hierarchical genre structure with parent-child relationships
4. **Metrics** (`src/metrics/`): Computes trends, social listening patterns, and statistics
5. **Dashboard** (`dashboard/`): Dash application with callbacks, components, and layouts for visualization

### Key Modules

**src/cli.py**: CLI entry point with Click commands for database operations

**src/api/api.py**:
- `SpotifyDataCollector`: Fetches and caches track/artist/album data from Spotify API
- Functions like `populate_track_metadata()`, `populate_track_albums()`, `populate_track_artists()` populate database tables from cached API responses
- Caching goes through `src/api/cache.py` (`ApiCache`): one SQLite file, `cache.sqlite`, under the cache root, holding zlib-compressed JSON keyed by (category, id). Writes are transactional (SQLite locking also covers concurrent processes); an undecodable entry counts as a miss and is refetched; IDs Spotify cannot resolve go in a `dead` table and are not re-requested. A legacy one-file-per-ID cache is imported once per category on first use and its files are never modified

**src/load_genre_taxonomy.py**: Syncs the hierarchical genre taxonomy (`genre_taxonomy_results.json`) into `dim_genres`/`map_genre`/`genre_hierarchy`; run via `slopify load-genre-taxonomy`. `PARENT_GENRES` (23 level-0 genres, including "hip hop") is defined here and shared with `llm/`

**src/io.py**: `load_spotify_history()` reads the export's audio-history JSON files into a DataFrame (used by `db_ingest`); other JSON files in the folder are skipped

**llm/**: Offline scripts that generate the genre subgenre taxonomy via an LLM. `get_subgenre_taxonomy.py` takes `--provider --model --genres --output --resume --timeout-hours --allow-partial`. Their SDKs (`openai`, `google-genai`) are the optional `llm` extra: `uv sync --extra llm`

**scripts/bootstrap_worktree.sh**: Symlinks shared untracked paths (data, `.env`, etc.) into a new git worktree. `.venv` is linked only with `--with-venv`; `--force` replaces files, symlinks and empty directories but refuses non-empty real directories

**scripts/make_demo_db.py**: Builds a synthetic database for trying the dashboard (and the README screenshots)

**src/metrics/play_filter.py**: `build_play_filter()`, the single definition of which plays count (date bounds, December, private sessions, skipped/zero/unknown-reason plays, name and genre exclusions). It returns a `PlayFilter` (`joins`, `where`, `params`); call `.release(con)` after the query to unregister its exclusion lists. Both `get_filtered_plays` and the Social tab use it, so the tabs cannot drift apart again

**src/metrics/utils.py**: Shared helpers: `duck_connection()` (open/close or reuse a connection), `register_temp()`/`temp_views()` (register frames for a block, then unregister), `extract_track_id()` (the one track-URI parser, used by ingest too), `recording_key_sql()`/`artist_key_sql()` (entity identity), `effective_artist_genres_sql()` (the genre rows metrics count), `track_play_counts()`, `top_names_sql()`, `ARTIST_GENRE_LABELS_SQL`, and the timezone helpers (`local_bound_to_utc()` converts date bounds, not the column, so the index is used)

**src/db_ingest.py**:
- `load_history_into_fact_plays()`: Main function to load Spotify JSON exports into database
- Returns `IngestResult` with counts of inserted/deduped plays and tracks

**src/preprocessing.py**: `get_filtered_plays()`, the filtered, enriched plays DataFrame the Wrapped and Trends tabs start from

**src/metrics/metrics.py**:
- Core metrics calculations for listening patterns
- Entities are keyed by identity, not display name: recordings by the
  normalized `dim_tracks.track_isrc` (upper-cased, hyphens stripped; falling
  back to `track_id`, then title + artist) and artists by `artist_id`. ISRC is
  what makes a song released as both a single and an album track one entity.
  Ranks are dense, so genuine ties share a rank.
- Genre metrics honour `dim_genres.active` and skip a parent tag when the
  artist also has an active child tag under it
- Functions operate on pandas DataFrames loaded from database

**src/metrics/social.py**:
- Social listening metrics (e.g., group listening patterns); Venn regions are strict (disjoint)

**src/metrics/trends.py**:
- Trend analysis over time (monthly/daily aggregations)

**dashboard/application.py**:
- `create_app()`: Initializes Dash app, reads user ids and date bounds from DuckDB via `_load_layout_bounds()`; also opts DMC 3 into React 19
- Uses `dashboard.conn.get_db_connection()` to connect to database

**dashboard/conn.py**:
- `get_db_connection()`: Returns DuckDB connection (read-only by default)
- Database path from `MUSIC_DB` environment variable (default: `data/db/music.db`)
- A locked or unreadable database raises `DatabaseUnavailableError`, which the app answers with a 503

**dashboard/callbacks/**:
- `callbacks.py`: `register_callbacks()` only wires the modules below together
- `wrapped.py`, `trends.py`, `social.py`: one module per tab. Each tab builds one
  filtered `dcc.Store` and per-chart callbacks read it. Trends' `tab-2-data` holds only a
  descriptor; its frames live server-side in `TRENDS_DATA_CACHE`. Trends tables are capped at
  500 rows. Data callbacks are gated on the active `main-tabs` value
- `search.py`: typed search for every filter dropdown (one factory, one query each; at most 100 results)
- `date_range.py`: reset/preset/manual-change controls, registered once per tab
- `shell.py`: filter-panel collapse, the always-visible active-filter bar with "Reset all filters" and the `role="status"` data line, URL state (`?tab=&user=&year=` read once on load, then kept in step clientside with `history.replaceState`), tab chrome and the light/dark theme (a clientside callback in `assets/theme_clientside.js`)
- `cache.py`: thread-safe LRU caches (`TRENDS_DATA_CACHE`, `TOP_ALBUMS_CACHE`,
  `GENRE_SUNBURST_CACHE`) that copy on get/set, keyed by filter hashes plus `db_signature()` so
  a rebuilt database invalidates them; `clear_all_caches()`, `normalize_date()`
- `helpers.py`: formatting, axis labels, `empty_chart()`, and
  `register_highcharts_renderer()`, which wires an options store to its clientside chart,
  and `chart_fn()`, which names a function in the renderer's `CHART_FUNCTIONS` registry
  wherever Highcharts needs a formatter or click handler (JavaScript source is never
  sent in options or evaluated). Bar and Venn tooltips use its escaping formatters
  (`topTrackTooltip`, `topArtistTooltip`, `topAlbumTooltip`, `vennTooltip`); charts can carry
  `accessibility.description`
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
- `MUSIC_DB`: Path to DuckDB database (default: `data/db/music.db`); also the fallback for every CLI `--db`
- `SPOTIFY_API_CACHE_DIR`: Override for API cache directory (default: `data/api/cache`)
- `SPOTIFY_API_RATE_DELAY`: Minimum seconds between Spotify requests (default `1.0`; `0` disables spacing)
- `DASH_DEBUG`: `1`/`true`/`yes`/`on` runs the dashboard in Dash debug mode (off by default)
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
- Pre-commit hooks run ruff and pytest (`-m "not e2e"`). The `ruff-pre-commit` `rev` must track the ruff version in `uv.lock`
- CI runs the non-e2e suite on Python 3.10, 3.11, 3.12 and 3.13

### License

Project code is MIT (`LICENSE`). The vendored Highcharts files in `dashboard/assets/` (`highcharts.js`, `sunburst.js`, which bundles treemap, `venn.js`) are proprietary; see `THIRD_PARTY_NOTICES.md`.

### Testing Conventions

- Tests in `tests/` directory
- Use pytest for all tests
- `conftest.py` holds no fixtures (only a docstring); fixtures live in the test files that use them. The Chrome/ChromeDriver setup is in `test_application.py`, the only browser test (`@pytest.mark.e2e`), so unit-test runs do not pay for it
- Test files: `test_*.py` pattern
- CI and the pre-commit hook deselect the e2e test with `-m "not e2e"`
