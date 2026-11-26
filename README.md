# Slopify Wrapped

A tool for analyzing Spotify listening history with more detailed insights than the standard Spotify Wrapped.

## Screenshots

These use the synthetic demo database (`scripts/make_demo_db.py`); every name
in them is invented.

![Wrapped tab: top tracks and artists for a year, with the active filters always shown](docs/images/wrapped.png)

![Top albums by album score, and the two-level genre sunburst](docs/images/wrapped-albums-genres.png)

![Trends tab: monthly plays of the top genres](docs/images/trends-genres.png)

![Social tab: tracks two listeners share, with each one's rank and plays](docs/images/social.png)

## Try it without your own data

A Spotify export can take weeks to arrive. To see the dashboard first:

```bash
uv run python scripts/make_demo_db.py --db data/db/demo.db
MUSIC_DB=data/db/demo.db uv run python dashboard/application.py
```

## Installation

Requirements: [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer
(`requires-python = ">=3.10"` in `pyproject.toml`). Local development and the
`.python-version` file use Python 3.13.

```bash
git clone <this-repo-url>
cd better_spotify_wrapped
uv sync          # creates .venv and installs runtime + dev dependencies
                 # (add --extra llm only to run the taxonomy scripts in llm/)
cp .env.example .env   # then fill in your Spotify credentials
uv run slopify --help
```

If `uv run slopify` fails with `ModuleNotFoundError: No module named 'src'` on
macOS, the checkout is probably in a folder synced by iCloud Drive (Desktop &
Documents), which marks files in `.venv` as hidden; Python 3.13 skips hidden
`.pth` files, and the editable install is one. Run the CLI as
`uv run python -m src.cli ...`, clear the flag with `chflags -R nohidden .venv`,
or keep the environment outside the synced folder
(`export UV_PROJECT_ENVIRONMENT=~/.venvs/slopify` before `uv sync`).

## Configuration

Copy `.env.example` to `.env`; it documents every variable. Only the two Spotify
keys are required, and only when a step has to request something the local
cache does not already hold. Get
credentials by creating an app at the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).

| Variable | Required | Purpose |
|----------|----------|---------|
| `SPOTIFY_CLIENT_ID` | For API calls | Spotify API client ID |
| `SPOTIFY_CLIENT_SECRET` | For API calls | Spotify API client secret |
| `MUSIC_DB` | No | DuckDB path for the dashboard and every CLI `--db` (default `data/db/music.db`) |
| `SPOTIFY_API_CACHE_DIR` | No | API cache directory (default `data/api/cache`) |
| `SPOTIFY_API_RATE_DELAY` | No | Minimum seconds between API requests (default `1.0`; `0` disables spacing) |
| `DISPLAY_TIMEZONE` | No | IANA zone used to bucket plays into days/months in the dashboard (default: machine local zone; `UTC` groups by UTC days) |
| `ENVIRONMENT` | No | `local`/`dev`/`development`/`test` lets `.env` override existing environment variables |
| `DASH_DEBUG` | No | `1`/`true`/`yes`/`on` runs the dashboard in Dash debug mode (off by default) |
| `LLM_PROVIDER`, `GEMINI_MODEL`, `OPENAI_MODEL`, `GOOGLE_API_KEY`, `OPENAI_API_KEY` | No | Only for the genre taxonomy scripts in `llm/` |

## Loading a New Year's Data

Follow these steps to load a new year's Spotify listening history data into the database.

### Prerequisites

1. **Request your Spotify data export** from [Spotify Privacy Settings](https://www.spotify.com/account/privacy/). Select "Extended streaming history" to get the detailed JSON files needed.

2. **Wait for Spotify to send you the data** (can take up to 30 days, but usually arrives within a week).

3. **Extract the data** and locate the `Streaming_History_Audio_*.json` files from your export.

### Step 1: Organize Your Data

Place your Spotify JSON export files in a user-specific directory:

```
data/<user-id>/listening_history/
```

For example:
```
data/john.doe/listening_history/
├── Streaming_History_Audio_2024-2025_0.json
├── Streaming_History_Audio_2025_1.json
└── ...
```

The JSON files should follow Spotify's export format with fields like:
- `ts` - Timestamp of play
- `spotify_track_uri` - Spotify track identifier
- `ms_played` - Duration played in milliseconds
- `master_metadata_track_name` - Track name
- `master_metadata_album_artist_name` - Artist name

### Step 2: Initialize the Database (First Time Only)

If this is your first time setting up the database:

```bash
uv run slopify init-db --db data/db/music.db --ddl DDL.sql
```

### Step 3: Ingest Listening History

Load the JSON files into the database:

```bash
uv run slopify ingest-history \
  --user-id <your-user-id> \
  --history-dir data/<your-user-id>/listening_history \
  --db data/db/music.db
```

If you need to initialize the schema and ingest in one command:

```bash
uv run slopify ingest-history \
  --user-id <your-user-id> \
  --history-dir data/<your-user-id>/listening_history \
  --db data/db/music.db \
  --apply-ddl
```

**Note:** The ingestion is idempotent - duplicate plays (same user, track, and timestamp) are automatically skipped. You can safely re-run this command if you get updated exports. Other JSON files in the folder (`Userdata.json`, video history, ...) are skipped.

### Steps 2-6 in one command

`slopify pipeline` runs every step below in order and finishes with `status`
(and its exit code). It is safe to re-run; each step only fills what is missing.

```bash
uv run slopify pipeline --db data/db/music.db \
  --user-id <your-user-id> --history-dir data/<your-user-id>/listening_history
```

`--dry-run` lists the steps without running them, `--skip-api` runs only the
steps that read the local cache (it also skips the `ingest-track-*` steps, which
fetch whatever the cache lacks), and `--workers N` parallelises the two
`fetch-*` steps. The individual commands are described below.

### Step 4: Enrich Track Metadata

After ingesting the basic play history, enrich the tracks with metadata from the Spotify API. The `fetch-*-cache` commands download API responses into the local cache; the `ingest-*` commands read from that cache, so each fetch must run **before** the ingest that depends on it.

```bash
# Populate ISRC, duration, and explicit flag
uv run slopify ingest-track-metadata --db data/db/music.db

# Populate album information
uv run slopify ingest-track-albums --db data/db/music.db

# Fetch album JSONs into the cache, then load every track on those albums
uv run slopify fetch-album-cache --db data/db/music.db
uv run slopify ingest-tracks-from-albums --db data/db/music.db

# Populate artist information
uv run slopify ingest-track-artists --db data/db/music.db
```

`ingest-tracks-from-albums` lets you see all tracks from albums you've listened to, not just the ones you played. `fetch-album-cache` pages tracklists longer than 50 tracks and completes albums cached before it did.

If some requests fail, an API step still applies what it fetched, then exits non-zero with a one-line error; re-running retries only the failures.

### Step 5: Load Genre Information

```bash
# Fetch artist JSONs into the cache
uv run slopify fetch-artist-cache --db data/db/music.db

# Load artist genre evidence from the cached API responses
uv run slopify ingest-artist-genres --db data/db/music.db

# Load the genre taxonomy (genre_taxonomy_results.json, checked in at the repo root)
uv run slopify load-genre-taxonomy --db data/db/music.db

# Link artists to canonical genres
uv run slopify link-artist-genres --db data/db/music.db
```

The taxonomy maps each Spotify genre tag ("portland hip hop") to a parent genre ("rap"). `link-artist-genres` can only link tags the taxonomy knows, so it must run after `load-genre-taxonomy`; without it no artist gets a genre and `status` fails its "Genre taxonomy" check. The JSON was generated once by the script in `llm/` and you do not need to regenerate it.

### Step 6: Verify

```bash
uv run slopify status --db data/db/music.db
```

See [Verifying your setup](#verifying-your-setup).

### Complete Example

Here's a complete workflow for a new user `jane.smith`:

```bash
# 1. Create directory and copy Spotify export files
mkdir -p data/jane.smith/listening_history
cp ~/Downloads/my_spotify_data/Streaming_History_Audio_*.json data/jane.smith/listening_history/

# 2. Initialize DB and ingest history
uv run slopify init-db --db data/db/music.db --ddl DDL.sql
uv run slopify ingest-history \
  --user-id jane.smith \
  --history-dir data/jane.smith/listening_history \
  --db data/db/music.db

# 3. Enrich tracks, albums and artists (fetch-* steps fill the caches the next step reads)
uv run slopify ingest-track-metadata --db data/db/music.db && \
uv run slopify ingest-track-albums --db data/db/music.db && \
uv run slopify fetch-album-cache --db data/db/music.db && \
uv run slopify ingest-tracks-from-albums --db data/db/music.db && \
uv run slopify ingest-track-artists --db data/db/music.db

# 4. Load genre information
uv run slopify fetch-artist-cache --db data/db/music.db && \
uv run slopify ingest-artist-genres --db data/db/music.db && \
uv run slopify load-genre-taxonomy --db data/db/music.db && \
uv run slopify link-artist-genres --db data/db/music.db

# 5. Check that everything is populated
uv run slopify status --db data/db/music.db
```

### Verifying your setup

`slopify status` prints one line per check with its count and an `[ok  ]` or failing marker: schema objects, users, plays, tracks, date range, orphan plays, played tracks missing duration/ISRC/album/primary artist, artists, genre taxonomy, and genre evidence. It exits non-zero when something needs attention, so it can also gate a script or CI step:

```bash
uv run slopify status --db data/db/music.db && echo "database looks complete"
```

If a check fails, re-run the pipeline step that populates it (see the order above). Every step is safe to re-run.

### CLI Reference

Run `uv run slopify <command> --help` for full options. `--db` is accepted by every command (default: `MUSIC_DB`, else `data/db/music.db`). `--workers` must be at least 1.

| Command | Description | `--limit` | `--cache-dir` |
|---------|-------------|:---------:|:-------------:|
| `slopify init-db` | Initialize database schema from DDL.sql (`--ddl`) | no | no |
| `slopify ingest-history` | Load listening history JSON into fact_plays (`--user-id`, `--history-dir`, `--apply-ddl`, `--ddl`) | no | no |
| `slopify ingest-track-metadata` | Populate ISRC, duration_ms, explicit in one batch | yes | yes |
| `slopify ingest-track-albums` | Populate dim_tracks.album_id and dim_albums | yes | yes |
| `slopify fetch-album-cache` | Fetch album JSONs from Spotify into the cache (`--workers`) | yes | yes |
| `slopify ingest-tracks-from-albums` | Load tracks from cached album JSONs into dim_tracks | yes | yes |
| `slopify ingest-track-artists` | Populate dim_artists and bridge_track_artists | yes | yes |
| `slopify fetch-artist-cache` | Fetch artist JSONs from Spotify into the cache (`--workers`) | yes | yes |
| `slopify ingest-artist-genres` | Load artist genre evidence from cached artist JSONs | yes | yes |
| `slopify load-genre-taxonomy` | Sync the genre taxonomy into dim_genres, map_genre and genre_hierarchy; genres dropped from the file are deactivated (`--json`, `--multi-parent/--single-parent`) | no | no |
| `slopify link-artist-genres` | Link artists to canonical genres | yes | yes |
| `slopify status` | Report what is populated and what is missing; non-zero exit if attention needed | no | no |
| `slopify pipeline` | Run steps 2-6 in order, then `status` (`--ddl`, `--user-id`, `--history-dir`, `--workers`, `--skip-api`, `--taxonomy`, `--dry-run`) | no | yes |

Global option: `-v`/`-vv` for more log output.

### The API cache

Spotify responses are cached in a single SQLite file, `data/api/cache/cache.sqlite`
(zlib-compressed JSON, about a sixth of the size of the raw responses), so
re-running a step never re-requests what it already has. IDs Spotify cannot
resolve are remembered there too and not requested again. A cache from before
this layout, with one JSON file per ID under `tracks/`, `artists/` and `albums/`,
is imported automatically the first time each category is used (a few minutes
for ~600k files). Those old files are left untouched; once a command has run,
they can be deleted.

## Running the Dashboard

```bash
uv run python dashboard/application.py
```

The dashboard runs at http://localhost:8050 by default.
Set `DASH_DEBUG=1` for Dash debug mode.

## Development

```bash
uv run python -m pytest tests/ -m "not e2e"   # what CI and pre-commit run
uv run python -m pytest tests/                # also the Selenium test (needs Chrome)
uv run ruff check --fix && uv run ruff format
```

## License

The project's code is MIT (`LICENSE`). The Highcharts files in `dashboard/assets/`
(`highcharts.js`, `sunburst.js`, `venn.js`) are proprietary Highsoft software, not
covered by that license; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
