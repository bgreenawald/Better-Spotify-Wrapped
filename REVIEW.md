# Consolidated Code Review: `better_spotify_wrapped`

**Date:** 2026-11-26  
**Scope:** Full-repository review of `src/`, `dashboard/`, `DDL.sql`, `SEED.sql`, `llm/`, `scripts/`, `tests/`, `.github/workflows/`, configuration, and documentation.  
**Methodology:** Independent code-level and empirical verification consolidating findings from two prior reviews (`GEMINI_REVIEW.md` and `CLAUDE_REVIEW.md`), with exact line citations verified against the current working tree and read-only checks against `data/db/music.db`.

---

## Verification & Health Snapshot

| Check | Result | Notes |
|---|---|---|
| **Linting (`uv run ruff check .`)** | Pass | `All checks passed!` (`ruff 0.17.3`) |
| **Formatting (`uv run ruff format --check .`)** | Pass | `56 files already formatted` |
| **Test suite (`uv run python -m pytest tests/ -m "not e2e"`)** | 202 passed, 4 warnings (18.87s) | `test_app_starts` lacks an `e2e` marker so it still runs against `data/db/music.db`; 12.02s is unmocked `time.sleep` in 3 `test_api_cache.py` tests |
| **CLI entry point (`uv run slopify --help`)** | Fails locally | `ModuleNotFoundError: No module named 'src'` (macOS/iCloud `hidden` flag on editable `.pth`); `uv run python -m src.cli --help` succeeds |
| **Git working tree** | 19 modified, 1 deleted, 1 untracked | `CODE_REVIEW.md` deleted; `genre_taxonomy_results.json` is untracked (`??`); no personal data/DB/`.env` files tracked; 46 non-script tracked files have mode `100755` |
| **Local DB (`data/db/music.db`)** | Schema drift | Still has legacy `idx_dim_tracks_album` and is missing all three `idx_fact_plays_*` indexes from `DDL.sql`; `slopify init-db` has not been re-applied |

---

## High Priority Findings

### CI, Repository & Test Blockers

#### H1. `genre_taxonomy_results.json` is untracked (`??`), breaking CI and fresh clones
- **Locations:** `.gitignore:86`, `README.md:177`, `CLAUDE.md:83`, `src/cli.py:446, 459-461, 631-634`, `tests/test_cli_init_db.py:156-198, 238-248`
- **Problem:** `.gitignore` was updated to unignore `genre_taxonomy_results.json`, and docs, CLI defaults (`exists=True`), and `test_checked_in_taxonomy_loads` / `pipeline` tests treat it as checked in. Because the file is currently untracked (`??`), committing without adding it breaks `load-genre-taxonomy`, `pipeline`, and CI on fresh clones.
- **Fix:** `git add genre_taxonomy_results.json` in the same commit as `.gitignore` (or package it as package data loaded via `importlib.resources`).

#### H2. CI Python matrix runs Python 3.13 on every leg
- **Locations:** `.github/workflows/ci.yml:14, 25-29`, `.python-version:1`
- **Problem:** The workflow defines `python-version: ["3.10", "3.11", "3.12", "3.13"]` and runs `uv python install ${{ matrix.python-version }}`, but never sets `UV_PYTHON` or passes `--python` to `uv sync`/`uv run`. Because `.python-version` pins `3.13`, all four matrix jobs execute on Python 3.13.
- **Fix:** Set `env: UV_PYTHON: ${{ matrix.python-version }}` on the test job (or pass `--python ${{ matrix.python-version }}` to `uv sync` and `uv run`).

#### H3. `test_app_starts` couples to the real local DB, fails on clean checkouts, and skips in CI
- **Locations:** `tests/test_application.py:46-58`, `dashboard/conn.py:25, 36`
- **Problem:** `create_app()` opens `data/db/music.db` without `MUSIC_DB` isolation. On a fresh checkout without a personal DB, `pytest tests/` fails with `OSError`. Locally, running it against the real DB triggers `PytestUnhandledThreadExceptionWarning` (`SystemExit` in Werkzeug worker threads on teardown). Because it is skipped whenever `CI` is set, CI has zero coverage of `create_app()`, `create_layout()`, or `register_callbacks()`.
- **Fix:** Build a small temporary DuckDB in `tmp_path` (e.g. via `scripts.make_demo_db.build` or a minimal fixture) and `monkeypatch.setenv("MUSIC_DB", str(db))`. Mark the Selenium test `@pytest.mark.e2e` and add a fast non-browser `create_app()` smoke test that runs in CI.

---

### Metrics & Data Correctness

#### H4. Parent and child genre tags are both counted for the same play
- **Locations:** `src/api/api.py:1371-1387` (`link_artist_genres`), `src/metrics/metrics.py:429-437` (`get_top_artist_genres`), `src/metrics/metrics.py:497-513` (`get_genre_sunburst_rows`), `src/metrics/trends.py:196-205` (`get_genre_trends`)
- **Problem:** `link_artist_genres` attaches *both* the level-0 parent (via `map_genre`) and the level-1 child (via `dim_genres`) to every artist with a mapped subgenre. On `data/db/music.db`, **19,801 of 19,963** tagged artists carry both a child and its parent. Metric queries treat every row in `artist_genres` as independent:
  - In `get_genre_sunburst_rows`, `UNION ALL` emits `(parent, parent || ' (direct)')` for every level-0 tag without excluding artists who already have a level-1 child under that parent, roughly doubling each parent ring's total.
  - In `get_top_artist_genres` and `get_genre_trends`, nearly half of all genre play counts are duplicate level-0 parent counts alongside their children.
- **Fix:** In genre metric queries, include a level-0 tag for an artist only when that artist has no level-1 tag under that parent (or normalize at query/link time with a shared SQL CTE). Update `test_sunburst_wedges` to cover an artist carrying both a parent and its child.

#### H5. Social Venn `*_only` lists contain shared items and contradict `totals`
- **Locations:** `src/metrics/social.py:349-409` (2 users), `src/metrics/social.py:414-510` (3 users)
- **Problem:** `totals[f"{u}_only"]` computes strict set differences (`len(s1 - s2)` / `len(s1 - s2 - s3)`), but `regions[f"{u}_only"]` excludes only the top-`CONSIDER_LIMITS[mode]` (250 tracks / 100 artists / 50 genres) intersection picks. Any shared item outside top-K leaks into both users' `*_only` lists—even when `totals[f"{u}_only"] == 0`. In 3-user mode, pairwise regions strictly exclude the 3rd user, while `*_only` excludes only top-K subsets, allowing a 3-way shared item outside top-K to appear in all three `*_only` lists simultaneously.
- **Fix:** Filter `*_only` against the strict complement (`entity_sets[u] - other_sets`), matching `totals` and guaranteeing disjoint Venn regions.

#### H6. 3-user Social Venn omits the 3-way intersection slice
- **Locations:** `dashboard/callbacks/social.py:143, 150-170, 252-253`
- **Problem:** `inter_123` is computed at L143 and click handling at L252-253 expects `name_key = f"{u1}_{u2}_{u3}"`, but `series_data` appends only 6 entries (3 singles + 3 pairs) and never appends the 7th 3-set entry `{"sets": [lbl(u1), lbl(u2), lbl(u3)], "value": inter_123, "name_key": f"{u1}_{u2}_{u3}"}`. The all-three-users region can never be rendered or selected.
- **Fix:** Append the 3-way intersection entry to `series_data` when `len(users) == 3`, and disambiguate `sets` labels if two users share a `display_name`.

#### H7. Taxonomy `"hip hop"` mismatch silently drops 15 subgenres into `"other"`
- **Locations:** `src/load_genre_taxonomy.py:11-34` vs `llm/get_subgenre_taxonomy.py:12-36`
- **Problem:** `llm/get_subgenre_taxonomy.py` defines 23 `PARENT_GENRES` including `"hip hop"`, whereas `src/load_genre_taxonomy.py` defines 22 and omits `"hip hop"`. Verified empirically against `genre_taxonomy_results.json`: **15 tags** mapped solely to `["hip hop"]` (e.g., `brockton hip hop`, `czsk hip hop`, `atlantic canada hip hop`, `estonian hip hop`, `australian underground hip hop`) fall through to `"other"`.
- **Fix:** Share a single `PARENT_GENRES` constant (or add `"hip hop"` to `src/load_genre_taxonomy.py`) and add a parity test.

---

### Dashboard Performance, Stability & Security

#### H8. Trends tab ships multi-megabyte DataFrames to the browser and back, and inactive tabs run queries
- **Locations:** `dashboard/callbacks/trends.py:92-122, 224-315, 445-605`, `dashboard/layouts/layouts.py:165-184`, `dashboard/callbacks/wrapped.py:98-110`, `dashboard/callbacks/social.py:20-35`
- **Problem:** `update_tab_2_data` calls `get_most_played_artists` and `get_most_played_tracks` without `limit` and serializes the entire monthly + overall DataFrames into browser `dcc.Store(id="tab-2-data")` (up to ~3.5 MB for genres, ~6 MB for artists, ~19.4 MB for tracks on full history), which every chart callback re-uploads on every UI tweak and renders into a multi-thousand-row `DataTable`. Furthermore, all three tabs are mounted simultaneously and none of `update_tab_1_data`, `update_tab_2_data`, or `compute_social_data` gate on `main-tabs`, so any global filter change triggers DuckDB queries for inactive tabs too.
- **Fix:** Store heavy Trends DataFrames in server-side LRU caches (putting only lightweight cache keys/metadata in `tab-2-data`, or capping rows/using top-N + server-side pagination), and short-circuit data callbacks when their tab is not active.

#### H9. Highcharts double-loading triggers Error #16; stale charts/state & empty-DB crashes degrade UX
- **Locations:** `dashboard/application.py:114-119`, `dashboard/assets/highcharts_renderer.js:7-16, 31-54, 206-211, 244-272, 295-336`, `dashboard/components/filters.py:290-294`, `dashboard/callbacks/date_range.py:30-43`, `dashboard/conn.py:29-31, 48-53`
- **Problems:**
  1. **Double-loading (Error #16):** `Dash(...)` does not set `assets_ignore`, so Dash auto-loads `highcharts.js`, `sunburst.js`, `treemap.js`, and `venn.js`. On first clientside callback, `ensureHighchartsLoaded()` sees `loaded === false` and injects them a second time, triggering `Highcharts error #16: Highcharts already defined in the page`. If loading fails or times out, `queue` is never cleared. `treemap.js` is also redundant (already bundled inside `sunburst.js`).
  2. **Empty-DB / `:memory:` crashes:** When `fact_plays` is empty, `min_ts`/`max_ts` are `pd.NaT`; `create_year_range_filter` (`filters.py:290-294`) lacks the `pd.isna` guard that `create_social_date_range_filter` has, and `_as_date(NaT)` (`date_range.py:30-43`) raises `TypeError`. `dashboard/conn.py` explicitly allows `MUSIC_DB=":memory:"` but unconditionally connects with `read_only=True`, raising `duckdb.InvalidInputException`. Uncaught `duckdb.IOException` (DB write-locked during ETL) surfaces as raw 500s.
  3. **Stale UI state:** `renderChart` (`L206`) and `render_venn` (`L244`) return on `!options` before calling `destroyChart` (and `render_venn` swallows errors in `catch (e) {}`), leaving old charts visible; `#album-track-details` / `window.__SELECTED_ALBUM` are never cleared on filter change; `social-selected-region` is never reset when users change (falling through to a misleading intersection heading + `"No items in this region"`); `_register_search` uses `prevent_initial_call=True` on `options=[]` persisted dropdowns so persisted filter tags disappear visually after reload.
- **Fix:** Add `assets_ignore` (or rely purely on Dash asset load order), remove `treemap.js`, drain `queue` on error; guard `NaT` bounds with `PreventUpdate` and `read_only=(db_path != ":memory:")`; destroy charts before returning on `!options`, clear `#album-track-details` and `social-selected-region` on upstream changes, and hydrate persisted search dropdown options on load.

---

## Medium Priority Findings

### Metrics & Query Architecture

#### M1. Album edition merging fails on suffixed track titles & `albums.py` clustering edge cases
- **Locations:** `src/metrics/metrics.py:324-351`, `src/metrics/albums.py:178, 197-204, 259-261`
- **Problem:** `get_top_albums` unions clustered album editions by exact raw `track_name`. Edition suffixes (`"(Taylor's Version)"`, `"- Remastered 2009"`) prevent matching, adding 0-play entries to `total_tracks` and crushing `album_score` below the plain edition's score. In `albums.py`, `_ROMAN` matches tokens like `"mix"`, `"cd"`, `"dc"`, `"m"`, `"d"` (breaking `"good kid, m.A.A.d city"` matching), and `by_artist` groups all empty/`None` artists into `""` without lowercasing/trimming.
- **Fix:** Match tracks across editions via normalized ISRC first, then normalized track title (stripping edition suffixes + casefolding), or score as `max(merged, best_single_edition)`. Tighten `_ROMAN` matching and normalize/isolate missing artist keys.

#### M2. ISRC identity keys are not normalized for case or hyphenation
- **Locations:** `src/metrics/metrics.py:100, 585`, `src/metrics/trends.py:76`, `src/metrics/social.py:63`
- **Problem:** The recording-key expression is duplicated 4 times and only applies `TRIM(track_isrc)`. Verified on `data/db/music.db`: **239 ISRCs** appear with multiple case/hyphen spellings (e.g., `USCGH0941508` vs `uscgh0941508`), splitting recordings across rows and making shared songs look unshared in Social.
- **Fix:** Centralize one helper emitting `UPPER(REPLACE(TRIM(track_isrc), '-', ''))` (or normalize at ingest).

#### M3. Display-name keying mismatches & independent `MODE()` synthesis
- **Locations:** `src/metrics/trends.py:304-330, 398-412`, `src/metrics/metrics.py:100-101, 121-123, 585-598, 603-604, 709-717`, `dashboard/components/stats.py:55-56`
- **Problem:**
  - `get_artist_trends`, `get_track_trends`, `get_playcount_by_day`, and `stats.py` key by raw display names while `get_most_played_*` key by ISRC / `artist_id` (and `update_track_trends_graph` then joins on `"Title - Artist"` using `.mean()` at `trends.py:604`, under-ranking multi-ISRC titles).
  - `get_most_played_tracks` and `get_most_played_artists` select `MODE(track_name)`, `MODE(artist)`, and `MODE(artist_id)` independently, which can synthesize a non-existent tuple across multi-release ISRCs and miss the genre merge at `metrics.py:173-177`.
  - `recording_key` falls back to bare `track_name` without artist (merging unrelated `"Intro"`/`"Home"` tracks); `get_most_played_artists` leaves `keyed.artist_id` untrimmed (`:597`) while trimming `aid` (`:624`), and collapses all-NULL rows into `'name:'`.
- **Fix:** Propagate `recording_key`/`artist_key` through trends and daily metrics; select representative display columns atomically (`ARG_MAX` or `MODE` on a struct); include artist in the fallback recording key and trim `artist_id` consistently.

#### M4. SQL `NOT IN` three-valued logic bug, empty-iterator crash & bare-name exclusions
- **Locations:** `src/metrics/play_filter.py:136-163`, `src/metrics/utils.py:122-136`
- **Problem:**
  1. `play_filter.py:143` uses `LOWER(COALESCE({column}, '')) NOT IN (SELECT LOWER(val) FROM {rel})`. If any element in `excluded_tracks`/`excluded_artists`/`excluded_albums` is `None`/`NaN`, `NOT IN` evaluates to `UNKNOWN` for every row and silently drops all plays. *(Note: `excluded_genres` at `:155, 162` uses `NOT EXISTS (... IN ...)`, so a mixed list with `None` does not drop all plays, though `[None]` alone can fail DuckDB `LOWER(val)` typing.)*
  2. `register_list_param` (`utils.py:134`) checks `if not values:`, which is truthy for an empty generator/iterator and registers a `float64` empty DataFrame, crashing `LOWER(val)` with `BinderException`.
  3. Exclusions match bare display names (excluding `"Intro"` removes every artist's track of that name), and missing genre tables silently skip `excluded_genres` with no warning log.
- **Fix:** Materialize and drop `None`/blank entries in `register_list_param` (`dtype="string"`), rewrite `:143` with `NOT EXISTS`, log a warning when genre tables are absent, and consider ID-backed exclusion dropdown values.

#### M5. Empty DataFrame schema mismatches, `.drop_duplicates` fan-out & all-NaN DuckDB binds
- **Locations:** `src/metrics/metrics.py:60-71, 75-82, 157-177, 378-381, 550-571, 647-660`, `src/metrics/trends.py:54-70`, `src/metrics/utils.py:150-151`
- **Problem:**
  - Empty returns omit `"rank"` (`get_most_played_tracks`, `get_most_played_artists`), omit `"plays"`/`"avg_completion_pct"` (`get_listening_time_by_month`), or return a 0-column frame (`get_top_albums` when all candidates fail `is_album_sized`).
  - `metrics.py:157-177` and `:647-660` call `.drop_duplicates(subset=[..., "artist_id"])` *before* `fillna("")`, duplicating rows on merge when both `None` and `""` appear.
  - `with_track_id` (`utils.py:150-151`) and `get_listening_time_by_month` (`trends.py:68-70`) construct missing string columns as untyped `float64`/`object` all-NaN/None columns, risking DuckDB `VARCHAR` bind errors; `get_most_played_tracks`/`artists` raise `KeyError` when `artist_id` is absent.
- **Fix:** Share schema constants for empty frames, normalize `artist_id` before `.drop_duplicates`, and create missing string columns with `dtype="string"`.

#### M6. Social joins raw `bridge_track_artists` instead of `v_primary_artist_per_track`
- **Locations:** `src/metrics/social.py:97, 120, 283`, `src/metrics/play_filter.py:28-34, 138-143`
- **Problem:** Schema `PRIMARY KEY (track_id, artist_id, role)` permits multiple `role = 'primary'` rows per track, and `play_filter.py:28-30` explicitly warns that joining the raw bridge fans out plays. While `populate_track_artists` currently writes at most 1 primary artist per track (verified: **0** multi-primary tracks in `data/db/music.db`), joining the raw bridge is a latent double-counting and `excluded_artists`-bypass bug if multi-primary rows are ever loaded.
- **Fix:** Join `v_primary_artist_per_track` in `social.py` (`_ranks_sql` and `gar_sql`).

#### M7. `dim_genres.active` ignored across metric & filter queries
- **Locations:** `src/metrics/metrics.py:435, 500, 508`, `src/metrics/trends.py:203`, `src/metrics/social.py:125, 292`, `src/metrics/play_filter.py:152, 159`
- **Problem:** Only `ARTIST_GENRE_LABELS_SQL` (`utils.py:23, 34`) and `api.py:1330` filter `COALESCE(g.active, TRUE)`. Deactivating a genre in `dim_genres` has no effect on top genres, sunburst, trends, social, or genre exclusions.
- **Fix:** Add `AND COALESCE(g.active, TRUE)` consistently across all `dim_genres` joins.

#### M8. Non-sargable timezone filter, tz-aware bound mismatch & SQL/Python performance bottlenecks
- **Locations:** `src/metrics/play_filter.py:33-34, 55-62, 114-121`, `src/metrics/utils.py:104-136, 214-241, 295`, `src/metrics/social.py:210-215, 307-384, 427-515`, `DDL.sql:191-192`
- **Problems:**
  - `local_ts_sql` wraps `p.played_at` in `AT TIME ZONE`, preventing `idx_fact_plays_user_time` pruning; tz-aware input bounds bind as `TIMESTAMPTZ` against naive `TIMESTAMP` using the session TZ instead of `DISPLAY_TIMEZONE`; invalid date strings silently coerce to `None`.
  - `_BASE_JOINS` and `v_plays_enriched` redundantly re-join `dim_artists` even though `v_primary_artist_per_track` already exposes `artist_name`.
  - `social.py` executes the full `base` CTE 2–3× per call and runs O(K·N) per-row DataFrame filters/sorts + `_top_artists_for_genre` for up to 250 items per region before slicing to `limit_per_region` (10) at `:513-515`.
  - `register_temp` / `register_list_param` (`utils.py`) register fixed global temp view names without ever unregistering them.
- **Fix:** Convert local date bounds to naive UTC in Python for sargable `p.played_at >= ? AND p.played_at < ?`; drop redundant `dim_artists` joins; pre-index `social.py` rows in O(N) dicts and materialize details only for `limit_per_region`; unregister temp views in a context manager.

#### M9. NULL metadata edge cases & legacy `filter_songs` divergence
- **Locations:** `src/metrics/metrics.py:129, 520-532, 730-736`, `src/metrics/trends.py:314-327, 402`, `src/metrics/social.py:209-211`, `src/preprocessing.py:16-121`
- **Problem:** `track_name || ' - ' || artist` yields `NULL` when either side is `NULL`; `ROW_NUMBER()` in sunburst and artist trends ranks `NULL` rows into `rn <= 2` slots before filtering them out; 0-play users are absent from `user_counts` in `social.py`; `get_playcount_by_day(max_songs<=0)` produces `' and N more'` or negative-slice bugs; legacy `filter_songs` diverges from `build_play_filter` on `end_date` inclusivity, timezone conversion, NULL `reason_*`, case-sensitive exclusions, and genre hierarchy matching.
- **Fix:** Use `COALESCE` in concatenation, filter `IS NOT NULL` before `ROW_NUMBER()`, seed `user_counts` with `{str(u): 0 for u in users}`, guard `max_songs >= 1`, and delete `filter_songs` along with `src/wrapped.py`.

---

### Backend, Pipeline, API Client & Scripts

#### M10. `slopify pipeline` step order causes its own `status` gate to fail on fresh builds
- **Locations:** `src/cli.py:688-698, 720`, `src/api/api.py:665-682, 977-1052`, `src/status.py:165-190`
- **Problem:** `pipeline` runs `ingest-track-metadata` (step 1) *before* `ingest-tracks-from-albums` (step 4). Step 4 inserts all unplayed album sibling tracks into `dim_tracks` with `track_isrc = NULL`. Because `status` checks `track_isrc IS NULL` across *all* `dim_tracks` (failing above 50%), fresh runs exit `1` and require a second pass that fetches thousands of unplayed tracks from `/tracks`. Meanwhile `ingest-track-artists` (step 5) also calls `/tracks` for unplayed album siblings even though album JSONs already include their artists.
- **Fix:** Scope `status` ISRC/enrichment checks to tracks referenced by `fact_plays` (and/or run `ingest-tracks-from-albums` before `ingest-track-metadata`), and populate unplayed sibling artists directly from the album cache.

#### M11. Spotify API client: hidden Spotipy retries, 400-bisection dead-cache poisoning, retry & concurrency bugs
- **Locations:** `src/api/api.py:67-84, 140-201, 247-320, 387-428, 446-457`
- **Problems:**
  1. **Spotipy retry bypass (`L67-69`):** Default `urllib3.Retry(retries=3, status_forcelist=(429, 500, 502, 503, 504), respect_retry_after_header=True)` sleeps for uncapped `Retry-After` durations (up to 6 hours), bypassing `_MAX_RETRY_AFTER = 60` and circuit-breaker tracking.
  2. **Dead-cache poisoning (`L446-457, 396-404`):** During 400-bisection, catching *any* `SpotifyException` (429/401/5xx) silently drops an entire half-batch, and `_fetch_cached` permanently writes those valid IDs to `cache.sqlite`'s `dead` table. Conversely, a top-level single-item 400 raises and is never marked dead.
  3. **Retry bugs (`L247-320`):** Non-429 `SpotifyException`s (including 5xx) are not retried (which will surface immediately once Spotipy's `retries=0` is set); the final 429 sleeps up to 60s *before* checking `rate_limit_waits >= _MAX_RATE_LIMIT_WAITS`; `_parse_retry_after(e, attempt)` passes `attempt` (always `0` on 429s, pinning fallback to `1.0s`); `L318-320` is unreachable.
  4. **Falsy-zero `rate_limit_delay=0.0` (`L82-84`):** `rate_limit_delay or float(...)` falls back to `1.0s` (causing 12s of real sleep in unit tests).
  5. **Concurrency races & clocks (`L140-201`):** `_check_request_budget` appends without re-checking the 30s cap after waking; concurrent workers in `_check_circuit_breaker` each sleep 300s independently and clobber `_consecutive_rate_limits`; all three methods use `time.time()` instead of `time.monotonic()`.
  6. **Partial fetch failures exit 0 (`L411-428`):** Only raises when every batch failed *and* zero cached items exist.
- **Fix:** Pass `retries=0, status_retries=0` to `spotipy.Spotify(...)`; retry 5xx in `_fetch_with_retry`; only mark single-ID 400s / `None` items dead; check `rate_limit_waits` before sleeping and pass `rate_limit_waits` to `_parse_retry_after`; check `rate_limit_delay is not None`; use a `while` loop under `_request_lock` + monotonic `_cooldown_until`; surface partial failures with non-zero CLI exit.

#### M12. Album tracklists truncated at 50 tracks & full track payloads held in memory
- **Locations:** `src/api/api.py:497-504, 551, 682, 852, 980-981`
- **Problem:** `fetch_albums` and `populate_tracks_from_cached_albums` ignore `album["tracks"]["next"]`, silently dropping tracks 51+ on large albums (inflating album scores on those albums). Separately, `populate_track_albums`, `populate_track_artists`, and `populate_track_metadata` each materialize the entire list of track JSON dicts in memory via `fetch_tracks` instead of chunking/streaming via `iter_cached`.
- **Fix:** Page `tracks.next` when `total_tracks > len(items)` and cache the complete tracklist; process populate steps in bounded chunks (e.g., 5,000 tracks).

#### M13. `populate_artist_genre_evidence_from_cache` PK crash, `populate_track_artists` non-atomicity & `ApiCache` edge cases
- **Locations:** `src/api/api.py:60-79, 587-625, 745-798, 890-957, 1011-1064, 1104-1176, 1214-1291, 1313, 1403-1435`, `src/api/cache.py:77-78, 100-102, 190-204, 223-252`
- **Problems:**
  - `populate_artist_genre_evidence_from_cache` checks `str(g).strip()` then inserts unstripped `str(g)` without `.drop_duplicates()` (PK violation on duplicate tags) and uses deprecated `pd.Timestamp.utcnow()` (`Pandas4Warning`). Also `tag_evidence` is a dead end: `link-artist-genres` reads the artist cache directly rather than `tag_evidence`.
  - `populate_track_artists` autocommits `dim_artists` outside the bridge transaction, drops bridge indexes outside the transaction (crash leaves DB without indexes), and sets `dropped_indexes = True` only after both drops (if the 2nd drop fails, the 1st index is never recreated). Five other populate functions omit explicit `ROLLBACK` on exception.
  - `SpotifyDataCollector` never closes `ApiCache`, requires Spotify credentials even for cache-only runs, and `fetch_artist_cache`/`fetch_album_cache` omit `ORDER BY` and slice `[:limit]` before subtracting cached/dead IDs.
  - In `src/api/cache.py`: `put_many` does not delete stale `dead` rows (which `_fetch_cached` checks before `items`), `_ensure_imported` has a multi-process startup race, and `_decode` does not verify `isinstance(val, dict)`.
- **Fix:** Strip + deduplicate `tag_evidence` rows (and switch to `pd.Timestamp.now("UTC")`; decide whether `link-artist-genres` should read `tag_evidence` or drop it); wrap artist/bridge writes atomically and track each dropped index independently; implement `close()` / context manager on `SpotifyDataCollector`, defer credential check until API calls, and fix `cache.py` `dead`-clearing + `isinstance(val, dict)` check.

#### M14. `offline_timestamp` always stored as `NULL` & ingest dedup skews skipped counts
- **Locations:** `src/db_ingest.py:30-33, 54-86, 166-187, 262`, `src/io.py:13-14, 59-86`
- **Problem:** Spotify exports encode `offline_timestamp` as numeric Unix epochs; `_to_timestamp` ignores `int`/`float`, resulting in **0 of 525,043** non-null values in `data/db/music.db` (`pd.isna(ts)` at `:69` also fails on non-scalar values). At `:166`, `df.drop_duplicates(...)` runs *before* counting `skipped_episodes`/`skipped_rows` (`:179-187`), underreporting duplicate bad/episode rows. `src/io.py` globs `*.json` and crashes if non-history Spotify files (`Userdata.json`, `YourLibrary.json`) are in the folder.
- **Fix:** Parse numeric Unix epochs (handling s vs ms and `<= 0 -> None`), guard `pd.isna` for scalars, count skipped rows before deduplication, remove the broken `load_spotify_history = None` fallback (`:30-33`), and filter `src/io.py` to streaming-history filenames.

#### M15. `src/cli.py`, `src/load_genre_taxonomy.py`, `src/status.py`, `llm/get_subgenre_taxonomy.py` & scripts reliability
- **Locations:**
  - `src/cli.py:30-48, 71-81, 148, 168-170, 333-339, 387-393, 446, 605, 621-627, 689-706`: Missing `envvar="MUSIC_DB"` on all 13 `--db` options (contradicting docs); `ingest-history --apply-ddl` doesn't create `db_path.parent`; `--workers` accepts `<= 0`; `pipeline --skip-api` skips cache-backed `ingest-track-*` steps; relative default paths (`DDL.sql`, `genre_taxonomy_results.json`) fail outside repo root.
  - `src/load_genre_taxonomy.py:37-42, 60, 178-194, 239-249, 259-377, 386`: Insert-only (`INSERT ... ANTI JOIN` leaves stale parents/links when taxonomy changes); `_slugify` space/underscore collisions crash `UNIQUE(slug)`; blank keys accepted; multi-parent edges discarded; `inserted_dim_genres` reports total parent count instead of newly inserted rows.
  - `llm/get_subgenre_taxonomy.py:7-8, 42, 85-121, 209-246, 275, 307-309, 380-452, 534-536`: Default `provider="openai"` leaves `self.client = None` (crashing `classify_genre()` with `AttributeError`); cancelled/expired batches return `{}` and overwrite `genre_taxonomy_results.json`; top-level `google.genai` import breaks OpenAI-only usage; hardcoded CWD `batch_requests.jsonl`; infinite polling with no timeout/retry/resume; unvalidated JSON types / empty `choices`; invalid single-quoted JSON in `BASE_PROMPT`.
  - `scripts/bootstrap_worktree.sh:19, 58, 141, 153-156, 177-199`: `--force` executes `rm -rf -- "$dst"` on real directories (including `data/`) even when `$src` doesn't exist; `abspath "$FROM_PATH"` runs before `[ ! -d ]` under `set -euo pipefail` (silent exit); `REPO_ROOT` is not canonicalized with `pwd -P`; symlinking `.venv` makes editable installs run code from the source worktree.
  - `scripts/make_demo_db.py:99-112, 169-217`: Leaves `seq_dim_genres` at `1` (breaking subsequent `load-genre-taxonomy`); unlinks `.db` without `.wal`; lacks `try/finally` + transaction; crashes when `years < 0` (and probabilistically when `years == 0`).
  - `src/status.py:17-29, 193, 224-230`: Omits required views (`v_primary_artist_per_track`, `v_plays_enriched`) and labels total `artist_genres` pair count as `"Artists linked to genres"`.
  - `src/wrapped.py:20-34`: Unconditionally crashes with `KeyError: "['artist_id'] not in index"`, drops Dec 31 after midnight, hardcodes paths/years, leaks `:memory:` connection, and is the sole consumer of `openpyxl`.

---

### Dashboard UX, Caching & State

#### M16. Unescaped metadata in `useHTML: True` Highcharts tooltips & JS renderer quirks
- **Locations:** `dashboard/callbacks/wrapped.py:267-270, 341-344, 439-442`, `dashboard/callbacks/social.py:178`, `dashboard/assets/highcharts_renderer.js:214, 235, 358-380`
- **Problem:** Three bar charts and the Social Venn set `useHTML: True` and interpolate raw DB strings (`track`, `artist`, `album`, user labels). Highcharts v11.2.0's AST sanitizer strips `<script>` and `on*=` handlers, but allows `<img>`, `<a>`, `<style>`, `<div>`, enabling external image beacons/CSS injection via metadata and breaking benign titles containing `<` (e.g., `"<3"`). *(Note: `genreSunburstTooltip` and `dailyTopSongTooltip` in `highcharts_renderer.js:339-353` already escape properly.)* Separately, `renderChart` calls `resolveChartFunctions(options)` in-place on Dash state without cloning, and `render_single` falls back to `'top-tracks-container'` on falsy `containerId`.
- **Fix:** Drop `useHTML: True` (SVG tooltips support `<br/>`) or use escaped formatters in `CHART_FUNCTIONS`; clone `options` before `resolveChartFunctions` and return early on falsy `containerId`.

#### M17. `dcc.Loading` spinners never display during slow DuckDB queries
- **Locations:** `dashboard/layouts/layouts.py:239, 301-310, 385-397`, `dashboard/components/graphs.py:19, 41, 75, 98`, `dashboard/callbacks/trends.py:169`
- **Problem:** All slow DuckDB-backed stores (`tab-1-data`, `tab-2-data`, `social-data`, `social-venn-options`, and chart option stores) live *outside* `dcc.Loading`, which wraps only containers updated instantaneously by clientside callbacks returning `no_update`.
- **Fix:** Target the data/option stores using `dcc.Loading(target_components={...})` or place the relevant stores inside `dcc.Loading`.

#### M18. Cache staleness, dead `top_genres` payload, date-key misses & mutable DF returns
- **Locations:** `dashboard/callbacks/cache.py:25-31, 45-100`, `dashboard/callbacks/wrapped.py:158-183`
- **Problem:**
  - No `(db_path, mtime)` invalidation on caches (or startup user/year bounds) if the DB is re-ingested while the server runs.
  - `wrapped.py` computes, caches (`TOP_GENRES_WRAPPED_CACHE`), and serializes `tab-1-data["top_genres"]` even though nothing reads it, while `get_genre_sunburst_rows` (which *is* rendered) is uncached. `TOP_ALBUMS_CACHE` stores full DataFrames though only `.head(10)` is used.
  - `make_filter_cache_key` stringifies dates raw (`"2024-01-01"` vs `"2024-01-01 00:00:00"`), causing cache misses across `DatePickerInput` and preset callbacks.
  - `SimpleLRUCache.get()` returns DataFrames without `.copy()`.
- **Fix:** Key caches with `(db_path, mtime)` and normalized ISO date strings; replace dead `top_genres` caching with sunburst caching; return `.copy()` on DataFrame hits.

#### M19. Trends, Date Range, Search, Social & URL state edge cases
- **Locations:** `dashboard/callbacks/trends.py:251-252, 317-344, 399-410, 450-461, 515-520, 592-604`, `dashboard/callbacks/date_range.py:85-133`, `dashboard/callbacks/search.py:45-118`, `dashboard/callbacks/social.py:57-73, 212-268`, `dashboard/callbacks/shell.py:128-256`, `dashboard/callbacks/wrapped.py:72-94, 461-480`, `dashboard/application.py:150-162`
- **Problems:**
  - **Trends:** `update_trend_dashboard`, `update_artist_trends_graph`, and `update_track_trends_graph` raise `PreventUpdate` on missing data (leaving stale charts) instead of returning `empty_chart()`; `update_trend_dashboard` skips silent months instead of calling `month_categories()`; `hide_level0` opens a DB connection per UI interaction, leaves level-0 genres selectable in the dropdown, and does not renormalize `percentage`.
  - **Date Range:** "Reset Date Range" leaves the previous preset chip highlighted; partial `[start, None]` selections trigger premature queries; `apply_date_preset` does not clamp `start` to `min_date`.
  - **Search:** Queries lack `LIMIT` (typing `"the"` can return thousands of rows), don't escape `%`/`_` in `ILIKE`, and filter global exclusions by `user-id-dropdown` even when disabled on the Social tab.
  - **Social:** Silently truncates >3 users; region headings display raw `user_id`s instead of `lbl(u)`; `consider_caps` duplicates `CONSIDER_LIMITS`; `pd.to_datetime` omits `errors="coerce"`.
  - **URL state & status:** `record_url_state` pushes history entries while `apply_url_state` fires only on `url.pathname` (breaking Back/Forward); `update_year_options` can let `url.search` override `current_year` or race with `apply_url_state`; `announce_data` reads `user`/`year` from `State` instead of the store payload.
  - **Sunburst & Theme:** `slug(s)` collides `"hip hop"` and `"hip-hop"` (Highcharts Error #31); server-side `handle_theme`/`set_mantine_theme` cause dark-mode FOUC (and contradict `CLAUDE.md:191-193`); `body.dark-theme` CSS is never applied to `<body>`; `render_venn` skips `Highcharts.merge(options, currentThemeOptions)`, responsive rules, and `describeForScreenReaders`.
  - **App entrypoint:** `dashboard/application.py:160-162` hardcodes `app.run(debug=True)`; `validation_layout` omits `MantineProvider(id="mantine-provider")` and calls `create_layout()` twice.

---

### Test Suite, Config & Documentation

#### M20. Test speed (12s real sleeps), weak assertions & major coverage gaps
- **Locations:** `tests/test_api_cache.py:16-24, 118-138, 187-225`, `tests/test_metrics.py:33, 51-82, 130-142, 160-204, 226, 284`, `tests/test_social.py:4-55`, `tests/conftest.py`
- **Problem:**
  - 3 tests in `tests/test_api_cache.py` spend **12.02s** in real `time.sleep` (due to falsy `rate_limit_delay=0.0` + unmocked exponential backoff).
  - Direct unit tests are absent for `dashboard/callbacks/{trends,social,cache,helpers,callbacks}.py`, `dashboard/components/{graphs,stats}.py`, `dashboard/layouts/layouts.py`, Wrapped chart callbacks, 9/13 CLI commands, `src/api/api.py` 429/circuit-breaker/budget logic, 3-user Social metrics, and `scripts/make_demo_db.py`.
  - `tests/test_metrics.py` uses weak assertions (`>= 0`, guarded `if not result.empty:`), and `test_metrics.py`/`test_social.py` hand-roll drifting partial schemas instead of applying `DDL.sql`.
- **Fix:** Monkeypatch `src.api.api.time.sleep` in `test_api_cache.py`, centralize `DDL.sql` fixtures in `tests/conftest.py` (currently copy-pasted across 10 files), strengthen or retire `test_metrics.py`, and add targeted callback/social/demo-DB tests.

#### M21. Tooling, pre-commit, packaging & documentation drift
- **Locations:** `.pre-commit-config.yaml:12-13, 27-28`, `pyproject.toml:5-6, 15, 34-36`, `CLAUDE.md:151, 169-171, 191-193, 219-232, 253`, `README.md:39-47, 59, 63, 255`, `.env.example:8-11`, `docs/TASK.md:1`
- **Problems:**
  - `.pre-commit-config.yaml` pins `ruff-pre-commit` at `v0.12.12` while `uv.lock`/CI use `0.17.3`; the pytest hook triggers only on `\.py$` (skipping `DDL.sql`, taxonomy JSON, and JS asset edits).
  - `uv run slopify` fails on this macOS/iCloud checkout due to the `hidden` flag on `.venv/.../__editable__.slopify_wrapped-0.1.0.pth`.
  - Docs drift: `CLAUDE.md` mislabels `src/preprocessing.py` ("legacy", nonexistent `add_api_data()`, omits `get_filtered_plays()`) and `src/io.py` ("legacy path"), falsely claims `theme-store` is never a server-callback input and that `conftest.py` holds shared fixtures, omits `SPOTIFY_API_RATE_DELAY`, and (with `README.md`/`.env.example`) misstates `DATA_DIR` and `MUSIC_DB` CLI behavior; `README.md:255` omits `--ddl` on `slopify pipeline`; `docs/TASK.md:1` points to deleted `CODE_REVIEW.md`.
  - Packaging & licensing: `pyproject.toml` only packages `src*` (omitting `dashboard/`, `DDL.sql`, `genre_taxonomy_results.json`), keeps `openpyxl` in core deps solely for broken `src/wrapped.py`, and declares `license = "MIT"` without noting the proprietary Highcharts v11.2.0 license on `dashboard/assets/*.js`.

---

## Low Priority / Hygiene & Cleanup

- **L1. File permissions & personal identifiers:** 46 non-script tracked files have mode `100755` (only `scripts/bootstrap_worktree.sh` needs `+x`). Real handles/names (`ben.greenawald`, `egreenawald`, `erin`, `margo`) remain in `CLAUDE.md:225`, `src/cli.py:131, 163-165`, `tests/test_shell.py:16-18, 66-70`, and `tests/test_dashboard_callbacks.py:306, 340-427` (violating `SEED.sql:1-2`).
- **L2. Schema & `SEED.sql` nits (`DDL.sql`, `SEED.sql`):** Redundant indexes (`idx_dim_albums_album_id` at `:151`, `idx_fact_plays_user_track_played` at `:133`); non-deterministic `v_primary_artist_per_track` tie-breaker (`DDL.sql:161` missing `, b.artist_id`); unused/unpopulated columns (`dim_users.country`, `dim_tracks.track_mbid`, `dim_albums.label`, `fact_plays.context_type`, `fact_plays.context_id`) and unread PII (`fact_plays.ip_addr`); non-idempotent & unreferenced `SEED.sql`.
- **L3. Dead & duplicated code:**
  - Backend: `_prepare_mappings()` (`src/load_genre_taxonomy.py:132-175`), duplicate `argparse` `main()` and `print()` warnings (`src/load_genre_taxonomy.py:354-359, 398-446`), unused `self.data_dir` (`src/api/api.py:73-76`), unused `logger` (`src/preprocessing.py:13`), unused `MAX_T_EFF` and redundant `_POSSESSIVE_VERSION` (`src/metrics/albums.py:57, 297`), 5× duplicated region-building loop & `contextlib.suppress(Exception)` (`src/metrics/social.py:306, 358-510`), `duck_connection` opening read-write (`src/metrics/utils.py:96`), `get_genre_sunburst_rows` returning empty vs raising when no conn (`src/metrics/metrics.py:485-486`), misleading dense-rank `LIMIT` tie comments (`metrics.py:136-141, 613-617`), `extract_track_id` missing `/intl-en/track/` (`utils.py:64`), `top_names_sql` `(1 plays)` (`utils.py:210`).
  - Frontend: `social.get_selected_region` (`theme_clientside.js:18-29`), unused `artist_genres`/`hover_data` and stale `"restyle-only callback"` docstrings (`trends.py:393-589`), unused `_top_*` params (`graphs.py:6-91`), `"two tabs"` docstring (`layouts.py:59-60`), `daily-song-heatmap-*` naming for a line chart, unminified `venn.js` (~1,932 lines), dangling `sourceMappingURL` comments in `sunburst.js`/`treemap.js`, `dashboard/conn.py:49` logging `INFO` on every query (use `DEBUG`).
- **L4. Accessibility & CSS (`styles.css`, `layouts.py`, `filters.py`, `highcharts_renderer.js`):** `describeForScreenReaders` reads `options.title.text` (almost always `None`); `collapse-button` lacks `aria-expanded` and dynamic `aria-label`; missing/mis-targeted `htmlFor` labels; light-mode `--spotify-green` fails WCAG AA contrast on `.reset-button`/`.tab--selected` (use `--spotify-green-accessible`); dead Dash-2 selectors (`.Select-*`, `.DateRangePickerInput*`, `.rc-slider-*`, `.global-settings-button`); nested `.card` blocks; `.dashboard-header` sets `top: 0; z-index: 1030` without `position: sticky/fixed`.
- **L5. Minor test & tooling nits:** Merge `pytest.ini` into `pyproject.toml` with explicit `e2e` marker; tighten `tests/test_ingest.py:240-241` (`>= 1` on a fixed fixture); add `mypy`/`pyright` and `pytest-cov` to dev dependencies; add an allowlist regex in `_quote_tz` (`src/metrics/utils.py:298-317`) as defense-in-depth alongside `ZoneInfo`.

---

## Verified Sound

- **SQL injection safety:** Every user-controlled filter value is parameterized or bound via temp relations; timezone names are validated via `ZoneInfo`.
- **No JS `eval`:** `resolveChartFunctions` in `highcharts_renderer.js` performs own-property registry lookup only; front-end bundles are served locally.
- **Core ingest idempotency:** Dedup key `(user_id, track_id, played_at)`, naive-UTC normalization, `NaT` filtering, and transactional rollback on failure are solid; `extract_track_id` rejects episode and local URIs.
- **Spotify batch limits:** Batch sizes (50 tracks / 20 albums / 50 artists) match Spotify Web API limits.
- **Core `ApiCache` mechanics:** Thread lock, transactional writes, keyset paging without holding the lock, and corrupt-entry handling are sound (modulo the 3 edge cases in M13).
- **Dashboard connections & callback graph:** Connections are per-callback, read-only, and closed via context manager; all 51 callbacks register cleanly without cycles.
- **Demo DB script:** Builds cleanly in ~1.6s and passes `collect_status()` on its own output (modulo M15 edge cases).

---

## Discrepancies Resolved During Verification

| Topic | Prior Reviews | Verified Truth |
|---|---|---|
| **Social `bridge_track_artists` join** | High (Gemini) vs Low/Plausible (Claude) | **Medium (M6):** Raw bridge is joined and schema allows multiple primaries, but ingest writes at most 1 primary per track and `data/db/music.db` has **0** multi-primary rows. |
| **`NOT IN` 3VL scope** | `play_filter.py:134-142` (Gemini) vs `:143, 155, 162` (Claude) | **Confirmed at `:143` only (M4):** `:155, 162` use `NOT EXISTS (... IN ...)`, where a `NULL` alongside valid values does not drop all plays. |
| **`dim_users.display_name` unused** | Flagged unused (Claude P11) | **False positive:** Actively read by `src/metrics/social.py:177` and written by `make_demo_db.py:172` and `SEED.sql:5` (other listed columns in L2 are genuinely unused). |
| **Ingest skipped-row accounting** | Bug (Gemini) vs Sound (Claude) | **Confirmed bug (M14):** `drop_duplicates()` at `src/db_ingest.py:166` runs before counting `skipped_episodes`/`skipped_rows` (`:179-187`). |
| **Test count (`202` vs `201`)** | 202 passed (Gemini) vs 201 passed + 1 deselected (Claude) | **Confirmed:** `test_app_starts` has no `e2e` marker, so `pytest -m "not e2e"` runs all **202** tests (pre-commit explicitly passes `-k "not test_app_starts"`). |
| **Venn theming & `_POSSESSIVE_VERSION`** | Un-themed / dead (Gemini) | **Nuanced:** `render_venn` calls `applyTheme()` but skips `Highcharts.merge` theme options/responsive/a11y; `_POSSESSIVE_VERSION` is called at `albums.py:80` but redundant with `_BRACKET_EDITION`. |

---

## Suggested Plan of Action

### Phase 1 — Immediate CI, Repo & Quick Wins (Est. 1–2 hrs)
1. **Track taxonomy & fix CI matrix:** `git add genre_taxonomy_results.json` (**H1**); add `UV_PYTHON: ${{ matrix.python-version }}` to `.github/workflows/ci.yml` (**H2**).
2. **Fix `"hip hop"` parent drop:** Add `"hip hop"` to `src/load_genre_taxonomy.py` (sharing `PARENT_GENRES` with `llm/get_subgenre_taxonomy.py`) + parity test (**H7**).
3. **Unblock fast, clean tests:** Fix `rate_limit_delay is not None` in `src/api/api.py:82` (**M11**), monkeypatch `time.sleep` in `tests/test_api_cache.py` (**M20**), isolate `tests/test_application.py` with a temp DB + CI `create_app()` smoke test (**H3**).
4. **Tooling & local housekeeping:** Bump `ruff-pre-commit` to `v0.17.3` and broaden pre-commit pytest `files:` (**M21**); run `chflags -R nohidden .venv` locally and `slopify init-db` on `data/db/music.db` to create the missing `idx_fact_plays_*` indexes.

### Phase 2 — High-Impact Metrics & Dashboard Correctness (Est. 1–2 days)
1. **Eliminate genre double-counting (**H4**):** Suppress level-0 parent tags when an artist has a level-1 child under that parent across `get_top_artist_genres`, `get_genre_sunburst_rows`, and `get_genre_trends`; update `test_sunburst_wedges`.
2. **Fix Social Venn correctness (**H5**, **H6**, **M6**):** Use strict complement sets for `*_only`; append the 3-way intersection slice in `dashboard/callbacks/social.py`; join `v_primary_artist_per_track` in `src/metrics/social.py`; reset `social-selected-region` and use display names in headings.
3. **Fix Trends payload & inactive tab queries (**H8**):** Move `tab-2-data` frames to server-side LRU caches (or cap/paginate server-side) and gate Wrapped/Trends/Social data callbacks on `main-tabs`.
4. **Fix Highcharts double-loading, tooltips & empty-DB crashes (**H9**, **M16**):** Configure `assets_ignore` (or Dash-only asset order), drop `treemap.js`, destroy charts on `!options`, clear `#album-track-details` on filter changes, remove `useHTML: True` (or escape) on bar/Venn tooltips, guard `NaT` in `filters.py`/`date_range.py`, and fix `:memory:` read-only handling in `dashboard/conn.py`.
5. **Fix album & identity accuracy (**M1**, **M2**, **M3**, **M4**, **M5**, **M7**):** Match album edition tracks via normalized ISRC/title; centralize normalized ISRC helper; replace independent `MODE()` with atomic row selection; carry identity keys into trends/daily/stats; fix `NOT IN` 3VL + empty-iterator crash; standardize empty DF schemas + `.drop_duplicates` order; enforce `COALESCE(g.active, TRUE)`.

### Phase 3 — Pipeline, API Client & Scripts Hardening (Est. 1 day)
1. **Harden Spotify collector & cache (**M11**, **M12**, **M13**):** Pass `retries=0, status_retries=0` to Spotipy; retry 5xx; fix 400-bisection dead-cache poisoning, final-429 sleep, `_parse_retry_after`, monotonic budget/circuit-breaker locking, and partial-failure exit codes; page `album["tracks"]["next"]`; chunk track populates; fix `tag_evidence` dedup + `pd.Timestamp.now("UTC")`, `populate_track_artists` atomicity/index recovery, `SpotifyDataCollector.close()`, and `ApiCache.put_many` clearing `dead`.
2. **Fix pipeline ordering & ingest (**M10**, **M14**, **M15**):** Align `slopify pipeline` step order / `status` played-track scoping; parse numeric `offline_timestamp` and count skipped rows before dedup; wire `envvar="MUSIC_DB"` and `--workers` range validation in `src/cli.py`; fix `scripts/bootstrap_worktree.sh --force` & drop `.venv` symlink; fix `scripts/make_demo_db.py` sequence/WAL/transaction handling; fix `llm/get_subgenre_taxonomy.py` provider default and batch-overwrite guard; delete broken `src/wrapped.py` + `filter_songs` + `openpyxl`.

### Phase 4 — Dashboard UX Polish & Query Performance (Est. 1 day)
1. **Loading, caching & state (**M17**, **M18**, **M19**):** Wire `dcc.Loading(target_components=...)` to data stores; add `(db_path, mtime)` invalidation and normalized date keys in `cache.py`; replace dead `tab-1-data["top_genres"]` with cached sunburst; fix date-preset reset/clamping, partial ranges, `search.py` `LIMIT`/escaping/Social filtering, URL Back/Forward + `update_year_options` race, sunburst `slug()` collisions, `hide_level0`, and gate `debug` on `DASH_DEBUG`.
2. **SQL performance (**M8**, **M9**):** Convert local date bounds to naive UTC for sargable `p.played_at` predicates; remove redundant `dim_artists` joins; optimize `social.py` O(K·N) loops; unregister temp views in a context manager.

### Phase 5 — Test Coverage, Docs & Repo Hygiene (Est. 0.5–1 day)
1. **Tests (**M20**, **L5**):** Move shared `DDL.sql` fixtures to `tests/conftest.py`; add unit tests for `dashboard/callbacks/{trends,social,cache}.py`, `scripts/make_demo_db.py`, 3-user Social metrics, and API 429/bisection edge cases; tighten/retire `tests/test_metrics.py`; merge `pytest.ini` into `pyproject.toml`.
2. **Docs & Hygiene (**M21**, **L1**–**L4**):** Update `CLAUDE.md`, `README.md`, `.env.example`, and `docs/TASK.md`; document the Highcharts third-party license exception; strip `+x` from the 46 non-script tracked files; replace personal handles with placeholders; clean up dead CSS/code and accessibility attributes.
