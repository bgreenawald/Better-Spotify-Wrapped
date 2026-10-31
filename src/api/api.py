import contextlib
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import spotipy
from dotenv import load_dotenv
from spotipy.exceptions import SpotifyException
from spotipy.oauth2 import SpotifyClientCredentials
from tqdm import tqdm

# Only override existing environment variables in explicit local/test scenarios,
# matching dashboard/application.py and dashboard/conn.py. An unconditional
# override=True meant a CLI run always let .env win over the shell, so
# `MUSIC_DB=other.db slopify status` quietly used the .env value instead.
_should_override = os.environ.get("ENVIRONMENT", "") in ("local", "dev", "development", "test")
load_dotenv(override=_should_override)


class SpotifyDataCollector:
    """Collects and caches Spotify tracks, artists, and albums data."""

    _TRACK_BATCH_SIZE: int = 50
    _ALBUM_BATCH_SIZE: int = 20
    _ARTIST_BATCH_SIZE: int = 50  # Increased from 20 to 50 (API max)
    _DEFAULT_RATE_LIMIT_DELAY: float = 1.0  # Conservative default for rate limiting
    _MAX_REQUESTS_PER_30S: int = 50  # Conservative limit for 30s rolling window
    _CIRCUIT_BREAKER_THRESHOLD: int = 3  # Consecutive 429s before cooldown
    _MAX_RATE_LIMIT_WAITS: int = 5  # Give up on a batch after this many 429 waits
    _MAX_RETRY_AFTER: float = 60.0  # Cap on a server-supplied Retry-After, in seconds
    _CIRCUIT_BREAKER_COOLDOWN: float = 300.0  # 5 minutes

    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        rate_limit_delay: float | None = None,
        max_workers: int = 1,
    ) -> None:
        """Initialize the collector with Spotify API credentials and cache dirs.

        Args:
            client_id: Spotify API client ID.
            client_secret: Spotify API client secret.
            cache_dir: Optional cache directory override.
            rate_limit_delay: Delay between API requests in seconds (default: 0.5).
            max_workers: Maximum concurrent worker threads for API requests (default: 1).
                        Lower values are safer for rate limits, higher values are faster.
        """
        # Resolve credentials from args or env at runtime
        cid = client_id or os.getenv("SPOTIFY_CLIENT_ID")
        csecret = client_secret or os.getenv("SPOTIFY_CLIENT_SECRET")
        if not cid or not csecret:
            raise ValueError(
                "Missing Spotify credentials. Set SPOTIFY_CLIENT_ID and "
                "SPOTIFY_CLIENT_SECRET in the environment or pass them to SpotifyDataCollector()."
            )
        self.spotify_client = spotipy.Spotify(
            auth_manager=SpotifyClientCredentials(client_id=cid, client_secret=csecret)
        )
        # DATA_DIR is optional: only the legacy whole-export helpers read it,
        # and the DB-backed populate commands never touch it. Requiring it here
        # made every `ingest-*` command fail on a variable they do not use.
        data_dir_env = os.getenv("DATA_DIR")
        self.data_dir = Path(data_dir_env) if data_dir_env else None
        if self.data_dir is not None:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        # Allow configurable cache directory via arg or env, defaulting to repo path
        cache_env = os.getenv("SPOTIFY_API_CACHE_DIR")
        self.cache_dir: Path = Path(cache_dir or cache_env or "data/api/cache")
        self._setup_cache_directories()

        # Configure rate limiting and concurrency
        self._rate_limit_delay = rate_limit_delay or float(
            os.getenv("SPOTIFY_API_RATE_DELAY", str(self._DEFAULT_RATE_LIMIT_DELAY))
        )
        # Baseline the adaptive delay decays back toward after a 429 burst.
        self._baseline_rate_limit_delay = self._rate_limit_delay
        self._max_workers = max_workers
        self._request_lock = threading.Lock()
        self._last_request_time = 0.0

        # Rate limiting state for request counting and circuit breaker
        self._request_timestamps: list[float] = []
        self._consecutive_rate_limits: int = 0

    def _setup_cache_directories(self) -> None:
        """Create cache subdirectories for tracks, artists, and albums."""
        for category in ("tracks", "artists", "albums"):
            (self.cache_dir / category).mkdir(parents=True, exist_ok=True)
            (self.cache_dir / category / "_dead").mkdir(parents=True, exist_ok=True)

    def _dead_path(self, category: str, item_id: str) -> Path:
        """Return the negative-cache marker path for an ID.

        Args:
            category: Cache category.
            item_id: ID of the item.

        Returns:
            Path to the marker file recording that the API cannot resolve this ID.
        """
        return self.cache_dir / category / "_dead" / f"{item_id}.marker"

    def _get_dead_ids(self, category: str) -> set[str]:
        """Retrieve IDs the API has already failed to resolve.

        These are recorded so that a permanently unresolvable ID is not
        re-requested on every subsequent run.

        Args:
            category: One of 'tracks', 'artists', 'albums'.

        Returns:
            A set of known-dead item IDs.
        """
        return {file.stem for file in (self.cache_dir / category / "_dead").glob("*.marker")}

    def _mark_dead(self, category: str, item_ids: list[str]) -> None:
        """Record IDs that the API returned as null so they are not re-fetched.

        Args:
            category: Cache category.
            item_ids: IDs the API could not resolve.
        """
        for item_id in item_ids:
            try:
                self._dead_path(category, item_id).touch()
            except OSError as e:
                logging.warning("Could not record dead %s id %s: %s", category, item_id, e)

    def _get_cached_ids(self, category: str) -> set[str]:
        """Retrieve all cached item IDs for a given category.

        Args:
            category: One of 'tracks', 'artists', 'albums'.

        Returns:
            A set of cached item IDs (filename stems).
        """
        cache_path = self.cache_dir / category
        return {file.stem for file in cache_path.glob("*.json")}

    def _load_cache(self, category: str, item_id: str) -> dict[str, Any] | None:
        """Load a single cached item from disk.

        A truncated or otherwise unreadable file is treated as a cache miss and
        removed, so that a crash mid-write cannot permanently poison the cache.

        Args:
            category: Cache category.
            item_id: ID of the item to load.

        Returns:
            The cached item data, or None if the entry is missing or corrupt.
        """
        path = self.cache_dir / category / f"{item_id}.json"
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logging.warning("Discarding unreadable cache file %s: %s", path, e)
            path.unlink(missing_ok=True)
            return None

    def _save_cache(self, category: str, items: list[dict[str, Any]]) -> None:
        """Save multiple items to the cache atomically.

        Items the API could not resolve come back as None; those are skipped and
        recorded in the negative cache rather than aborting the whole batch.
        Each file is written to a temporary path in the same directory and then
        renamed, so a crash mid-write cannot leave truncated JSON behind.

        Args:
            category: Cache category.
            items: List of item data dictionaries with 'id' keys. May contain None.
        """
        for item in items:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            item_id = item["id"]
            path = self.cache_dir / category / f"{item_id}.json"
            tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(item, f, sort_keys=True, separators=(",", ":"))
                os.replace(tmp, path)
            except OSError as e:
                logging.warning("Could not cache %s %s: %s", category, item_id, e)
                tmp.unlink(missing_ok=True)

    def _chunk_list(self, items: list[str], size: int) -> list[list[str]]:
        """Split a list into smaller lists of a given size.

        Args:
            items: The list to split.
            size: Maximum size of each chunk.

        Returns:
            A list of list chunks.
        """
        return [items[i : i + size] for i in range(0, len(items), size)]

    def _rate_limited_request(self) -> None:
        """Enforce a minimum interval between API requests.

        The next request slot is reserved under the lock, but the wait happens
        outside it. Sleeping while holding the lock would serialize every
        worker, making ``max_workers > 1`` buy nothing.
        """
        with self._request_lock:
            now = time.time()
            slot = max(now, self._last_request_time + self._rate_limit_delay)
            self._last_request_time = slot
        wait = slot - time.time()
        if wait > 0:
            time.sleep(wait)

    def _check_request_budget(self) -> None:
        """Wait if approaching rate limit within 30s rolling window.

        Tracks requests over a 30-second window and proactively sleeps
        if the request count is approaching the limit, preventing 429 errors.
        Thread-safe: releases lock during sleep to avoid blocking other threads.
        """
        # Check under lock, but don't hold lock during sleep
        with self._request_lock:
            now = time.time()
            cutoff = now - 30
            # Clean old timestamps
            self._request_timestamps = [t for t in self._request_timestamps if t > cutoff]
            request_count = len(self._request_timestamps)

            if request_count >= self._MAX_REQUESTS_PER_30S:
                sleep_time = self._request_timestamps[0] - cutoff + 0.1
            else:
                sleep_time = 0.0
                # Record timestamp now if not sleeping
                self._request_timestamps.append(now)

        # Sleep outside the lock to avoid blocking other threads
        if sleep_time > 0:
            logging.info(
                f"Approaching rate limit ({request_count} requests in 30s), "
                f"sleeping {sleep_time:.1f}s"
            )
            time.sleep(sleep_time)
            # Re-acquire lock to clean and record timestamp after sleeping
            with self._request_lock:
                now = time.time()
                cutoff = now - 30
                self._request_timestamps = [t for t in self._request_timestamps if t > cutoff]
                self._request_timestamps.append(now)

    def _check_circuit_breaker(self) -> None:
        """Check and enforce circuit breaker if triggered.

        After multiple consecutive rate limit errors, pause all requests
        for a cooldown period to prevent account-level throttling.
        Thread-safe: acquires lock to check/modify state, releases during sleep.
        """
        # Check under lock, but don't hold lock during sleep
        with self._request_lock:
            should_trigger = self._consecutive_rate_limits >= self._CIRCUIT_BREAKER_THRESHOLD
            consecutive_count = self._consecutive_rate_limits

        if should_trigger:
            logging.error(
                f"Circuit breaker triggered after {consecutive_count} consecutive "
                f"rate limits. Waiting {self._CIRCUIT_BREAKER_COOLDOWN}s before resuming."
            )
            time.sleep(self._CIRCUIT_BREAKER_COOLDOWN)
            with self._request_lock:
                self._consecutive_rate_limits = 0

    def _handle_rate_limit_hit(self) -> None:
        """Track rate limit hits and adaptively increase delay.

        Increases the delay between requests by 50% after each rate limit hit,
        up to a maximum of 5 seconds. Thread-safe.
        """
        with self._request_lock:
            self._consecutive_rate_limits += 1
            # Increase delay by 50% after each hit, up to 5s max
            new_delay = min(self._rate_limit_delay * 1.5, 5.0)
            if new_delay != self._rate_limit_delay:
                logging.warning(
                    f"Increasing rate limit delay from {self._rate_limit_delay}s to {new_delay}s"
                )
                self._rate_limit_delay = new_delay

    def _handle_successful_request(self) -> None:
        """Reset the rate limit counter and decay the adaptive delay. Thread-safe.

        The delay is walked back toward its configured baseline so that one bad
        patch of 429s does not leave the collector throttled at up to 5s per
        request for the remainder of the process.
        """
        with self._request_lock:
            self._consecutive_rate_limits = 0
            if self._rate_limit_delay > self._baseline_rate_limit_delay:
                self._rate_limit_delay = max(
                    self._baseline_rate_limit_delay, self._rate_limit_delay / 1.1
                )

    def _parse_retry_after(self, exc: SpotifyException, attempt: int) -> float:
        """Read a bounded wait from a 429's Retry-After header.

        The header may be absent or non-numeric, and an unbounded value would
        stall the run, so it is clamped to ``_MAX_RETRY_AFTER``.

        Args:
            exc: The 429 exception carrying the response headers.
            attempt: Current attempt number, used for exponential fallback.

        Returns:
            Seconds to wait before retrying.
        """
        fallback = float(2**attempt)
        headers = getattr(exc, "headers", None) or {}
        try:
            retry_after = float(headers.get("Retry-After", fallback))
        except (TypeError, ValueError):
            retry_after = fallback
        if retry_after < 0:
            retry_after = fallback
        return min(retry_after, self._MAX_RETRY_AFTER)

    def _fetch_with_retry(
        self, fetch_func: Any, batch: list[str], max_retries: int = 3
    ) -> list[dict[str, Any]]:
        """Execute an API fetch with retry logic, adaptive rate limiting, and circuit breaker.

        Args:
            fetch_func: The Spotify API method to call.
            batch: The batch of IDs to fetch.
            max_retries: Maximum number of retry attempts.

        Returns:
            List of fetched items.

        Raises:
            SpotifyException: If all retry attempts are exhausted.
        """
        # Check circuit breaker before attempting any requests
        self._check_circuit_breaker()

        attempt = 0
        rate_limit_waits = 0
        while attempt < max_retries:
            try:
                # Proactively check request budget to avoid hitting rate limits
                self._check_request_budget()
                self._rate_limited_request()
                result = fetch_func(batch)
                # Reset consecutive rate limit counter on success
                self._handle_successful_request()
                return result
            except SpotifyException as e:
                if e.http_status == 429:  # Rate limited
                    # Track the rate limit hit and adapt delay
                    self._handle_rate_limit_hit()
                    # Check if circuit breaker should trigger
                    self._check_circuit_breaker()
                    retry_after = self._parse_retry_after(e, attempt)
                    rate_limit_waits += 1
                    logging.warning(
                        "Rate limited. Retrying after %ss (rate-limit wait %d/%d)",
                        retry_after,
                        rate_limit_waits,
                        self._MAX_RATE_LIMIT_WAITS,
                    )
                    time.sleep(retry_after)
                    # A 429 is a "come back later", not a failed attempt, so it
                    # does not consume the retry budget -- but cap the waits so
                    # a persistently throttled batch still terminates.
                    if rate_limit_waits >= self._MAX_RATE_LIMIT_WAITS:
                        raise
                    continue
                else:
                    raise
            except Exception as e:
                attempt += 1
                if attempt < max_retries:
                    wait_time = 2**attempt
                    logging.warning("Request failed: %s. Retrying after %ss", e, wait_time)
                    time.sleep(wait_time)
                else:
                    raise
        raise SpotifyException(
            429, -1, f"Max retries ({max_retries}) exceeded for batch", headers={}
        )

    def _fetch_cached(
        self,
        category: str,
        item_ids: list[str],
        batch_size: int,
        api_fn: Any,
    ) -> list[dict[str, Any]]:
        """Fetch items by ID, serving from cache and fetching the remainder.

        IDs the API has previously returned as null are skipped via the negative
        cache. A batch that fails with a 400 (one malformed ID poisons the whole
        request) is bisected so the good IDs in it are still retrieved.

        Args:
            category: Cache category ('tracks', 'artists', 'albums').
            item_ids: IDs to retrieve.
            batch_size: Maximum IDs per API request.
            api_fn: Callable taking a list of IDs and returning a list of items,
                where unresolvable IDs come back as None.

        Returns:
            List of item data dictionaries, excluding unresolvable IDs.
        """
        cached = self._get_cached_ids(category)
        dead = self._get_dead_ids(category)

        items: list[dict[str, Any]] = []
        uncached: list[str] = []
        for item_id in item_ids:
            if item_id in dead:
                continue
            if item_id in cached:
                hit = self._load_cache(category, item_id)
                if hit is not None:
                    items.append(hit)
                    continue
                # Corrupt entry was discarded by _load_cache; refetch it.
            uncached.append(item_id)

        if dead:
            logging.info(
                "Skipping %d known-unresolvable %s id(s) from the negative cache",
                len(dead),
                category,
            )

        batches = self._chunk_list(uncached, batch_size)
        if not batches:
            return items

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._fetch_batch_resilient, batch, api_fn): batch
                for batch in batches
            }
            failures: list[str] = []
            for future in tqdm(
                as_completed(futures), total=len(futures), desc=f"Fetching {category} batches"
            ):
                batch = futures[future]
                try:
                    response = future.result()
                except Exception as e:
                    logging.error("Failed to fetch %s batch of %d: %s", category, len(batch), e)
                    failures.append(str(e))
                    continue

                resolved = [i for i in response if isinstance(i, dict) and i.get("id")]
                self._save_cache(category, resolved)
                items.extend(resolved)

                # Anything requested but absent from the response is unresolvable.
                missing = set(batch) - {i["id"] for i in resolved}
                if missing:
                    logging.warning(
                        "Spotify returned no %s for %d id(s); recording as dead: %s",
                        category,
                        len(missing),
                        ", ".join(sorted(missing)),
                    )
                    self._mark_dead(category, sorted(missing))

        # A run where every batch failed must not look like "nothing to do".
        # Returning 0 updated rows with exit code 0 made a wrong secret or a
        # dropped network indistinguishable from an already-complete database.
        if failures and len(failures) == len(batches):
            raise RuntimeError(
                f"All {len(batches)} {category} batch(es) failed; no data was fetched. "
                f"First error: {failures[0]}. "
                "Check SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET and network access."
            )

        return items

    def _fetch_batch_resilient(self, batch: list[str], api_fn: Any) -> list[Any]:
        """Fetch one batch, bisecting it if a malformed ID makes the API reject it.

        A single invalid ID causes Spotify to 400 the entire request. Splitting
        the batch isolates the bad ID instead of discarding every good ID with it.

        Args:
            batch: IDs to fetch.
            api_fn: Callable taking a list of IDs and returning a list of items.

        Returns:
            List of items (may contain None for unresolvable IDs).
        """
        try:
            return self._fetch_with_retry(lambda _b=batch: api_fn(_b), batch)
        except SpotifyException as e:
            if e.http_status != 400 or len(batch) == 1:
                raise
            mid = len(batch) // 2
            logging.warning(
                "Batch of %d rejected with 400; bisecting to isolate the bad id(s)", len(batch)
            )
            results: list[Any] = []
            for half in (batch[:mid], batch[mid:]):
                try:
                    results.extend(self._fetch_batch_resilient(half, api_fn))
                except SpotifyException as inner:
                    logging.error("Dropping %d id(s) after bisect: %s", len(half), inner)
            return results

    def fetch_tracks(self, track_ids: list[str]) -> list[dict[str, Any]]:
        """Fetch track data by IDs, using cache when available.

        Args:
            track_ids: List of Spotify track IDs.

        Returns:
            List of track data dictionaries.
        """
        return self._fetch_cached(
            "tracks",
            track_ids,
            self._TRACK_BATCH_SIZE,
            lambda batch: self.spotify_client.tracks(batch)["tracks"],
        )

    def fetch_artists(self, artist_ids: list[str]) -> list[dict[str, Any]]:
        """Fetch artist data by IDs, using cache when available.

        Args:
            artist_ids: List of Spotify artist IDs.

        Returns:
            List of artist data dictionaries.
        """
        return self._fetch_cached(
            "artists",
            artist_ids,
            self._ARTIST_BATCH_SIZE,
            lambda batch: self.spotify_client.artists(batch)["artists"],
        )

    def fetch_albums(self, album_ids: list[str]) -> list[dict[str, Any]]:
        """Fetch album data by IDs, using cache when available.

        Args:
            album_ids: List of Spotify album IDs.

        Returns:
            List of album data dictionaries.
        """
        return self._fetch_cached(
            "albums",
            album_ids,
            self._ALBUM_BATCH_SIZE,
            lambda batch: self.spotify_client.albums(batch)["albums"],
        )


def populate_missing_track_isrcs(
    *,
    db_path: str | Path,
    client_id: str | None = None,
    client_secret: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> int:
    """Populate `dim_tracks.track_isrc` where NULL using Spotify metadata.

    Strategy:
    - Query `dim_tracks` for rows with NULL `track_isrc` and collect their Spotify IDs (`track_id`).
    - For those Spotify IDs, check the local cache (configurable dir). If not cached,
      fetch from the Spotify API (batched) and cache the JSON.
    - Extract `external_ids.isrc` and update `dim_tracks.track_isrc` via a bulk UPDATE.

    Args:
        db_path: Path to DuckDB database file.
        client_id: Spotify Client ID (falls back to env `SPOTIFY_CLIENT_ID`).
        client_secret: Spotify Client Secret (falls back to env `SPOTIFY_CLIENT_SECRET`).
        cache_dir: Optional cache directory override (env `SPOTIFY_API_CACHE_DIR` if not set).
        limit: Optional cap on number of tracks to process in this run (for testing).

    Returns:
        Count of rows updated in `dim_tracks`.
    """
    # 1) Discover targets from the DB
    conn = duckdb.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT track_id
            FROM dim_tracks
            WHERE track_isrc IS NULL
            ORDER BY track_id
            """
        ).fetchall()
    finally:
        conn.close()

    spotify_ids: list[str] = [r[0] for r in rows if r and r[0]]
    if limit is not None:
        spotify_ids = spotify_ids[: max(0, int(limit))]
    if not spotify_ids:
        return 0

    # 2) Fetch metadata via cache-aware collector
    collector = SpotifyDataCollector(
        client_id=client_id, client_secret=client_secret, cache_dir=cache_dir
    )
    tracks = collector.fetch_tracks(spotify_ids)

    # 3) Build records for ISRC updates
    recs: list[tuple[str, str | None]] = []
    for t in tracks:
        tid = t.get("id")
        if not tid:
            continue
        isrc = (t.get("external_ids") or {}).get("isrc")
        if isrc and str(isrc).strip():
            recs.append((tid, str(isrc).strip()))

    if not recs:
        return 0

    # Deduplicate on track_id, the actual primary key. This used to drop
    # duplicates by ISRC, to avoid a UNIQUE constraint on dim_tracks.track_isrc
    # that DDL.sql does not have -- so only one release per recording ever got
    # its ISRC written. The others stayed NULL, were re-selected on every run,
    # and (now that ISRC is the entity key) failed to merge with their siblings.
    # One ISRC legitimately covers several track_ids: 14,560 of them here.
    df_isrc = pd.DataFrame(recs, columns=["track_id", "isrc"]).drop_duplicates(
        subset=["track_id"], keep="first"
    )

    # 4) Apply updates in a single transaction
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("BEGIN TRANSACTION;")
        conn.register("df_isrc", df_isrc)

        # Pre-compute how many rows will be updated
        isrc_to_set = conn.execute(
            """
            SELECT COUNT(*)
            FROM dim_tracks d
            JOIN df_isrc u ON d.track_id = u.track_id
            WHERE d.track_isrc IS NULL AND u.isrc IS NOT NULL
            """
        ).fetchall()[0][0]

        # UPDATE with uniqueness check to avoid constraint violations
        conn.execute(
            """
            UPDATE dim_tracks AS d
            SET track_isrc = u.isrc
            FROM df_isrc AS u
            WHERE d.track_id = u.track_id
              AND d.track_isrc IS NULL
              AND u.isrc IS NOT NULL
              AND NOT EXISTS (
                SELECT 1 FROM dim_tracks d2
                WHERE d2.track_isrc = u.isrc AND d2.track_id <> d.track_id
              )
            """
        )

        conn.execute("COMMIT;")
        return int(isrc_to_set)
    except Exception as e:
        conn.execute("ROLLBACK;")
        logging.error("Error updating ISRCs: %s", e)
        raise
    finally:
        conn.close()


def populate_duration_and_explicit(
    *,
    db_path: str | Path,
    client_id: str | None = None,
    client_secret: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> tuple[int, int]:
    """Populate `dim_tracks.duration_ms` and `dim_tracks.explicit` when NULL.

    Fetches track metadata for tracks missing either value and updates them.

    Returns a tuple: (duration_rows_updated, explicit_rows_updated).
    """
    # 1) Discover targets from the DB
    conn = duckdb.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT track_id
            FROM dim_tracks
            WHERE (duration_ms IS NULL OR explicit IS NULL)
            ORDER BY track_id
            """
        ).fetchall()
    finally:
        conn.close()

    spotify_ids: list[str] = [r[0] for r in rows if r and r[0]]
    if limit is not None:
        spotify_ids = spotify_ids[: max(0, int(limit))]
    if not spotify_ids:
        return (0, 0)

    # 2) Fetch metadata (uses cache when available)
    collector = SpotifyDataCollector(
        client_id=client_id, client_secret=client_secret, cache_dir=cache_dir
    )
    tracks = collector.fetch_tracks(spotify_ids)

    # 3) Build update mapping
    records: list[tuple[str, int | None, bool | None]] = []
    for t in tracks:
        tid = t.get("id")
        if not tid:
            continue
        dur = t.get("duration_ms")
        try:
            dur_int = int(dur) if dur is not None else None
        except Exception:
            dur_int = None
        explicit_val = t.get("explicit")
        explicit_bool = bool(explicit_val) if explicit_val is not None else None
        records.append((tid, dur_int, explicit_bool))

    if not records:
        return (0, 0)

    df_updates = pd.DataFrame(records, columns=["track_id", "duration_ms", "explicit"])
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("BEGIN TRANSACTION;")
        conn.register("df_updates", df_updates)

        # Pre-compute how many rows will be newly populated
        duration_to_set = conn.execute(
            """
            SELECT COUNT(*)
            FROM dim_tracks d
            JOIN df_updates u ON d.track_id = u.track_id
            WHERE d.duration_ms IS NULL AND u.duration_ms IS NOT NULL
            """
        ).fetchall()[0][0]
        explicit_to_set = conn.execute(
            """
            SELECT COUNT(*)
            FROM dim_tracks d
            JOIN df_updates u ON d.track_id = u.track_id
            WHERE d.explicit IS NULL AND u.explicit IS NOT NULL
            """
        ).fetchall()[0][0]

        conn.execute(
            """
            UPDATE dim_tracks AS d
            SET
              duration_ms = COALESCE(d.duration_ms, u.duration_ms),
              explicit     = COALESCE(d.explicit, u.explicit)
            FROM df_updates AS u
            WHERE d.track_id = u.track_id
              AND (d.duration_ms IS NULL OR d.explicit IS NULL)
            """
        )
        conn.execute("COMMIT;")
        return int(duration_to_set), int(explicit_to_set)
    finally:
        conn.close()


def populate_track_albums(
    *,
    db_path: str | Path,
    client_id: str | None = None,
    client_secret: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Populate `dim_tracks.album_id` and upsert albums into `dim_albums`.

    Strategy:
    - Find tracks with NULL `album_id`.
    - Fetch track metadata, extract album IDs/names/years.
    - Insert missing albums into `dim_albums` (anti-join).
    - Update `dim_tracks.album_id` where NULL.

    Returns counts: {"albums_inserted": x, "tracks_updated": y}.
    """
    # 1) Discover targets
    conn = duckdb.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT track_id
            FROM dim_tracks
            WHERE album_id IS NULL
            ORDER BY track_id
            """
        ).fetchall()
    finally:
        conn.close()

    track_ids: list[str] = [r[0] for r in rows if r and r[0]]
    if limit is not None:
        track_ids = track_ids[: max(0, int(limit))]
    if not track_ids:
        return {"albums_inserted": 0, "tracks_updated": 0}

    # 2) Fetch track metadata
    collector = SpotifyDataCollector(
        client_id=client_id, client_secret=client_secret, cache_dir=cache_dir
    )
    tracks = collector.fetch_tracks(track_ids)

    # 3) Build frames for albums and track->album mapping
    album_rows: list[tuple[str, str, int | None]] = []
    track_album_rows: list[tuple[str, str]] = []
    for t in tracks:
        tid = t.get("id")
        album = t.get("album") or {}
        aid = album.get("id")
        aname_raw = album.get("name")
        # Parse release year (YYYY prefix of release_date)
        release_date = album.get("release_date")
        try:
            release_year = int(str(release_date)[:4]) if release_date else None
        except Exception:
            release_year = None
        if aid:
            aname = (
                aname_raw
                if (aname_raw is not None and str(aname_raw).strip())
                else f"spotify:{aid}"
            )
            album_rows.append((aid, aname, release_year))
        if tid and aid:
            track_album_rows.append((tid, aid))

    if not track_album_rows:
        return {"albums_inserted": 0, "tracks_updated": 0}

    df_albums = pd.DataFrame(
        album_rows, columns=["album_id", "album_name", "release_year"]
    ).drop_duplicates(subset=["album_id"], keep="first")
    df_track_album = pd.DataFrame(
        track_album_rows, columns=["track_id", "album_id"]
    ).drop_duplicates(subset=["track_id"], keep="first")

    # Ensure proper data types to avoid DuckDB ART index issues
    df_albums = df_albums.astype({"album_id": "string", "album_name": "string"})
    df_track_album = df_track_album.astype({"track_id": "string", "album_id": "string"})

    # 4) Apply DB changes
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("BEGIN TRANSACTION;")
        conn.register("df_albums", df_albums)
        conn.register("df_track_album", df_track_album)

        albums_to_insert = conn.execute(
            """
            SELECT COUNT(*)
            FROM df_albums a
            ANTI JOIN dim_albums d ON d.album_id = a.album_id
            """
        ).fetchall()[0][0]

        tracks_to_update = conn.execute(
            """
            SELECT COUNT(*)
            FROM dim_tracks d
            JOIN df_track_album u ON d.track_id = u.track_id
            WHERE d.album_id IS NULL AND u.album_id IS NOT NULL
            """
        ).fetchall()[0][0]

        conn.execute(
            """
            INSERT INTO dim_albums (album_id, album_name, release_year, label)
            SELECT a.album_id, a.album_name, a.release_year, NULL
            FROM df_albums a
            ANTI JOIN dim_albums d ON d.album_id = a.album_id
            """
        )

        conn.execute(
            """
            UPDATE dim_tracks AS d
            SET album_id = COALESCE(d.album_id, u.album_id)
            FROM df_track_album AS u
            WHERE d.track_id = u.track_id AND d.album_id IS NULL
            """
        )

        conn.execute("COMMIT;")
        return {"albums_inserted": int(albums_to_insert), "tracks_updated": int(tracks_to_update)}
    finally:
        conn.close()


def populate_track_artists(
    *,
    db_path: str | Path,
    client_id: str | None = None,
    client_secret: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Populate `dim_artists` and `bridge_track_artists` from track metadata.

    Strategy:
    - Find tracks that currently have no artist bridge rows.
    - Fetch track metadata and extract artist IDs/names and roles.
    - Insert missing artists into `dim_artists` (anti-join).
    - Insert missing bridge rows into `bridge_track_artists` (anti-join).

    Returns counts: {"artists_inserted": x, "bridges_inserted": y}.
    """
    # 1) Identify tracks lacking any artist bridges
    conn = duckdb.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT t.track_id
            FROM dim_tracks t
            LEFT JOIN bridge_track_artists b ON b.track_id = t.track_id
            WHERE b.track_id IS NULL
            ORDER BY t.track_id
            """
        ).fetchall()
    finally:
        conn.close()

    track_ids: list[str] = [r[0] for r in rows if r and r[0]]
    if limit is not None:
        track_ids = track_ids[: max(0, int(limit))]
    if not track_ids:
        return {"artists_inserted": 0, "bridges_inserted": 0}

    # 2) Fetch tracks metadata
    collector = SpotifyDataCollector(
        client_id=client_id, client_secret=client_secret, cache_dir=cache_dir
    )
    tracks = collector.fetch_tracks(track_ids)

    # 3) Build frames for artists and bridges
    artist_rows: list[tuple[str, str]] = []
    bridge_rows: list[tuple[str, str, str]] = []  # track_id, artist_id, role
    for t in tracks:
        tid = t.get("id")
        artists = t.get("artists") or []
        for idx, a in enumerate(artists):
            aid = a.get("id")
            aname_raw = a.get("name")
            if not aid:
                continue
            role = "primary" if idx == 0 else "feature"
            aname = (
                aname_raw
                if (aname_raw is not None and str(aname_raw).strip())
                else f"spotify:{aid}"
            )
            artist_rows.append((aid, aname))
            if tid:
                bridge_rows.append((tid, aid, role))

    if not bridge_rows:
        return {"artists_inserted": 0, "bridges_inserted": 0}

    # Deduplicate artist and bridge rows in Python
    seen_artists: set[str] = set()
    unique_artists: list[tuple[str, str]] = []
    for aid, aname in artist_rows:
        if aid not in seen_artists:
            seen_artists.add(aid)
            unique_artists.append((aid, aname))

    unique_bridges = list(set(bridge_rows))  # Remove duplicates

    # 4) Apply DB changes using batch inserts to avoid DataFrame registration issues
    conn = duckdb.connect(str(db_path))
    try:
        # Get existing data to compute what needs inserting
        existing_artists = {
            r[0] for r in conn.execute("SELECT artist_id FROM dim_artists").fetchall()
        }
        existing_tracks = {r[0] for r in conn.execute("SELECT track_id FROM dim_tracks").fetchall()}
        bridge_results = conn.execute(
            "SELECT track_id, artist_id, role FROM bridge_track_artists"
        ).fetchall()
        existing_bridges = {(r[0], r[1], r[2]) for r in bridge_results}

        # Filter to only new artists
        new_artists = [(aid, aname) for aid, aname in unique_artists if aid not in existing_artists]

        # Filter to only new bridges where track exists
        new_bridges = [
            (tid, aid, role)
            for tid, aid, role in unique_bridges
            if (tid, aid, role) not in existing_bridges and tid in existing_tracks
        ]

        artists_to_insert = len(new_artists)
        bridges_to_insert = len(new_bridges)

        # Insert artists using executemany in batches
        batch_size = 1000
        if new_artists:
            for i in range(0, len(new_artists), batch_size):
                batch = new_artists[i : i + batch_size]
                conn.executemany(
                    "INSERT INTO dim_artists (artist_id, artist_name) VALUES (?, ?)", batch
                )

        # For bridge_track_artists: drop indexes, insert, recreate indexes.
        # This works around DuckDB ART index corruption during bulk inserts.
        if new_bridges:
            dropped_indexes = False
            try:
                conn.execute("DROP INDEX IF EXISTS idx_bridge_track_role")
                conn.execute("DROP INDEX IF EXISTS idx_bridge_artist_role")
                dropped_indexes = True
            except Exception as e:
                logging.warning("Failed to drop indexes (may not exist): %s", e)

            try:
                # One transaction, so a failure part-way through does not leave
                # half the bridge rows behind.
                conn.execute("BEGIN TRANSACTION")
                bridge_batch_size = 5000  # Larger batches are fine without indexes
                for i in range(0, len(new_bridges), bridge_batch_size):
                    batch = new_bridges[i : i + bridge_batch_size]
                    conn.executemany(
                        "INSERT INTO bridge_track_artists (track_id, artist_id, role) "
                        "VALUES (?, ?, ?)",
                        batch,
                    )
                conn.execute("COMMIT")
            except Exception:
                with contextlib.suppress(Exception):
                    conn.execute("ROLLBACK")
                raise
            finally:
                # Recreated in `finally`, not on the success path only. A
                # mid-insert failure used to return the database to the user
                # with its bridge indexes still dropped, and say nothing.
                if dropped_indexes:
                    try:
                        conn.execute(
                            "CREATE INDEX IF NOT EXISTS idx_bridge_track_role "
                            "ON bridge_track_artists(track_id, role)"
                        )
                        conn.execute(
                            "CREATE INDEX IF NOT EXISTS idx_bridge_artist_role "
                            "ON bridge_track_artists(artist_id, role)"
                        )
                    except Exception as e:
                        logging.error(
                            "Could not recreate bridge indexes; the database is left "
                            "without them. Re-run `slopify init-db` to restore: %s",
                            e,
                        )

        return {
            "artists_inserted": artists_to_insert,
            "bridges_inserted": bridges_to_insert,
        }
    except Exception as e:
        logging.error(f"Error in populate_track_artists: {e}")
        raise
    finally:
        conn.close()


def populate_track_metadata(
    *,
    db_path: str | Path,
    client_id: str | None = None,
    client_secret: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Populate ISRC, duration_ms, and explicit in one pass.

    Fetches track metadata once for all tracks missing any of the three fields,
    then applies targeted updates while respecting uniqueness of `track_isrc`.

    Returns counts: {"isrc": x, "duration_ms": y, "explicit": z}.
    """
    # 1) Identify targets
    conn = duckdb.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT track_id
            FROM dim_tracks
            WHERE (track_isrc IS NULL OR duration_ms IS NULL OR explicit IS NULL)
            ORDER BY track_id
            """
        ).fetchall()
    finally:
        conn.close()

    spotify_ids: list[str] = [r[0] for r in rows if r and r[0]]
    if limit is not None:
        spotify_ids = spotify_ids[: max(0, int(limit))]
    if not spotify_ids:
        return {"isrc": 0, "duration_ms": 0, "explicit": 0}

    # 2) Fetch metadata via cache-aware collector
    collector = SpotifyDataCollector(
        client_id=client_id, client_secret=client_secret, cache_dir=cache_dir
    )
    tracks = collector.fetch_tracks(spotify_ids)

    # 3) Build frames
    recs: list[tuple[str, str | None, int | None, bool | None]] = []
    for t in tracks:
        tid = t.get("id")
        if not tid:
            continue
        isrc = (t.get("external_ids") or {}).get("isrc")
        dur_raw = t.get("duration_ms")
        try:
            duration_ms = int(dur_raw) if dur_raw is not None else None
        except Exception:
            duration_ms = None
        explicit_val = t.get("explicit")
        explicit_bool = bool(explicit_val) if explicit_val is not None else None
        recs.append((tid, isrc, duration_ms, explicit_bool))

    if not recs:
        return {"isrc": 0, "duration_ms": 0, "explicit": 0}

    df_all = pd.DataFrame(recs, columns=["track_id", "track_isrc", "duration_ms", "explicit"])

    # Deduplicate on track_id, the actual primary key. This used to drop
    # duplicates by ISRC, to avoid a UNIQUE constraint on dim_tracks.track_isrc
    # that DDL.sql does not have -- so only one release per recording ever got
    # its ISRC written. The others stayed NULL, were re-selected on every run,
    # and (now that ISRC is the entity key) failed to merge with their siblings.
    # One ISRC legitimately covers several track_ids: 14,560 of them here.
    df_isrc = df_all.dropna(subset=["track_isrc"]).copy()
    if not df_isrc.empty:
        df_isrc = df_isrc.sort_values("track_id").drop_duplicates(subset=["track_id"], keep="first")

    # 4) Apply updates in a single transaction
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("BEGIN TRANSACTION;")
        conn.register("df_all", df_all)
        if not df_isrc.empty:
            conn.register("df_isrc", df_isrc[["track_id", "track_isrc"]])

        # Counts to be set (pre-update)
        isrc_to_set = 0
        if not df_isrc.empty:
            isrc_to_set = conn.execute(
                """
                SELECT COUNT(*)
                FROM dim_tracks d
                JOIN df_isrc u ON d.track_id = u.track_id
                WHERE d.track_isrc IS NULL
                  AND u.track_isrc IS NOT NULL
                  AND NOT EXISTS (
                        SELECT 1 FROM dim_tracks d2 WHERE d2.track_isrc = u.track_isrc
                  )
                """
            ).fetchall()[0][0]

        duration_to_set = conn.execute(
            """
            SELECT COUNT(*)
            FROM dim_tracks d
            JOIN df_all u ON d.track_id = u.track_id
            WHERE d.duration_ms IS NULL AND u.duration_ms IS NOT NULL
            """
        ).fetchall()[0][0]
        explicit_to_set = conn.execute(
            """
            SELECT COUNT(*)
            FROM dim_tracks d
            JOIN df_all u ON d.track_id = u.track_id
            WHERE d.explicit IS NULL AND u.explicit IS NOT NULL
            """
        ).fetchall()[0][0]

        # Updates
        if not df_isrc.empty:
            conn.execute(
                """
                UPDATE dim_tracks AS d
                SET track_isrc = u.track_isrc
                FROM df_isrc AS u
                WHERE d.track_id = u.track_id
                  AND d.track_isrc IS NULL
                  AND NOT EXISTS (
                        SELECT 1 FROM dim_tracks d2 WHERE d2.track_isrc = u.track_isrc
                  )
                """
            )

        conn.execute(
            """
            UPDATE dim_tracks AS d
            SET
              duration_ms = COALESCE(d.duration_ms, u.duration_ms),
              explicit     = COALESCE(d.explicit, u.explicit)
            FROM df_all AS u
            WHERE d.track_id = u.track_id
              AND (d.duration_ms IS NULL OR d.explicit IS NULL)
            """
        )

        conn.execute("COMMIT;")
        return {
            "isrc": int(isrc_to_set),
            "duration_ms": int(duration_to_set),
            "explicit": int(explicit_to_set),
        }
    finally:
        conn.close()


def populate_tracks_from_cached_albums(
    *,
    db_path: str | Path,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Load tracks listed inside cached album JSONs into `dim_tracks`.

    - Scans `cache_dir/albums/*.json` for album payloads.
    - Extracts each track from `album["tracks"]["items"]` with basic metadata.
    - Inserts missing rows into `dim_tracks` and fills NULL metadata for existing rows.

    Returns counts: {"albums_scanned": a, "tracks_inserted": i, "tracks_updated": u}.
    """
    # Determine cache directory (default to collector default)
    cache_env = os.getenv("SPOTIFY_API_CACHE_DIR")
    cache_root = Path(cache_dir or cache_env or "data/api/cache")
    albums_dir = cache_root / "albums"
    if not albums_dir.exists():
        return {"albums_scanned": 0, "tracks_inserted": 0, "tracks_updated": 0}

    album_files = sorted(albums_dir.glob("*.json"))
    if limit is not None:
        album_files = album_files[: max(0, int(limit))]

    rows: list[tuple[str, str, str | None, int | None, bool | None]] = []
    albums_scanned = 0
    unreadable = 0
    for path in album_files:
        try:
            with open(path, encoding="utf-8") as f:
                album = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            # Counted, not silently skipped: a corrupt cache otherwise just
            # looks like a smaller catalogue.
            unreadable += 1
            logging.warning("Skipping unreadable album cache file %s: %s", path.name, e)
            continue
        albums_scanned += 1
        aid = album.get("id")
        tracks_obj = album.get("tracks") or {}
        items = tracks_obj.get("items") or []
        for t in items:
            tid = t.get("id")
            if not tid:
                continue
            name_raw = t.get("name")
            name = (
                name_raw if (name_raw is not None and str(name_raw).strip()) else f"spotify:{tid}"
            )
            dur = t.get("duration_ms")
            try:
                duration_ms = int(dur) if dur is not None else None
            except Exception:
                duration_ms = None
            explicit_val = t.get("explicit")
            explicit_bool = bool(explicit_val) if explicit_val is not None else None
            rows.append((tid, name, aid, duration_ms, explicit_bool))

    if not rows:
        return {"albums_scanned": albums_scanned, "tracks_inserted": 0, "tracks_updated": 0}

    df_tracks = pd.DataFrame(
        rows, columns=["track_id", "track_name", "album_id", "duration_ms", "explicit"]
    ).drop_duplicates(subset=["track_id"], keep="first")

    # Ensure proper data types to avoid DuckDB ART index issues
    df_tracks = df_tracks.astype(
        {"track_id": "string", "track_name": "string", "album_id": "string"}
    )

    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("BEGIN TRANSACTION;")
        conn.register("df_tracks", df_tracks)

        tracks_to_insert = conn.execute(
            """
            SELECT COUNT(*)
            FROM df_tracks t
            ANTI JOIN dim_tracks d ON d.track_id = t.track_id
            """
        ).fetchall()[0][0]

        tracks_to_update = conn.execute(
            """
            SELECT COUNT(*)
            FROM dim_tracks d
            JOIN df_tracks u ON d.track_id = u.track_id
            WHERE (d.album_id IS NULL AND u.album_id IS NOT NULL)
               OR (d.duration_ms IS NULL AND u.duration_ms IS NOT NULL)
               OR (d.explicit IS NULL AND u.explicit IS NOT NULL)
               OR (d.track_name IS NULL AND u.track_name IS NOT NULL)
            """
        ).fetchall()[0][0]

        conn.execute(
            """
            INSERT INTO dim_tracks (track_id, track_name, album_id, duration_ms, explicit)
            SELECT t.track_id, t.track_name, t.album_id, t.duration_ms, t.explicit
            FROM df_tracks t
            ANTI JOIN dim_tracks d ON d.track_id = t.track_id
            """
        )

        conn.execute(
            """
            UPDATE dim_tracks AS d
            SET
              track_name  = COALESCE(d.track_name, u.track_name),
              album_id    = COALESCE(d.album_id, u.album_id),
              duration_ms = COALESCE(d.duration_ms, u.duration_ms),
              explicit    = COALESCE(d.explicit, u.explicit)
            FROM df_tracks AS u
            WHERE d.track_id = u.track_id
              AND (d.album_id IS NULL OR d.duration_ms IS NULL OR d.explicit IS NULL OR d.track_name IS NULL)
            """
        )

        conn.execute("COMMIT;")
        if unreadable:
            logging.warning("%d album cache file(s) were unreadable and skipped", unreadable)
        return {
            "albums_scanned": int(albums_scanned),
            "tracks_inserted": int(tracks_to_insert),
            "tracks_updated": int(tracks_to_update),
        }
    finally:
        conn.close()


def fetch_artist_cache(
    *,
    db_path: str | Path,
    client_id: str | None = None,
    client_secret: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
    max_workers: int = 1,
) -> dict[str, int]:
    """Fetch and cache Spotify artist JSONs for every artist in `dim_artists`.

    This is the step that fills `cache_dir/artists/`, which
    :func:`populate_artist_genre_evidence_from_cache` then reads. Without it the
    genre pipeline has no input on a fresh install.

    Args:
        db_path: Path to DuckDB database file.
        client_id: Spotify Client ID (falls back to env `SPOTIFY_CLIENT_ID`).
        client_secret: Spotify Client Secret (falls back to env `SPOTIFY_CLIENT_SECRET`).
        cache_dir: Optional cache directory override.
        limit: Optional cap on the number of artists to fetch.
        max_workers: Concurrent worker threads for API requests.

    Returns:
        Counts: {"artists_in_db": n, "already_cached": c, "fetched": f}.
    """
    collector = SpotifyDataCollector(
        client_id=client_id,
        client_secret=client_secret,
        cache_dir=cache_dir,
        max_workers=max_workers,
    )

    conn = duckdb.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT artist_id FROM dim_artists WHERE artist_id IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()

    artist_ids = [r[0] for r in rows if r[0]]
    total = len(artist_ids)
    if limit is not None:
        artist_ids = artist_ids[: max(0, int(limit))]

    already = collector._get_cached_ids("artists")
    to_fetch = [a for a in artist_ids if a not in already]
    cached_count = len(artist_ids) - len(to_fetch)

    if not to_fetch:
        logging.info("All %d requested artists are already cached", len(artist_ids))
        return {"artists_in_db": total, "already_cached": cached_count, "fetched": 0}

    before = len(collector._get_cached_ids("artists"))
    collector.fetch_artists(to_fetch)
    after = len(collector._get_cached_ids("artists"))

    return {
        "artists_in_db": total,
        "already_cached": cached_count,
        "fetched": after - before,
    }


def fetch_album_cache(
    *,
    db_path: str | Path,
    client_id: str | None = None,
    client_secret: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
    max_workers: int = 1,
) -> dict[str, int]:
    """Fetch and cache Spotify album JSONs for every album in `dim_albums`.

    This fills `cache_dir/albums/`, which
    :func:`populate_tracks_from_cached_albums` then reads. Like the artist
    cache, nothing reachable from the CLI used to write it, so
    `ingest-tracks-from-albums` had no input on a fresh install.

    Args:
        db_path: Path to DuckDB database file.
        client_id: Spotify Client ID (falls back to env `SPOTIFY_CLIENT_ID`).
        client_secret: Spotify Client Secret (falls back to env `SPOTIFY_CLIENT_SECRET`).
        cache_dir: Optional cache directory override.
        limit: Optional cap on the number of albums to fetch.
        max_workers: Concurrent worker threads for API requests.

    Returns:
        Counts: {"albums_in_db": n, "already_cached": c, "fetched": f}.
    """
    collector = SpotifyDataCollector(
        client_id=client_id,
        client_secret=client_secret,
        cache_dir=cache_dir,
        max_workers=max_workers,
    )

    conn = duckdb.connect(str(db_path))
    try:
        rows = conn.execute("SELECT album_id FROM dim_albums WHERE album_id IS NOT NULL").fetchall()
    finally:
        conn.close()

    album_ids = [r[0] for r in rows if r[0]]
    total = len(album_ids)
    if limit is not None:
        album_ids = album_ids[: max(0, int(limit))]

    already = collector._get_cached_ids("albums")
    to_fetch = [a for a in album_ids if a not in already]
    cached_count = len(album_ids) - len(to_fetch)

    if not to_fetch:
        logging.info("All %d requested albums are already cached", len(album_ids))
        return {"albums_in_db": total, "already_cached": cached_count, "fetched": 0}

    before = len(collector._get_cached_ids("albums"))
    collector.fetch_albums(to_fetch)
    after = len(collector._get_cached_ids("albums"))

    return {
        "albums_in_db": total,
        "already_cached": cached_count,
        "fetched": after - before,
    }


def populate_artist_genre_evidence_from_cache(
    *,
    db_path: str | Path,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Ingest artist genres from cached Spotify artist JSONs into `tag_evidence`.

    - Scans `cache_dir/artists/*.json`.
    - For each artist JSON, reads the `genres` list.
    - Inserts rows into `tag_evidence` with:
        entity_type='artist', entity_key=<artist_id>, source='spotify',
        tag_raw=<genre>, tag_kind='genre', weight_raw=1.0, observed_at=NOW.

    Returns counts: {"artists_scanned": a, "rows_inserted": i}.
    """
    cache_env = os.getenv("SPOTIFY_API_CACHE_DIR")
    cache_root = Path(cache_dir or cache_env or "data/api/cache")
    artists_dir = cache_root / "artists"
    if not artists_dir.exists():
        return {"artists_scanned": 0, "rows_inserted": 0}

    files = sorted(artists_dir.glob("*.json"))
    if limit is not None:
        files = files[: max(0, int(limit))]

    now = pd.Timestamp.utcnow().to_pydatetime().replace(tzinfo=None, microsecond=0)
    rows: list[tuple[str, str, str, str, str, float, str]] = []
    artists_scanned = 0
    unreadable = 0
    for path in files:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            unreadable += 1
            logging.warning("Skipping unreadable artist cache file %s: %s", path.name, e)
            continue
        artists_scanned += 1
        aid = data.get("id")
        genres = data.get("genres") or []
        if not aid or not isinstance(genres, list):
            continue
        for g in genres:
            if not g or not str(g).strip():
                continue
            rows.append(
                (
                    "artist",
                    str(aid),
                    "spotify",
                    str(g),
                    "genre",
                    1.0,
                    now.isoformat(sep=" ", timespec="seconds"),
                )
            )

    if not rows:
        return {"artists_scanned": artists_scanned, "rows_inserted": 0}

    df = pd.DataFrame(
        rows,
        columns=[
            "entity_type",
            "entity_key",
            "source",
            "tag_raw",
            "tag_kind",
            "weight_raw",
            "observed_at",
        ],
    )

    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("BEGIN TRANSACTION;")
        conn.register("df_evidence", df)

        to_insert = conn.execute(
            """
            SELECT COUNT(*)
            FROM df_evidence e
            ANTI JOIN tag_evidence t
              ON t.entity_type = e.entity_type
             AND t.entity_key  = e.entity_key
             AND t.source      = e.source
             AND t.tag_raw     = e.tag_raw
             AND t.tag_kind    = e.tag_kind
            """
        ).fetchall()[0][0]

        conn.execute(
            """
            INSERT INTO tag_evidence (
                entity_type, entity_key, source, tag_raw, tag_kind, weight_raw, observed_at
            )
            SELECT e.entity_type, e.entity_key, e.source, e.tag_raw, e.tag_kind, e.weight_raw, e.observed_at
            FROM df_evidence e
            ANTI JOIN tag_evidence t
              ON t.entity_type = e.entity_type
             AND t.entity_key  = e.entity_key
             AND t.source      = e.source
             AND t.tag_raw     = e.tag_raw
             AND t.tag_kind    = e.tag_kind
            """
        )

        conn.execute("COMMIT;")
        if unreadable:
            logging.warning("%d artist cache file(s) were unreadable and skipped", unreadable)
        return {"artists_scanned": int(artists_scanned), "rows_inserted": int(to_insert)}
    finally:
        conn.close()


def populate_artist_genres_from_cache(
    *,
    db_path: str | Path,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
    source: str = "spotify",
) -> dict[str, int]:
    """Link artists to canonical genres in `artist_genres` using cached artist JSONs.

    Strategy:
    - Scan `cache_dir/artists/*.json` for artist payloads.
    - For each, read `id`, optional `name`, and `genres` list.
    - Map each raw genre tag to `dim_genres.genre_id` via `map_genre` for the given source.
    - Insert distinct `(artist_id, genre_id)` rows into `artist_genres` via anti-join.
      Only insert for artists that exist in `dim_artists` to satisfy FK.

    Returns counts: {"artists_scanned": a, "links_inserted": i, "unmapped_tags": u, "artists_missing_dim": m}.
    """
    cache_env = os.getenv("SPOTIFY_API_CACHE_DIR")
    cache_root = Path(cache_dir or cache_env or "data/api/cache")
    artists_dir = cache_root / "artists"
    if not artists_dir.exists():
        return {
            "artists_scanned": 0,
            "links_inserted": 0,
            "unmapped_tags": 0,
            "artists_missing_dim": 0,
        }

    files = sorted(artists_dir.glob("*.json"))
    if limit is not None:
        files = files[: max(0, int(limit))]

    # Load mapping dict from map_genre (source, tag_raw lowercased) -> genre_id
    conn = duckdb.connect(str(db_path))
    try:
        map_rows = conn.execute(
            """
            SELECT lower(tag_raw) AS tag_lc, genre_id
            FROM map_genre
            WHERE source = ?
            """,
            [source],
        ).fetchall()
        tag_to_genre: dict[str, int] = {
            str(tag_lc): int(genre_id) for (tag_lc, genre_id) in map_rows
        }
        # Also load dim_genres for direct child matches by name/slug
        dg_rows = conn.execute(
            """
            SELECT lower(name) AS name_lc, lower(slug) AS slug_lc, genre_id, COALESCE(level, -1) AS level
            FROM dim_genres
            WHERE COALESCE(active, TRUE)
            """
        ).fetchall()
        name_to_id: dict[str, int] = {}
        slug_to_id: dict[str, int] = {}
        level_by_id: dict[int, int] = {}
        for name_lc, slug_lc, gid, lvl in dg_rows:
            if isinstance(name_lc, str):
                name_to_id[name_lc] = int(gid)
            if isinstance(slug_lc, str):
                slug_to_id[slug_lc] = int(gid)
            level_by_id[int(gid)] = int(lvl)

        # Fetch existing artist IDs to satisfy FK
        artist_rows = conn.execute("SELECT artist_id FROM dim_artists").fetchall()
        existing_artists: set[str] = {r[0] for r in artist_rows if r and r[0]}
    finally:
        conn.close()

    rows: list[tuple[str, int]] = []
    artists_scanned = 0
    unmapped_tags = 0
    artists_missing_dim = 0
    unreadable = 0
    for path in files:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            unreadable += 1
            logging.warning("Skipping unreadable artist cache file %s: %s", path.name, e)
            continue
        aid = data.get("id")
        genres = data.get("genres") or []
        if not aid or not isinstance(genres, list):
            continue
        artists_scanned += 1
        if aid not in existing_artists:
            artists_missing_dim += 1
            continue
        for g in genres:
            if not g or not str(g).strip():
                continue
            raw = str(g).strip()
            glc = raw.lower()
            gid_parent = tag_to_genre.get(glc)
            matched_any = False
            if gid_parent is not None:
                rows.append((str(aid), int(gid_parent)))
                matched_any = True

            # Try direct child match by dim_genres name or slug (e.g., 'indie pop')
            # Slug policy follows load_genre_taxonomy: replace spaces with underscores only
            slug = raw.replace(" ", "_").lower()
            gid_child = name_to_id.get(glc) or slug_to_id.get(slug)
            if gid_child is not None:
                # Update to use level_by_id: only create direct link for level 1,
                # or level 0 only if no parent mapping exists for this tag
                level = level_by_id.get(gid_child, -1)
                if level == 1 or (level == 0 and gid_parent is None):
                    rows.append((str(aid), int(gid_child)))
                    matched_any = True

            if not matched_any:
                unmapped_tags += 1

    if not rows:
        return {
            "artists_scanned": artists_scanned,
            "links_inserted": 0,
            "unmapped_tags": unmapped_tags,
            "artists_missing_dim": artists_missing_dim,
        }

    df = pd.DataFrame(rows, columns=["artist_id", "genre_id"]).drop_duplicates()

    # Ensure proper data types to avoid DuckDB ART index issues
    df = df.astype({"artist_id": "string"})

    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("BEGIN TRANSACTION;")
        conn.register("df_links", df)

        to_insert = conn.execute(
            """
            SELECT COUNT(*)
            FROM df_links l
            ANTI JOIN artist_genres ag
              ON ag.artist_id = l.artist_id AND ag.genre_id = l.genre_id
            """
        ).fetchall()[0][0]

        conn.execute(
            """
            INSERT INTO artist_genres (artist_id, genre_id)
            SELECT l.artist_id, l.genre_id
            FROM df_links l
            -- Satisfy FKs explicitly, though we already filtered
            JOIN dim_artists a ON a.artist_id = l.artist_id
            JOIN dim_genres  g ON g.genre_id  = l.genre_id
            ANTI JOIN artist_genres ag
              ON ag.artist_id = l.artist_id AND ag.genre_id = l.genre_id
            """
        )

        conn.execute("COMMIT;")
        if unreadable:
            logging.warning("%d artist cache file(s) were unreadable and skipped", unreadable)
        return {
            "artists_scanned": int(artists_scanned),
            "links_inserted": int(to_insert),
            "unmapped_tags": int(unmapped_tags),
            "artists_missing_dim": int(artists_missing_dim),
        }
    finally:
        conn.close()
