"""Spotify API client, its cache-aware fetches, and the `populate_*` steps built on them."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep
from typing import Any, TypeVar

import duckdb
import pandas as pd
import requests
import spotipy
from dotenv import load_dotenv
from spotipy.exceptions import SpotifyException, SpotifyOauthError
from spotipy.oauth2 import SpotifyClientCredentials
from tqdm import tqdm

from src.api.cache import ApiCache, default_cache_root, iter_cached

# Only override existing environment variables in explicit local/test scenarios,
# matching dashboard/application.py and dashboard/conn.py. An unconditional
# override=True meant a CLI run always let .env win over the shell, so
# `MUSIC_DB=other.db slopify status` quietly used the .env value instead.
_should_override = os.environ.get("ENVIRONMENT", "") in ("local", "dev", "development", "test")
load_dotenv(override=_should_override)

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Track IDs resolved per round of a populate step. Each round's API payloads
# are reduced to a few columns and released before the next round starts, so
# peak memory no longer scales with the size of the library.
_TRACK_CHUNK = 5000
_ARTIST_CHUNK = 5000
_ALBUM_CHUNK = 500  # album payloads carry whole tracklists


class MissingCredentialsError(ValueError):
    """The Spotify API is needed but no client ID / secret is configured."""


class SpotifyFetchError(RuntimeError):
    """Some IDs could not be fetched from Spotify.

    Raised after everything that *was* fetched (or already cached) has been
    applied, so a run with failures still exits non-zero instead of printing
    counts and looking complete. The IDs are not marked dead; a re-run retries
    them.

    Attributes:
        failed_ids: Unfetched IDs by cache category.
        counts: The step's result counts, when it got far enough to have any.
    """

    def __init__(
        self,
        message: str,
        *,
        failed_ids: dict[str, list[str]] | None = None,
        counts: dict[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.failed_ids = failed_ids or {}
        self.counts = counts


@dataclass
class _BatchOutcome:
    """What became of one batch of IDs."""

    items: list[dict[str, Any]] = field(default_factory=list)
    dead: list[str] = field(default_factory=list)  # Spotify says these do not exist
    failed: list[str] = field(default_factory=list)  # not fetched; retry on a later run
    errors: list[str] = field(default_factory=list)

    def merge(self, other: _BatchOutcome) -> None:
        self.items.extend(other.items)
        self.dead.extend(other.dead)
        self.failed.extend(other.failed)
        self.errors.extend(other.errors)


def _chunks(items: list[T], size: int) -> Iterator[list[T]]:
    """Yield `items` in consecutive slices of at most `size`."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


class SpotifyDataCollector:
    """Collects and caches Spotify tracks, artists, and albums data.

    Use it as a context manager (or call :meth:`close`) so the cache
    connection is released. Credentials are only needed, and only checked,
    when something actually has to be requested from Spotify: a run served
    entirely from the cache works without them.
    """

    _TRACK_BATCH_SIZE: int = 50
    _ALBUM_BATCH_SIZE: int = 20
    _ARTIST_BATCH_SIZE: int = 50  # Increased from 20 to 50 (API max)
    _ALBUM_TRACKS_PAGE_SIZE: int = 50  # API max for /albums/{id}/tracks
    _DEFAULT_RATE_LIMIT_DELAY: float = 1.0  # Conservative default for rate limiting
    _MAX_REQUESTS_PER_30S: int = 50  # Conservative limit for 30s rolling window
    _REQUEST_WINDOW: float = 30.0
    _CIRCUIT_BREAKER_THRESHOLD: int = 3  # Consecutive 429s before cooldown
    _MAX_RATE_LIMIT_WAITS: int = 5  # Give up on a request after this many 429s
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
        """Initialize the collector.

        Args:
            client_id: Spotify API client ID (default: env `SPOTIFY_CLIENT_ID`).
            client_secret: Spotify API client secret (default: env `SPOTIFY_CLIENT_SECRET`).
            cache_dir: Optional cache directory override.
            rate_limit_delay: Minimum seconds between API requests. `0` disables
                the spacing. Default: env `SPOTIFY_API_RATE_DELAY`, else 1.0.
            max_workers: Maximum concurrent worker threads for API requests (default: 1).
                        Lower values are safer for rate limits, higher values are faster.
        """
        # Credentials are resolved now but only required on first API use.
        self._client_id = client_id or os.getenv("SPOTIFY_CLIENT_ID")
        self._client_secret = client_secret or os.getenv("SPOTIFY_CLIENT_SECRET")
        self._spotify_client: spotipy.Spotify | None = None
        self._client_lock = threading.Lock()

        # Allow configurable cache directory via arg or env, defaulting to repo path
        self.cache_dir: Path = default_cache_root(cache_dir)
        self.cache = ApiCache(self.cache_dir)

        # `is None`, not `or`: an explicit 0.0 used to fall through to the
        # 1s default.
        if rate_limit_delay is None:
            rate_limit_delay = float(
                os.getenv("SPOTIFY_API_RATE_DELAY", str(self._DEFAULT_RATE_LIMIT_DELAY))
            )
        self._rate_limit_delay = max(0.0, float(rate_limit_delay))
        # Baseline the adaptive delay decays back toward after a 429 burst.
        self._baseline_rate_limit_delay = self._rate_limit_delay
        self._max_workers = max(1, int(max_workers))

        # All pacing state below is guarded by `_request_lock` and measured on
        # the monotonic clock, so a wall-clock step (NTP, DST, a laptop waking
        # up) cannot produce a negative or enormous wait.
        self._request_lock = threading.Lock()
        self._last_request_time = float("-inf")
        self._request_timestamps: deque[float] = deque()
        self._consecutive_rate_limits: int = 0
        self._cooldown_until = float("-inf")

        # IDs that could not be fetched during this collector's lifetime, by
        # category, and why. See `raise_if_failed`.
        self.failed_ids: dict[str, list[str]] = {}
        self.fetch_errors: list[str] = []
        # Set when a failure cannot be fixed by trying the next batch (bad
        # credentials), so the rest of the run fails fast.
        self._abort_reason: str | None = None

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        """Close the cache connection."""
        self.cache.close()

    def __enter__(self) -> SpotifyDataCollector:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def spotify_client(self) -> spotipy.Spotify:
        """The Spotify client, built on first use.

        Raises:
            MissingCredentialsError: If no client ID / secret is configured.
        """
        if self._spotify_client is None:
            with self._client_lock:
                if self._spotify_client is None:
                    self._spotify_client = self._build_client()
        return self._spotify_client

    @spotify_client.setter
    def spotify_client(self, client: spotipy.Spotify | None) -> None:
        self._spotify_client = client

    def _build_client(self) -> spotipy.Spotify:
        if not self._client_id or not self._client_secret:
            raise MissingCredentialsError(
                "Missing Spotify credentials. Set SPOTIFY_CLIENT_ID and "
                "SPOTIFY_CLIENT_SECRET in the environment or pass them to SpotifyDataCollector()."
            )
        # All retrying is done in `_fetch_with_retry`. Left to itself spotipy
        # mounts a urllib3 Retry that honours `Retry-After` on 429/5xx with no
        # upper bound (Spotify has sent hours), sleeping inside the request
        # where neither `_MAX_RETRY_AFTER` nor the circuit breaker can see it.
        # `retries=0` alone is not enough: spotipy's status_forcelist cannot be
        # emptied, and with it urllib3 turns the first 429/5xx into a
        # RetryError that spotipy re-raises as a header-less 429. A plain
        # Session has no status_forcelist, so errors arrive as themselves.
        return spotipy.Spotify(
            auth_manager=SpotifyClientCredentials(
                client_id=self._client_id, client_secret=self._client_secret
            ),
            requests_session=requests.Session(),
            retries=0,
            status_retries=0,
        )

    # -- clock (overridden in tests) -----------------------------------------

    def _now(self) -> float:
        return monotonic()

    def _sleep(self, seconds: float) -> None:
        if seconds > 0:
            sleep(seconds)

    # -- cache helpers -------------------------------------------------------

    def _get_dead_ids(self, category: str) -> set[str]:
        """IDs the API has already failed to resolve (the negative cache).

        Recorded so that a permanently unresolvable ID is not re-requested on
        every subsequent run.
        """
        return self.cache.dead_ids(category)

    def _mark_dead(self, category: str, item_ids: list[str]) -> None:
        """Record IDs that the API returned as null so they are not re-fetched."""
        self.cache.mark_dead(category, item_ids)

    def _get_cached_ids(self, category: str) -> set[str]:
        """Every cached item ID in a category ('tracks', 'artists', 'albums')."""
        return self.cache.ids(category)

    def _save_cache(self, category: str, items: list[dict[str, Any]]) -> None:
        """Save items to the cache in one transaction.

        Items the API could not resolve come back as None; those are skipped
        (and recorded in the negative cache by the caller) rather than
        aborting the whole batch.
        """
        self.cache.put_many(category, items)

    def _chunk_list(self, items: list[str], size: int) -> list[list[str]]:
        """Split a list into smaller lists of a given size."""
        return list(_chunks(items, size))

    # -- pacing --------------------------------------------------------------

    def _rate_limited_request(self) -> None:
        """Enforce a minimum interval between API requests.

        The next request slot is reserved under the lock, but the wait happens
        outside it. Sleeping while holding the lock would serialize every
        worker, making ``max_workers > 1`` buy nothing.
        """
        with self._request_lock:
            now = self._now()
            slot = max(now, self._last_request_time + self._rate_limit_delay)
            self._last_request_time = slot
            wait = slot - now
        self._sleep(wait)

    def _check_request_budget(self) -> None:
        """Reserve a slot in the rolling 30s request window, waiting for one if needed.

        The slot is only ever taken under the lock with the count re-checked.
        The old version slept and then appended unconditionally, so every
        worker that had been waiting woke together and all of them went
        through, overshooting the cap by up to `max_workers - 1`.
        """
        while True:
            with self._request_lock:
                now = self._now()
                cutoff = now - self._REQUEST_WINDOW
                while self._request_timestamps and self._request_timestamps[0] <= cutoff:
                    self._request_timestamps.popleft()
                in_window = len(self._request_timestamps)
                if in_window < self._MAX_REQUESTS_PER_30S:
                    self._request_timestamps.append(now)
                    return
                sleep_time = self._request_timestamps[0] - cutoff + 0.1
            logger.info(
                "Approaching rate limit (%d requests in %.0fs), sleeping %.1fs",
                in_window,
                self._REQUEST_WINDOW,
                sleep_time,
            )
            self._sleep(sleep_time)

    def _check_circuit_breaker(self) -> None:
        """Wait out the cooldown if the circuit breaker is open.

        The breaker is one shared deadline. Workers used to each read the
        consecutive-429 counter and each sleep the full cooldown on their own,
        the first to wake zeroing the counter under the others.
        """
        while True:
            with self._request_lock:
                remaining = self._cooldown_until - self._now()
            if remaining <= 0:
                return
            self._sleep(remaining)

    def _handle_rate_limit_hit(self) -> None:
        """Record a 429: slow down, and open the circuit breaker on a run of them.

        Increases the delay between requests by 50% after each rate limit hit,
        up to a maximum of 5 seconds. After `_CIRCUIT_BREAKER_THRESHOLD`
        consecutive hits, every request waits until a shared deadline
        `_CIRCUIT_BREAKER_COOLDOWN` seconds away. Thread-safe.
        """
        with self._request_lock:
            self._consecutive_rate_limits += 1
            # Increase delay by 50% after each hit, up to 5s max
            new_delay = max(self._rate_limit_delay, min(self._rate_limit_delay * 1.5, 5.0))
            if new_delay != self._rate_limit_delay:
                logger.warning(
                    "Increasing rate limit delay from %.2fs to %.2fs",
                    self._rate_limit_delay,
                    new_delay,
                )
                self._rate_limit_delay = new_delay
            if self._consecutive_rate_limits >= self._CIRCUIT_BREAKER_THRESHOLD:
                logger.error(
                    "Circuit breaker triggered after %d consecutive rate limits. "
                    "Pausing all requests for %.0fs.",
                    self._consecutive_rate_limits,
                    self._CIRCUIT_BREAKER_COOLDOWN,
                )
                self._cooldown_until = max(
                    self._cooldown_until, self._now() + self._CIRCUIT_BREAKER_COOLDOWN
                )
                # The trip consumes the run; the next one starts counting afresh.
                self._consecutive_rate_limits = 0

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

    def _parse_retry_after(self, exc: SpotifyException, prior_waits: int) -> float:
        """Read a bounded wait from a 429's Retry-After header.

        The header may be absent or non-numeric, and an unbounded value would
        stall the run, so it is clamped to ``_MAX_RETRY_AFTER``.

        Args:
            exc: The 429 exception carrying the response headers.
            prior_waits: How many 429s this request has already waited out;
                the fallback doubles with each (1s, 2s, 4s, ...).

        Returns:
            Seconds to wait before retrying.
        """
        fallback = float(2 ** max(0, prior_waits))
        headers = getattr(exc, "headers", None) or {}
        try:
            retry_after = float(headers.get("Retry-After", fallback))
        except (TypeError, ValueError):
            retry_after = fallback
        if not 0 <= retry_after < float("inf"):  # negative, inf or NaN
            retry_after = fallback
        return min(retry_after, self._MAX_RETRY_AFTER)

    def _fetch_with_retry(self, call: Callable[[], T], max_retries: int = 3) -> T:
        """Make one API call with pacing, bounded retries and the circuit breaker.

        - 429: wait the (capped) Retry-After and try again, up to
          `_MAX_RATE_LIMIT_WAITS` responses. These do not use up `max_retries`.
        - 5xx and network errors: retry with exponential backoff, up to
          `max_retries` attempts in total. Spotipy's own retries are disabled,
          so this is the only place they are retried.
        - Anything else (400, 401, 403, 404, bad credentials) is not retried.

        Args:
            call: Zero-argument callable performing the request.
            max_retries: Maximum attempts for 5xx / network failures.

        Returns:
            Whatever `call` returns.

        Raises:
            SpotifyException: The last API error once retries are exhausted,
                or immediately for a non-retryable status.
            requests.exceptions.RequestException: The last network error.
        """
        attempt = 0
        rate_limit_waits = 0
        while True:
            self._check_circuit_breaker()
            # Proactively check request budget to avoid hitting rate limits
            self._check_request_budget()
            self._rate_limited_request()
            error: Exception
            try:
                result = call()
            except SpotifyException as e:
                status = e.http_status
                if status == 429:
                    self._handle_rate_limit_hit()
                    rate_limit_waits += 1
                    # Decide before sleeping: the last 429 used to cost up to
                    # a minute of waiting whose only outcome was to give up.
                    if rate_limit_waits >= self._MAX_RATE_LIMIT_WAITS:
                        raise
                    retry_after = self._parse_retry_after(e, rate_limit_waits - 1)
                    logger.warning(
                        "Rate limited. Retrying after %ss (rate-limit wait %d/%d)",
                        retry_after,
                        rate_limit_waits,
                        self._MAX_RATE_LIMIT_WAITS,
                    )
                    self._sleep(retry_after)
                    continue
                if not (isinstance(status, int) and 500 <= status < 600):
                    raise
                error = e
            except requests.exceptions.RequestException as e:
                error = e
            else:
                self._handle_successful_request()
                return result

            attempt += 1
            if attempt >= max_retries:
                raise error
            wait_time = float(2**attempt)
            logger.warning(
                "Request failed (attempt %d/%d): %s. Retrying after %ss",
                attempt,
                max_retries,
                error,
                wait_time,
            )
            self._sleep(wait_time)

    # -- fetching ------------------------------------------------------------

    def _fetch_cached(
        self,
        category: str,
        item_ids: list[str],
        batch_size: int,
        api_fn: Callable[[list[str]], list[Any]],
        complete_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch items by ID, serving from cache and fetching the remainder.

        IDs the API has previously returned as null are skipped via the negative
        cache. A batch that fails with a 400 (one malformed ID poisons the whole
        request) is bisected so the good IDs in it are still retrieved.

        IDs that could not be fetched are recorded in :attr:`failed_ids` (never
        in the negative cache) and the items that are available are returned;
        call :meth:`raise_if_failed` once they have been applied.

        Args:
            category: Cache category ('tracks', 'artists', 'albums').
            item_ids: IDs to retrieve.
            batch_size: Maximum IDs per API request.
            api_fn: Callable taking a list of IDs and returning a list of items
                in the same order, where unresolvable IDs come back as None.
            complete_fn: Optional step run on each fetched item before it is
                cached (albums use it to page in the rest of the tracklist).
                An item it raises on is treated as not fetched.

        Returns:
            List of item data dictionaries, excluding unresolvable IDs.

        Raises:
            SpotifyFetchError: If there were failures and nothing at all,
                cached or fetched, to return.
        """
        wanted = list(dict.fromkeys(item_ids))
        # One batched lookup; an unreadable entry comes back missing and is
        # refetched below. The cache is consulted before the negative cache:
        # an item that exists wins over a stale dead marker.
        cached = self.cache.get_many(category, wanted)
        dead = self._get_dead_ids(category)

        items: list[dict[str, Any]] = [cached[i] for i in wanted if i in cached]
        uncached = [i for i in wanted if i not in cached and i not in dead]
        skipped = len(wanted) - len(items) - len(uncached)
        if skipped:
            logger.info(
                "Skipping %d known-unresolvable %s id(s) from the negative cache",
                skipped,
                category,
            )

        batches = self._chunk_list(uncached, batch_size)
        if not batches:
            return items

        failed: list[str] = []
        errors: list[str] = []
        try:
            # Checked once, up front: without credentials every batch would
            # otherwise queue for its rate-limit slot just to fail.
            _ = self.spotify_client
        except MissingCredentialsError as e:
            failed, errors, batches = list(uncached), [str(e)], []

        if batches:
            with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
                futures = {
                    executor.submit(self._fetch_batch_resilient, batch, api_fn, complete_fn): batch
                    for batch in batches
                }
                for future in tqdm(
                    as_completed(futures), total=len(futures), desc=f"Fetching {category} batches"
                ):
                    batch = futures[future]
                    try:
                        outcome = future.result()
                    except Exception as e:  # a bug in the fetch path, not an API error
                        outcome = _BatchOutcome(failed=list(batch), errors=[repr(e)])

                    self._save_cache(category, outcome.items)
                    items.extend(outcome.items)
                    if outcome.dead:
                        logger.warning(
                            "Spotify returned no %s for %d id(s); recording as dead: %s",
                            category,
                            len(outcome.dead),
                            ", ".join(sorted(outcome.dead)),
                        )
                        self._mark_dead(category, sorted(outcome.dead))
                    if outcome.failed:
                        logger.error(
                            "Failed to fetch %d %s id(s): %s",
                            len(outcome.failed),
                            category,
                            outcome.errors[0] if outcome.errors else "unknown error",
                        )
                    failed.extend(outcome.failed)
                    errors.extend(outcome.errors)

        if failed:
            self.failed_ids.setdefault(category, []).extend(failed)
            self.fetch_errors.extend(errors)
            first_error = errors[0] if errors else "unknown error"
            # A run where nothing could be fetched must not look like "nothing
            # to do". Returning 0 updated rows with exit code 0 made a wrong
            # secret or a dropped network indistinguishable from an
            # already-complete database.
            if not items:
                raise SpotifyFetchError(
                    f"All {len(failed)} {category} id(s) failed to fetch; no data was fetched. "
                    f"First error: {first_error}. "
                    "Check SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET and network access.",
                    failed_ids={category: list(failed)},
                )
            # Otherwise hand back what there is: bad credentials must not stop
            # a run from applying what is already on disk (11 uncached ids once
            # blocked 46,660 cached ones). The caller applies it and then calls
            # `raise_if_failed`, so the run still exits non-zero.
            logger.error(
                "%d of %d uncached %s id(s) could not be fetched; continuing with the "
                "%d item(s) available. First error: %s. "
                "Check SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET and network access.",
                len(failed),
                len(uncached),
                category,
                len(items),
                first_error,
            )

        return items

    def raise_if_failed(self, counts: dict[str, int] | None = None) -> None:
        """Raise if any ID could not be fetched since this collector was created.

        Call it after applying whatever was fetched. Partial failures used to
        be logged and forgotten, so a run that fetched 9 batches of 10 printed
        its counts and exited 0.

        Args:
            counts: The step's result counts, included in the message and
                attached to the exception.

        Raises:
            SpotifyFetchError: If :attr:`failed_ids` is non-empty.
        """
        if not self.failed_ids:
            return
        summary = ", ".join(f"{len(ids)} {cat}" for cat, ids in sorted(self.failed_ids.items()))
        first_error = self.fetch_errors[0] if self.fetch_errors else "unknown error"
        applied = f" Applied before failing: {counts}." if counts is not None else ""
        raise SpotifyFetchError(
            f"Could not fetch {summary} id(s) from Spotify (first error: {first_error}). "
            "Everything that was fetched or already cached has been applied; "
            f"re-run to retry the rest.{applied}",
            failed_ids={cat: list(ids) for cat, ids in self.failed_ids.items()},
            counts=counts,
        )

    def _fetch_batch_resilient(
        self,
        batch: list[str],
        api_fn: Callable[[list[str]], list[Any]],
        complete_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> _BatchOutcome:
        """Fetch one batch, bisecting it if a malformed ID makes the API reject it.

        A single invalid ID causes Spotify to 400 the entire request. Splitting
        the batch isolates the bad ID instead of discarding every good ID with it.

        An ID is reported dead only on direct evidence that it does not exist:
        Spotify returned null in its position, or rejected a request for that
        ID alone with a 400. Every other failure (429, 401, 5xx, network)
        leaves its IDs in `failed`, to be retried on a later run. Bisection
        used to swallow any error from a half and return nothing for it, and
        the caller then wrote those perfectly good IDs to the negative cache
        for good.

        Args:
            batch: IDs to fetch.
            api_fn: Callable taking a list of IDs and returning a list of items.
            complete_fn: Optional per-item completion step; see `_fetch_cached`.

        Returns:
            The batch's items, dead IDs and failed IDs.
        """
        if self._abort_reason is not None:
            return _BatchOutcome(failed=list(batch), errors=[self._abort_reason])
        try:
            response = self._fetch_with_retry(lambda: api_fn(batch))
        except SpotifyException as e:
            if e.http_status == 400:
                if len(batch) == 1:
                    return _BatchOutcome(dead=list(batch))
                mid = len(batch) // 2
                logger.warning(
                    "Batch of %d rejected with 400; bisecting to isolate the bad id(s)",
                    len(batch),
                )
                outcome = _BatchOutcome()
                for half in (batch[:mid], batch[mid:]):
                    outcome.merge(self._fetch_batch_resilient(half, api_fn, complete_fn))
                return outcome
            if e.http_status in (401, 403):
                self._abort_reason = f"Spotify rejected the credentials: {e}"
            return _BatchOutcome(failed=list(batch), errors=[str(e)])
        except SpotifyOauthError as e:
            self._abort_reason = f"Spotify rejected the credentials: {e}"
            return _BatchOutcome(failed=list(batch), errors=[str(e)])
        except Exception as e:
            return _BatchOutcome(failed=list(batch), errors=[str(e) or repr(e)])

        outcome = _BatchOutcome()
        response = list(response or [])
        positional = len(response) == len(batch)
        returned: set[str] = set()
        for idx, item in enumerate(response):
            if isinstance(item, dict) and item.get("id"):
                returned.add(str(item["id"]))
                if complete_fn is not None:
                    try:
                        item = complete_fn(item)
                    except Exception as e:
                        outcome.failed.append(batch[idx] if positional else str(item["id"]))
                        outcome.errors.append(str(e) or repr(e))
                        continue
                outcome.items.append(item)
            elif positional and item is None:
                outcome.dead.append(batch[idx])
        if not positional:
            # Nothing says which ID a missing entry belonged to, so none of
            # them can be called dead.
            missing = sorted(set(batch) - returned)
            if missing:
                outcome.failed.extend(missing)
                outcome.errors.append(
                    f"Spotify returned {len(response)} item(s) for {len(batch)} id(s)"
                )
        return outcome

    def _complete_album(self, album: dict[str, Any]) -> dict[str, Any]:
        """Page in the rest of an album's tracklist.

        `/albums` embeds only the first 50 tracks and points at the rest with
        `tracks.next`. Ignoring it silently dropped tracks 51+ of every large
        album from `dim_tracks`.

        Args:
            album: An album object as returned by `/albums`.

        Returns:
            The same object with `tracks.items` complete and `tracks.next` cleared.

        Raises:
            SpotifyException: If a page could not be fetched; the album must
                then not be cached as if it were whole.
        """
        if not album_tracklist_truncated(album):
            return album
        album_id = album["id"]
        tracks = album["tracks"]
        items = list(tracks.get("items") or [])
        total = _tracklist_total(album)
        more = True
        while more:
            offset = len(items)
            page = self._fetch_with_retry(
                lambda _offset=offset: self.spotify_client.album_tracks(
                    album_id, limit=self._ALBUM_TRACKS_PAGE_SIZE, offset=_offset
                )
            )
            page = page or {}
            new_items = page.get("items") or []
            items.extend(new_items)
            if isinstance(page.get("total"), int):
                total = page["total"]
            # An empty page ends the loop whatever `next`/`total` claim.
            more = bool(new_items) and (
                bool(page.get("next")) or (total is not None and len(items) < total)
            )
        tracks["items"] = items
        tracks["next"] = None
        tracks["offset"] = 0
        tracks["limit"] = len(items)
        # Every page has been read, so this is the total, whatever was claimed;
        # leaving a larger claim would have the album re-paged on every run.
        tracks["total"] = len(items)
        return album

    def complete_cached_albums(self, album_ids: list[str], limit: int | None = None) -> int:
        """Finish the tracklists of albums that were cached truncated.

        Albums cached before `tracks.next` was paged hold only their first 50
        tracks. This re-reads the given cached albums and pages in the rest
        for the ones that need it. Failures are recorded in
        :attr:`failed_ids`, not raised.

        Args:
            album_ids: Album IDs to check.
            limit: Complete at most this many albums.

        Returns:
            The number of albums whose tracklist was completed.
        """
        completed = 0
        for chunk in _chunks(list(dict.fromkeys(album_ids)), _ALBUM_CHUNK):
            for album_id, album in self.cache.get_many("albums", chunk).items():
                if not album_tracklist_truncated(album):
                    continue
                if limit is not None and completed >= limit:
                    return completed
                if self._abort_reason is not None:
                    self.failed_ids.setdefault("albums", []).append(album_id)
                    continue
                try:
                    whole = self._complete_album(album)
                except Exception as e:
                    logger.error("Could not complete the tracklist of album %s: %s", album_id, e)
                    if isinstance(e, MissingCredentialsError | SpotifyOauthError) or (
                        isinstance(e, SpotifyException) and e.http_status in (401, 403)
                    ):
                        self._abort_reason = str(e)
                    self.failed_ids.setdefault("albums", []).append(album_id)
                    self.fetch_errors.append(str(e) or repr(e))
                    continue
                self._save_cache("albums", [whole])
                completed += 1
        return completed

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

        Tracklists longer than one page are fetched in full before the album
        is cached.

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
            complete_fn=self._complete_album,
        )


def _tracklist_total(album: dict[str, Any]) -> int | None:
    """How many tracks Spotify says an album has, if it says."""
    tracks = album.get("tracks")
    for value in ((tracks or {}).get("total"), album.get("total_tracks")):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def album_tracklist_truncated(album: dict[str, Any]) -> bool:
    """Whether a cached album holds fewer tracks than the album has."""
    tracks = album.get("tracks")
    if not isinstance(tracks, dict):
        return False
    if tracks.get("next"):
        return True
    total = _tracklist_total(album)
    return total is not None and len(tracks.get("items") or []) < total


@contextlib.contextmanager
def _transaction(conn: duckdb.DuckDBPyConnection) -> Iterator[None]:
    """Run a block in one transaction, rolling back explicitly if it raises."""
    conn.execute("BEGIN TRANSACTION")
    try:
        yield
        conn.execute("COMMIT")
    except BaseException:
        with contextlib.suppress(Exception):
            conn.execute("ROLLBACK")
        raise


def _fetch_tolerant(
    fetch: Callable[[list[str]], list[dict[str, Any]]], ids: list[str]
) -> list[dict[str, Any]]:
    """Run one round of a chunked fetch without letting a failed round end the run.

    The failure is already recorded on the collector, whose `raise_if_failed`
    reports it once every other round has been applied.
    """
    try:
        return fetch(ids)
    except SpotifyFetchError:
        return []


def _display_name(raw: Any, fallback_id: str) -> str:
    """A non-blank name, or the `spotify:<id>` placeholder."""
    return raw if (raw is not None and str(raw).strip()) else f"spotify:{fallback_id}"


def _track_artist_rows(
    track_id: str, artists: Any
) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]:
    """Artist and bridge rows for one track's `artists` list (first is primary)."""
    artist_rows: list[tuple[str, str]] = []
    bridge_rows: list[tuple[str, str, str]] = []
    for idx, a in enumerate(artists or []):
        aid = a.get("id") if isinstance(a, dict) else None
        if not aid:
            continue
        artist_rows.append((aid, _display_name(a.get("name"), aid)))
        bridge_rows.append((track_id, aid, "primary" if idx == 0 else "feature"))
    return artist_rows, bridge_rows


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

    Raises:
        SpotifyFetchError: After applying what was fetched, if some tracks
            could not be fetched.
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
    counts = {"albums_inserted": 0, "tracks_updated": 0}
    if not track_ids:
        return counts

    with SpotifyDataCollector(
        client_id=client_id, client_secret=client_secret, cache_dir=cache_dir
    ) as collector:
        # 2) Fetch track metadata a chunk at a time, keeping only the columns
        #    needed; the full payloads of every track were once held at once.
        album_rows: dict[str, tuple[str, str, int | None]] = {}
        track_album_rows: dict[str, tuple[str, str]] = {}
        for chunk in _chunks(track_ids, _TRACK_CHUNK):
            for t in _fetch_tolerant(collector.fetch_tracks, chunk):
                tid = t.get("id")
                album = t.get("album") or {}
                aid = album.get("id")
                if not aid:
                    continue
                # Parse release year (YYYY prefix of release_date)
                release_date = album.get("release_date")
                try:
                    release_year = int(str(release_date)[:4]) if release_date else None
                except ValueError:
                    release_year = None
                album_rows.setdefault(
                    aid, (aid, _display_name(album.get("name"), aid), release_year)
                )
                if tid:
                    track_album_rows.setdefault(tid, (tid, aid))

        if track_album_rows:
            df_albums = pd.DataFrame(
                list(album_rows.values()), columns=["album_id", "album_name", "release_year"]
            )
            df_track_album = pd.DataFrame(
                list(track_album_rows.values()), columns=["track_id", "album_id"]
            )
            # Ensure proper data types to avoid DuckDB ART index issues
            df_albums = df_albums.astype({"album_id": "string", "album_name": "string"})
            df_albums["release_year"] = df_albums["release_year"].astype("Int64")
            df_track_album = df_track_album.astype({"track_id": "string", "album_id": "string"})

            # 3) Apply DB changes
            conn = duckdb.connect(str(db_path))
            try:
                with _transaction(conn):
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
            finally:
                conn.close()
            counts = {
                "albums_inserted": int(albums_to_insert),
                "tracks_updated": int(tracks_to_update),
            }

        collector.raise_if_failed(counts)
        return counts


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
    - Resolve each track's artists from, in order: the track cache, the
      cached album it belongs to, and only then the Spotify API. Tracks that
      `ingest-tracks-from-albums` added (album siblings nobody played) are in
      no track cache, but their album's cached tracklist already names their
      artists; asking `/tracks` for each of them cost thousands of requests
      for data that was on disk.
    - Insert missing artists into `dim_artists` and missing bridge rows into
      `bridge_track_artists` in one transaction.

    Returns counts: {"artists_inserted": x, "bridges_inserted": y,
    "tracks_from_album_cache": z}.

    Raises:
        SpotifyFetchError: After applying what was resolved, if some tracks
            could not be fetched.
    """
    # 1) Identify tracks lacking any artist bridges
    conn = duckdb.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT t.track_id, t.album_id
            FROM dim_tracks t
            WHERE NOT EXISTS (
                SELECT 1 FROM bridge_track_artists b WHERE b.track_id = t.track_id
            )
            ORDER BY t.track_id
            """
        ).fetchall()
    finally:
        conn.close()

    rows = [r for r in rows if r and r[0]]
    if limit is not None:
        rows = rows[: max(0, int(limit))]
    counts = {"artists_inserted": 0, "bridges_inserted": 0, "tracks_from_album_cache": 0}
    if not rows:
        return counts
    album_of: dict[str, str | None] = dict(rows)
    track_ids = list(album_of)

    with SpotifyDataCollector(
        client_id=client_id, client_secret=client_secret, cache_dir=cache_dir
    ) as collector:
        # 2) Resolve artists a chunk at a time, keeping only the rows needed.
        artists: dict[str, str] = {}  # artist_id -> name, first seen wins
        bridges: set[tuple[str, str, str]] = set()
        from_albums = 0

        def add(track_id: str, track_artists: Any) -> bool:
            artist_rows, bridge_rows = _track_artist_rows(track_id, track_artists)
            for aid, aname in artist_rows:
                artists.setdefault(aid, aname)
            bridges.update(bridge_rows)
            return bool(bridge_rows)

        for chunk in _chunks(track_ids, _TRACK_CHUNK):
            wanted = set(chunk)
            cached = collector.cache.get_many("tracks", chunk)
            for tid, t in cached.items():
                add(tid, t.get("artists"))
            unresolved = wanted - set(cached)
            del cached

            # Album siblings: read the artists off the cached album tracklist.
            album_ids = sorted({a for t in unresolved if (a := album_of.get(t))})
            for album_chunk in _chunks(album_ids, _ALBUM_CHUNK):
                if not unresolved:
                    break
                for album in collector.cache.get_many("albums", album_chunk).values():
                    for t in (album.get("tracks") or {}).get("items") or []:
                        tid = t.get("id") if isinstance(t, dict) else None
                        if tid in unresolved and add(tid, t.get("artists")):
                            unresolved.discard(tid)
                            from_albums += 1

            # Whatever is left really does need the API.
            remaining = [t for t in chunk if t in unresolved]
            if remaining:
                for t in _fetch_tolerant(collector.fetch_tracks, remaining):
                    tid = t.get("id")
                    # Only the rows asked for: a relinked ID would not be in dim_tracks.
                    if tid in wanted:
                        add(tid, t.get("artists"))

        counts["tracks_from_album_cache"] = from_albums
        if bridges:
            df_artists = pd.DataFrame(
                list(artists.items()), columns=["artist_id", "artist_name"]
            ).astype({"artist_id": "string", "artist_name": "string"})
            df_bridges = pd.DataFrame(
                sorted(bridges), columns=["track_id", "artist_id", "role"]
            ).astype({"track_id": "string", "artist_id": "string", "role": "string"})

            # 3) Apply DB changes. Everything is one transaction, the index
            #    DDL included: `dim_artists` used to be autocommitted ahead of
            #    the bridge rows, and the bridge indexes were dropped outside
            #    the transaction, so a crash (or a failed second DROP) could
            #    leave artists without bridges and the table without indexes.
            #    A rollback now restores the indexes along with the rows.
            conn = duckdb.connect(str(db_path))
            try:
                with _transaction(conn):
                    conn.register("df_artists", df_artists)
                    conn.register("df_bridges", df_bridges)

                    artists_to_insert = conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM df_artists a
                        ANTI JOIN dim_artists d ON d.artist_id = a.artist_id
                        """
                    ).fetchall()[0][0]
                    bridge_select = """
                        FROM df_bridges b
                        SEMI JOIN dim_tracks t ON t.track_id = b.track_id
                        ANTI JOIN bridge_track_artists x
                          ON x.track_id = b.track_id
                         AND x.artist_id = b.artist_id
                         AND x.role = b.role
                    """
                    bridges_to_insert = conn.execute(f"SELECT COUNT(*) {bridge_select}").fetchall()[
                        0
                    ][0]

                    conn.execute(
                        """
                        INSERT INTO dim_artists (artist_id, artist_name)
                        SELECT a.artist_id, a.artist_name
                        FROM df_artists a
                        ANTI JOIN dim_artists d ON d.artist_id = a.artist_id
                        """
                    )

                    # Drop the bridge indexes for the bulk insert and rebuild
                    # them after it; this works around DuckDB ART index
                    # corruption during bulk inserts.
                    conn.execute("DROP INDEX IF EXISTS idx_bridge_track_role")
                    conn.execute("DROP INDEX IF EXISTS idx_bridge_artist_role")
                    conn.execute(
                        "INSERT INTO bridge_track_artists (track_id, artist_id, role) "
                        f"SELECT b.track_id, b.artist_id, b.role {bridge_select}"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_bridge_track_role "
                        "ON bridge_track_artists(track_id, role)"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_bridge_artist_role "
                        "ON bridge_track_artists(artist_id, role)"
                    )
            finally:
                conn.close()
            counts["artists_inserted"] = int(artists_to_insert)
            counts["bridges_inserted"] = int(bridges_to_insert)

        collector.raise_if_failed(counts)
        return counts


def populate_track_metadata(
    *,
    db_path: str | Path,
    client_id: str | None = None,
    client_secret: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Populate ISRC, duration_ms, and explicit in one pass.

    Fetches track metadata once for all *played* tracks (those referenced by
    `fact_plays`) missing any of the three fields, then applies targeted
    updates. Unplayed album siblings from `ingest-tracks-from-albums` are left
    alone, matching what `status` checks.

    Returns counts: {"isrc": x, "duration_ms": y, "explicit": z}.

    Raises:
        SpotifyFetchError: After applying what was fetched, if some tracks
            could not be fetched.
    """
    # 1) Identify targets
    conn = duckdb.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT t.track_id
            FROM dim_tracks t
            WHERE (t.track_isrc IS NULL OR t.duration_ms IS NULL OR t.explicit IS NULL)
              AND EXISTS (SELECT 1 FROM fact_plays p WHERE p.track_id = t.track_id)
            ORDER BY t.track_id
            """
        ).fetchall()
    finally:
        conn.close()

    spotify_ids: list[str] = [r[0] for r in rows if r and r[0]]
    if limit is not None:
        spotify_ids = spotify_ids[: max(0, int(limit))]
    counts = {"isrc": 0, "duration_ms": 0, "explicit": 0}
    if not spotify_ids:
        return counts

    with SpotifyDataCollector(
        client_id=client_id, client_secret=client_secret, cache_dir=cache_dir
    ) as collector:
        # 2) Fetch metadata via the cache-aware collector, a chunk at a time.
        #    Keyed by track_id, the actual primary key. This used to drop
        #    duplicates by ISRC, to avoid a UNIQUE constraint on
        #    dim_tracks.track_isrc that DDL.sql does not have -- so only one
        #    release per recording ever got its ISRC written. The others stayed
        #    NULL, were re-selected on every run, and (now that ISRC is the
        #    entity key) failed to merge with their siblings. One ISRC
        #    legitimately covers several track_ids: 14,560 of them here. For
        #    the same reason the UPDATE below must not skip an ISRC that
        #    another row already holds: that guard left any track added in a
        #    later run without its ISRC for good.
        recs: dict[str, tuple[str, str | None, int | None, bool | None]] = {}
        for chunk in _chunks(spotify_ids, _TRACK_CHUNK):
            for t in _fetch_tolerant(collector.fetch_tracks, chunk):
                tid = t.get("id")
                if not tid:
                    continue
                isrc = (t.get("external_ids") or {}).get("isrc") or None
                dur_raw = t.get("duration_ms")
                try:
                    duration_ms = int(dur_raw) if dur_raw is not None else None
                except (TypeError, ValueError):
                    duration_ms = None
                explicit_val = t.get("explicit")
                explicit_bool = bool(explicit_val) if explicit_val is not None else None
                recs.setdefault(tid, (tid, isrc, duration_ms, explicit_bool))

        if recs:
            df_all = pd.DataFrame(
                list(recs.values()), columns=["track_id", "track_isrc", "duration_ms", "explicit"]
            ).astype(
                {
                    "track_id": "string",
                    "track_isrc": "string",
                    "duration_ms": "Int64",
                    "explicit": "boolean",
                }
            )

            # 3) Apply updates in a single transaction
            conn = duckdb.connect(str(db_path))
            try:
                with _transaction(conn):
                    conn.register("df_all", df_all)

                    isrc_to_set, duration_to_set, explicit_to_set = conn.execute(
                        """
                        SELECT
                          COUNT(*) FILTER (d.track_isrc IS NULL AND u.track_isrc IS NOT NULL),
                          COUNT(*) FILTER (d.duration_ms IS NULL AND u.duration_ms IS NOT NULL),
                          COUNT(*) FILTER (d.explicit IS NULL AND u.explicit IS NOT NULL)
                        FROM dim_tracks d
                        JOIN df_all u ON d.track_id = u.track_id
                        """
                    ).fetchall()[0]

                    conn.execute(
                        """
                        UPDATE dim_tracks AS d
                        SET
                          track_isrc  = COALESCE(d.track_isrc, u.track_isrc),
                          duration_ms = COALESCE(d.duration_ms, u.duration_ms),
                          explicit    = COALESCE(d.explicit, u.explicit)
                        FROM df_all AS u
                        WHERE d.track_id = u.track_id
                          AND (
                               (d.track_isrc IS NULL AND u.track_isrc IS NOT NULL)
                            OR (d.duration_ms IS NULL AND u.duration_ms IS NOT NULL)
                            OR (d.explicit IS NULL AND u.explicit IS NOT NULL)
                          )
                        """
                    )
            finally:
                conn.close()
            counts = {
                "isrc": int(isrc_to_set),
                "duration_ms": int(duration_to_set),
                "explicit": int(explicit_to_set),
            }

        collector.raise_if_failed(counts)
        return counts


def populate_tracks_from_cached_albums(
    *,
    db_path: str | Path,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Load tracks listed inside cached album JSONs into `dim_tracks`.

    - Reads every cached album payload.
    - Extracts each track from `album["tracks"]["items"]` with basic metadata.
    - Inserts missing rows into `dim_tracks` and fills NULL metadata for existing rows.

    This step reads the cache only. An album cached before tracklists were
    paged holds just its first 50 tracks; those are counted in
    `albums_truncated` and fixed by re-running `fetch-album-cache`.

    Returns counts: {"albums_scanned": a, "tracks_inserted": i,
    "tracks_updated": u, "albums_truncated": t}.
    """
    rows: dict[str, tuple[str, str, str | None, int | None, bool | None]] = {}
    albums_scanned = 0
    albums_truncated = 0
    albums = iter_cached("albums", cache_dir, limit)
    for album in albums:
        albums_scanned += 1
        aid = album.get("id")
        if album_tracklist_truncated(album):
            albums_truncated += 1
        tracks_obj = album.get("tracks") or {}
        items = tracks_obj.get("items") or []
        for t in items:
            tid = t.get("id") if isinstance(t, dict) else None
            if not tid:
                continue
            dur = t.get("duration_ms")
            try:
                duration_ms = int(dur) if dur is not None else None
            except (TypeError, ValueError):
                duration_ms = None
            explicit_val = t.get("explicit")
            explicit_bool = bool(explicit_val) if explicit_val is not None else None
            rows.setdefault(
                tid, (tid, _display_name(t.get("name"), tid), aid, duration_ms, explicit_bool)
            )

    if albums_truncated:
        logger.warning(
            "%d cached album(s) hold an incomplete tracklist (only the first page was "
            "cached); run `slopify fetch-album-cache` to complete them, then re-run this step.",
            albums_truncated,
        )

    counts = {
        "albums_scanned": int(albums_scanned),
        "tracks_inserted": 0,
        "tracks_updated": 0,
        "albums_truncated": int(albums_truncated),
    }
    if not rows:
        return counts

    df_tracks = pd.DataFrame(
        list(rows.values()),
        columns=["track_id", "track_name", "album_id", "duration_ms", "explicit"],
    )

    # Ensure proper data types to avoid DuckDB ART index issues
    df_tracks = df_tracks.astype(
        {
            "track_id": "string",
            "track_name": "string",
            "album_id": "string",
            "duration_ms": "Int64",
            "explicit": "boolean",
        }
    )

    conn = duckdb.connect(str(db_path))
    try:
        with _transaction(conn):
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
                  AND (d.album_id IS NULL OR d.duration_ms IS NULL
                       OR d.explicit IS NULL OR d.track_name IS NULL)
                """
            )
    finally:
        conn.close()

    counts["tracks_inserted"] = int(tracks_to_insert)
    counts["tracks_updated"] = int(tracks_to_update)
    return counts


def _db_ids(db_path: str | Path, table: str, column: str) -> list[str]:
    """Every distinct non-null ID in a dimension table, in ID order."""
    conn = duckdb.connect(str(db_path))
    try:
        rows = conn.execute(
            f"SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL ORDER BY {column}"
        ).fetchall()
    finally:
        conn.close()
    return [r[0] for r in rows if r[0]]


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

    This is the step that fills the artist cache, which
    :func:`populate_artist_genre_evidence_from_cache` then reads. Without it the
    genre pipeline has no input on a fresh install.

    Args:
        db_path: Path to DuckDB database file.
        client_id: Spotify Client ID (falls back to env `SPOTIFY_CLIENT_ID`).
        client_secret: Spotify Client Secret (falls back to env `SPOTIFY_CLIENT_SECRET`).
        cache_dir: Optional cache directory override.
        limit: Optional cap on the number of artists to fetch. It counts
            artists that still need fetching, in ID order, so repeated limited
            runs make progress instead of re-selecting the same cached prefix.
        max_workers: Concurrent worker threads for API requests.

    Returns:
        Counts: {"artists_in_db": n, "already_cached": c, "unresolvable": d, "fetched": f}.

    Raises:
        SpotifyFetchError: After caching what was fetched, if some artists
            could not be fetched.
    """
    artist_ids = _db_ids(db_path, "dim_artists", "artist_id")
    with SpotifyDataCollector(
        client_id=client_id,
        client_secret=client_secret,
        cache_dir=cache_dir,
        max_workers=max_workers,
    ) as collector:
        cached = collector._get_cached_ids("artists")
        dead = collector._get_dead_ids("artists") - cached
        to_fetch = [a for a in artist_ids if a not in cached and a not in dead]
        counts = {
            "artists_in_db": len(artist_ids),
            "already_cached": sum(1 for a in artist_ids if a in cached),
            "unresolvable": sum(1 for a in artist_ids if a in dead),
            "fetched": 0,
        }
        if limit is not None:
            to_fetch = to_fetch[: max(0, int(limit))]
        if not to_fetch:
            logger.info("No artists left to fetch")
            return counts

        for chunk in _chunks(to_fetch, _ARTIST_CHUNK):
            counts["fetched"] += len(_fetch_tolerant(collector.fetch_artists, chunk))

        collector.raise_if_failed(counts)
        return counts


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

    This fills the album cache, which
    :func:`populate_tracks_from_cached_albums` then reads. Like the artist
    cache, nothing reachable from the CLI used to write it, so
    `ingest-tracks-from-albums` had no input on a fresh install.

    Albums are cached with their complete tracklist. Albums already cached
    with only the first page of tracks (from before `tracks.next` was
    followed) are completed in place.

    Args:
        db_path: Path to DuckDB database file.
        client_id: Spotify Client ID (falls back to env `SPOTIFY_CLIENT_ID`).
        client_secret: Spotify Client Secret (falls back to env `SPOTIFY_CLIENT_SECRET`).
        cache_dir: Optional cache directory override.
        limit: Optional cap on the number of albums to fetch (and, separately,
            on the number of cached tracklists to complete). It counts albums
            that still need fetching, in ID order.
        max_workers: Concurrent worker threads for API requests.

    Returns:
        Counts: {"albums_in_db": n, "already_cached": c, "unresolvable": d,
        "fetched": f, "tracklists_completed": t}.

    Raises:
        SpotifyFetchError: After caching what was fetched, if some albums
            could not be fetched or completed.
    """
    album_ids = _db_ids(db_path, "dim_albums", "album_id")
    cap = None if limit is None else max(0, int(limit))
    with SpotifyDataCollector(
        client_id=client_id,
        client_secret=client_secret,
        cache_dir=cache_dir,
        max_workers=max_workers,
    ) as collector:
        cached = collector._get_cached_ids("albums")
        dead = collector._get_dead_ids("albums") - cached
        to_fetch = [a for a in album_ids if a not in cached and a not in dead]
        already_cached = [a for a in album_ids if a in cached]
        counts = {
            "albums_in_db": len(album_ids),
            "already_cached": len(already_cached),
            "unresolvable": sum(1 for a in album_ids if a in dead),
            "fetched": 0,
            "tracklists_completed": 0,
        }
        if cap is not None:
            to_fetch = to_fetch[:cap]

        for chunk in _chunks(to_fetch, _ALBUM_CHUNK):
            counts["fetched"] += len(_fetch_tolerant(collector.fetch_albums, chunk))
        counts["tracklists_completed"] = collector.complete_cached_albums(already_cached, cap)

        collector.raise_if_failed(counts)
        return counts


def populate_artist_genre_evidence_from_cache(
    *,
    db_path: str | Path,
    cache_dir: str | os.PathLike[str] | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Ingest artist genres from cached Spotify artist JSONs into `tag_evidence`.

    - Reads every cached artist payload.
    - For each artist JSON, reads the `genres` list.
    - Inserts rows into `tag_evidence` with:
        entity_type='artist', entity_key=<artist_id>, source='spotify',
        tag_raw=<genre, stripped>, tag_kind='genre', weight_raw=1.0, observed_at=NOW (UTC).

    `tag_evidence` is a record of what Spotify said, kept for provenance.
    `link-artist-genres` does not read it: it maps the same cached tags itself.

    Returns counts: {"artists_scanned": a, "rows_inserted": i}.
    """
    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    # A set: the same tag listed twice for an artist (or twice once stripped)
    # is one row. Duplicates used to reach the INSERT, where the anti-join
    # against the table cannot see them, and violated the primary key.
    pairs: set[tuple[str, str]] = set()
    artists_scanned = 0
    artists = iter_cached("artists", cache_dir, limit)
    for data in artists:
        artists_scanned += 1
        aid = data.get("id")
        genres = data.get("genres") or []
        if not aid or not isinstance(genres, list):
            continue
        for g in genres:
            tag = str(g).strip() if g else ""
            if tag:
                pairs.add((str(aid), tag))

    if not pairs:
        return {"artists_scanned": artists_scanned, "rows_inserted": 0}

    df = pd.DataFrame(sorted(pairs), columns=["entity_key", "tag_raw"]).astype("string")
    df["entity_type"] = "artist"
    df["source"] = "spotify"
    df["tag_kind"] = "genre"
    df["weight_raw"] = 1.0
    df["observed_at"] = pd.Timestamp(now)

    conn = duckdb.connect(str(db_path))
    try:
        with _transaction(conn):
            conn.register("df_evidence", df)
            new_rows = """
                FROM df_evidence e
                ANTI JOIN tag_evidence t
                  ON t.entity_type = e.entity_type
                 AND t.entity_key  = e.entity_key
                 AND t.source      = e.source
                 AND t.tag_raw     = e.tag_raw
                 AND t.tag_kind    = e.tag_kind
            """
            to_insert = conn.execute(f"SELECT COUNT(*) {new_rows}").fetchall()[0][0]
            conn.execute(
                f"""
                INSERT INTO tag_evidence (
                    entity_type, entity_key, source, tag_raw, tag_kind, weight_raw, observed_at
                )
                SELECT e.entity_type, e.entity_key, e.source, e.tag_raw, e.tag_kind,
                       e.weight_raw, e.observed_at
                {new_rows}
                """
            )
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
    - Read every cached artist payload.
    - For each, read `id`, optional `name`, and `genres` list.
    - Map each raw genre tag to `dim_genres.genre_id` via `map_genre` for the given source.
    - Insert distinct `(artist_id, genre_id)` rows into `artist_genres` via anti-join.
      Only insert for artists that exist in `dim_artists` to satisfy FK.

    Returns counts: {"artists_scanned": a, "links_inserted": i, "unmapped_tags": u, "artists_missing_dim": m}.
    """
    artists = iter_cached("artists", cache_dir, limit)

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
    for data in artists:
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
        with _transaction(conn):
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
        return {
            "artists_scanned": int(artists_scanned),
            "links_inserted": int(to_insert),
            "unmapped_tags": int(unmapped_tags),
            "artists_missing_dim": int(artists_missing_dim),
        }
    finally:
        conn.close()
