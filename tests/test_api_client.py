"""Tests for the Spotify client wrapper: retries, pacing, bisection, failures.

Nothing here touches the network or really sleeps. Each collector runs on a
fake clock: `_sleep` advances it, so waits can be asserted exactly.
"""

from __future__ import annotations

import sqlite3
import threading
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import requests
from spotipy.exceptions import SpotifyException

from src.api.api import (
    MissingCredentialsError,
    SpotifyDataCollector,
    SpotifyFetchError,
    album_tracklist_truncated,
)


class FakeClock:
    """A monotonic clock that only moves when something sleeps on it."""

    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            with self._lock:
                self.sleeps.append(seconds)
                self.t += seconds


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(seconds: float) -> None:
        raise AssertionError(f"real sleep({seconds}) reached")

    monkeypatch.setattr("src.api.api.sleep", fail)
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "test-id")
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "test-secret")
    monkeypatch.delenv("SPOTIFY_API_RATE_DELAY", raising=False)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def make_collector(
    tmp_path: Path, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., SpotifyDataCollector]]:
    made: list[SpotifyDataCollector] = []

    def make(**kwargs: Any) -> SpotifyDataCollector:
        kwargs.setdefault("rate_limit_delay", 0.0)
        c = SpotifyDataCollector(cache_dir=tmp_path / "cache", **kwargs)
        monkeypatch.setattr(c, "_now", clock.now)
        monkeypatch.setattr(c, "_sleep", clock.sleep)
        monkeypatch.setattr(c, "_build_client", lambda: object())
        made.append(c)
        return c

    yield make
    for c in made:
        c.close()


@pytest.fixture
def collector(make_collector: Callable[..., SpotifyDataCollector]) -> SpotifyDataCollector:
    return make_collector()


def _err(status: int, retry_after: str | None = None) -> SpotifyException:
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    return SpotifyException(status, -1, f"http {status}", headers=headers)


class Script:
    """A callable that plays back a list of results, raising the exceptions in it."""

    def __init__(self, *steps: Any) -> None:
        self.steps = list(steps)
        self.calls = 0

    def __call__(self, *_args: Any) -> Any:
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        if isinstance(step, BaseException):
            raise step
        return step


# -- construction ------------------------------------------------------------


def test_spotipy_retries_are_disabled(tmp_path: Path) -> None:
    """Spotipy must not retry (and sleep on Retry-After) behind the collector's back."""
    with SpotifyDataCollector(cache_dir=tmp_path, rate_limit_delay=0.0) as c:
        client = c.spotify_client
        assert client.retries == 0
        assert client.status_retries == 0
        retry = client._session.get_adapter("https://api.spotify.com/v1/").max_retries
        assert retry.total == 0
        # No status_forcelist: a 429/5xx must arrive as itself, with its headers,
        # not as urllib3's RetryError (which spotipy turns into a header-less 429).
        assert not retry.status_forcelist
        assert c.spotify_client is client  # built once


def test_zero_rate_limit_delay_is_honoured(
    make_collector: Callable[..., SpotifyDataCollector], clock: FakeClock
) -> None:
    """`rate_limit_delay=0.0` used to be falsy and fall back to the 1s default."""
    c = make_collector(rate_limit_delay=0.0)
    assert c._rate_limit_delay == 0.0
    for _ in range(5):
        assert c._fetch_with_retry(lambda: "ok") == "ok"
    assert clock.sleeps == []


def test_rate_limit_delay_default_and_env(
    make_collector: Callable[..., SpotifyDataCollector],
    clock: FakeClock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert make_collector(rate_limit_delay=None)._rate_limit_delay == 1.0
    monkeypatch.setenv("SPOTIFY_API_RATE_DELAY", "0")
    assert make_collector(rate_limit_delay=None)._rate_limit_delay == 0.0
    monkeypatch.setenv("SPOTIFY_API_RATE_DELAY", "0.25")
    c = make_collector(rate_limit_delay=None)
    for _ in range(3):
        c._fetch_with_retry(lambda: "ok")
    assert clock.sleeps == [0.25, 0.25]  # spacing between requests, none before the first


def test_missing_credentials_only_matter_when_the_api_is_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run served from the cache works without credentials."""
    monkeypatch.delenv("SPOTIFY_CLIENT_ID")
    monkeypatch.delenv("SPOTIFY_CLIENT_SECRET")
    with SpotifyDataCollector(cache_dir=tmp_path, rate_limit_delay=0.0) as c:
        c._save_cache("tracks", [{"id": "t1"}])
        assert c.fetch_tracks(["t1"]) == [{"id": "t1"}]
        c.raise_if_failed()  # nothing failed

        with pytest.raises(MissingCredentialsError, match="SPOTIFY_CLIENT_ID"):
            _ = c.spotify_client
        # Cached items are still returned; the uncached id is a recorded failure.
        assert c.fetch_tracks(["t1", "t2"]) == [{"id": "t1"}]
        assert c.failed_ids == {"tracks": ["t2"]}
        assert c._get_dead_ids("tracks") == set()
        with pytest.raises(SpotifyFetchError, match="SPOTIFY_CLIENT_ID"):
            c.raise_if_failed()


def test_close_releases_the_cache(tmp_path: Path) -> None:
    with SpotifyDataCollector(cache_dir=tmp_path, rate_limit_delay=0.0) as c:
        c._save_cache("tracks", [{"id": "t1"}])
    with pytest.raises(sqlite3.ProgrammingError):
        c.cache.ids("tracks")


# -- 429 handling ------------------------------------------------------------


def test_429_waits_retry_after_then_succeeds(
    collector: SpotifyDataCollector, clock: FakeClock
) -> None:
    call = Script(_err(429, "7"), _err(429, "3"), "ok")
    assert collector._fetch_with_retry(call) == "ok"
    assert call.calls == 3
    assert clock.sleeps == [7.0, 3.0]
    assert collector._consecutive_rate_limits == 0  # reset by the success


def test_429_retry_after_is_capped(collector: SpotifyDataCollector, clock: FakeClock) -> None:
    """Spotify has sent Retry-After values of hours; never wait more than the cap."""
    call = Script(_err(429, "21600"), "ok")
    assert collector._fetch_with_retry(call) == "ok"
    assert clock.sleeps == [collector._MAX_RETRY_AFTER]


def test_429_fallback_backs_off_when_header_is_missing(
    collector: SpotifyDataCollector, clock: FakeClock
) -> None:
    """The fallback doubles per 429; it was pinned at 1s by passing the wrong counter."""
    collector._CIRCUIT_BREAKER_THRESHOLD = 99  # keep the breaker out of this test
    call = Script(_err(429), _err(429), _err(429), _err(429), "ok")
    assert collector._fetch_with_retry(call) == "ok"
    assert clock.sleeps == [1.0, 2.0, 4.0, 8.0]


def test_last_429_gives_up_without_sleeping(
    collector: SpotifyDataCollector, clock: FakeClock
) -> None:
    """The final 429 used to sleep up to a minute and only then give up."""
    collector._CIRCUIT_BREAKER_THRESHOLD = 99
    call = Script(_err(429, "60"))
    with pytest.raises(SpotifyException) as exc:
        collector._fetch_with_retry(call)
    assert exc.value.http_status == 429
    assert call.calls == collector._MAX_RATE_LIMIT_WAITS
    assert clock.sleeps == [60.0] * (collector._MAX_RATE_LIMIT_WAITS - 1)


def test_rate_limit_hit_raises_the_delay_and_success_decays_it(
    make_collector: Callable[..., SpotifyDataCollector],
) -> None:
    c = make_collector(rate_limit_delay=1.0)
    c._handle_rate_limit_hit()
    assert c._rate_limit_delay == pytest.approx(1.5)
    for _ in range(20):
        c._handle_successful_request()
    assert c._rate_limit_delay == pytest.approx(1.0)


# -- 5xx / network / non-retryable --------------------------------------------


def test_5xx_is_retried_with_backoff(collector: SpotifyDataCollector, clock: FakeClock) -> None:
    """With spotipy's own retries off, this is the only place a 5xx is retried."""
    call = Script(_err(503), _err(500), "ok")
    assert collector._fetch_with_retry(call) == "ok"
    assert call.calls == 3
    assert clock.sleeps == [2.0, 4.0]


def test_5xx_retries_are_bounded(collector: SpotifyDataCollector, clock: FakeClock) -> None:
    call = Script(_err(502))
    with pytest.raises(SpotifyException) as exc:
        collector._fetch_with_retry(call)
    assert exc.value.http_status == 502
    assert call.calls == 3
    assert clock.sleeps == [2.0, 4.0]  # no sleep after the last attempt


def test_network_errors_are_retried(collector: SpotifyDataCollector, clock: FakeClock) -> None:
    call = Script(requests.exceptions.ConnectionError("reset"), "ok")
    assert collector._fetch_with_retry(call) == "ok"
    assert clock.sleeps == [2.0]

    always = Script(requests.exceptions.Timeout("slow"))
    with pytest.raises(requests.exceptions.Timeout):
        collector._fetch_with_retry(always)
    assert always.calls == 3


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_client_errors_are_not_retried(
    collector: SpotifyDataCollector, clock: FakeClock, status: int
) -> None:
    call = Script(_err(status))
    with pytest.raises(SpotifyException):
        collector._fetch_with_retry(call)
    assert call.calls == 1
    assert clock.sleeps == []


# -- circuit breaker ----------------------------------------------------------


def test_circuit_breaker_opens_after_consecutive_429s(
    collector: SpotifyDataCollector, clock: FakeClock
) -> None:
    start = clock.now()
    call = Script(_err(429, "1"), _err(429, "1"), _err(429, "1"), "ok")
    assert collector._fetch_with_retry(call) == "ok"
    # Two ordinary waits, then the third 429 opens the breaker: the request
    # resumes one full cooldown after that 429, not cooldown + Retry-After.
    assert clock.sleeps == [1.0, 1.0, 1.0, 299.0]
    assert clock.now() - start == 2.0 + collector._CIRCUIT_BREAKER_COOLDOWN


def test_a_success_between_429s_keeps_the_breaker_closed(
    collector: SpotifyDataCollector, clock: FakeClock
) -> None:
    for _ in range(4):
        assert collector._fetch_with_retry(Script(_err(429, "1"), _err(429, "1"), "ok")) == "ok"
    assert max(clock.sleeps) == 1.0


def test_circuit_breaker_cooldown_is_one_shared_deadline(
    collector: SpotifyDataCollector, clock: FakeClock
) -> None:
    """Workers used to each sleep the full cooldown one after another."""
    for _ in range(collector._CIRCUIT_BREAKER_THRESHOLD):
        collector._handle_rate_limit_hit()
    collector._check_circuit_breaker()  # first worker waits out the cooldown
    collector._check_circuit_breaker()  # second finds the deadline already passed
    collector._check_circuit_breaker()
    assert clock.sleeps == [collector._CIRCUIT_BREAKER_COOLDOWN]
    # The trip consumed the run of 429s: one more does not re-open the breaker.
    collector._handle_rate_limit_hit()
    collector._check_circuit_breaker()
    assert clock.sleeps == [collector._CIRCUIT_BREAKER_COOLDOWN]


def test_pacing_survives_a_wall_clock_step(
    collector: SpotifyDataCollector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pacing reads the collector's monotonic clock, never `time.time()`."""
    import time

    def boom() -> float:
        raise AssertionError("wall clock used for pacing")

    monkeypatch.setattr(time, "time", boom)
    assert collector._fetch_with_retry(lambda: "ok") == "ok"


# -- request budget -----------------------------------------------------------


class RecordingDeque(deque):  # type: ignore[type-arg]
    """Remembers every timestamp ever reserved."""

    def __init__(self) -> None:
        super().__init__()
        self.history: list[float] = []
        self.max_len_seen = 0

    def append(self, value: float) -> None:
        super().append(value)
        self.history.append(value)
        self.max_len_seen = max(self.max_len_seen, len(self))


def _max_in_any_window(times: list[float], window: float) -> int:
    times = sorted(times)
    return max(sum(1 for u in times if t - window < u <= t) for t in times)


def test_request_budget_caps_requests_per_window(
    collector: SpotifyDataCollector, clock: FakeClock
) -> None:
    collector._MAX_REQUESTS_PER_30S = 3
    record = RecordingDeque()
    collector._request_timestamps = record
    for _ in range(10):
        collector._fetch_with_retry(lambda: "ok")
    assert len(record.history) == 10
    assert _max_in_any_window(record.history, collector._REQUEST_WINDOW) == 3
    # 10 requests at 3 per 30s need three full waits.
    assert clock.now() - 1000.0 == pytest.approx(3 * 30.1)


def test_request_budget_holds_when_workers_wake_together(collector: SpotifyDataCollector) -> None:
    """Every waiting worker used to append after its sleep without re-checking."""
    collector._MAX_REQUESTS_PER_30S = 2
    record = RecordingDeque()
    collector._request_timestamps = record
    collector._check_request_budget()
    collector._check_request_budget()  # the window is now full

    barrier = threading.Barrier(6)

    def worker() -> None:
        barrier.wait()
        collector._check_request_budget()

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)

    assert len(record.history) == 8
    assert record.max_len_seen <= 2
    assert _max_in_any_window(record.history, collector._REQUEST_WINDOW) <= 2


# -- bisection and the negative cache ----------------------------------------


def test_bisection_error_does_not_poison_the_dead_table(
    collector: SpotifyDataCollector,
) -> None:
    """A 429/401/5xx on a bisected half must not write good IDs to `dead`."""
    ids = ["g1", "g2", "g3", "bad"]

    def api_fn(batch: list[str]) -> list[Any]:
        if len(batch) == len(ids):
            raise _err(400)
        if batch == ["g1", "g2"]:
            raise _err(503)  # transient trouble on one half
        if "bad" in batch:
            raise _err(400)
        return [{"id": i} for i in batch]

    items = collector._fetch_cached("tracks", ids, 50, api_fn)

    assert [i["id"] for i in items] == ["g3"]
    assert collector._get_dead_ids("tracks") == {"bad"}
    assert sorted(collector.failed_ids["tracks"]) == ["g1", "g2"]
    with pytest.raises(SpotifyFetchError) as exc:
        collector.raise_if_failed({"rows": 1})
    assert exc.value.counts == {"rows": 1}
    assert sorted(exc.value.failed_ids["tracks"]) == ["g1", "g2"]

    # A later run retries exactly the failed IDs.
    retried: list[list[str]] = []

    def api_ok(batch: list[str]) -> list[Any]:
        retried.append(list(batch))
        return [{"id": i} for i in batch]

    again = collector._fetch_cached("tracks", ids, 50, api_ok)
    assert retried == [["g1", "g2"]]
    assert sorted(i["id"] for i in again) == ["g1", "g2", "g3"]


def test_rate_limited_bisection_marks_nothing_dead(collector: SpotifyDataCollector) -> None:
    def api_fn(batch: list[str]) -> list[Any]:
        raise _err(400) if len(batch) == 4 else _err(429, "1")

    with pytest.raises(SpotifyFetchError):
        collector._fetch_cached("tracks", ["a", "b", "c", "d"], 50, api_fn)
    assert collector._get_dead_ids("tracks") == set()
    assert sorted(collector.failed_ids["tracks"]) == ["a", "b", "c", "d"]


def test_single_id_400_is_marked_dead(collector: SpotifyDataCollector) -> None:
    """A lone malformed ID used to raise and be re-requested on every run."""
    call = Script(_err(400))
    assert collector._fetch_cached("tracks", ["bad"], 50, call) == []
    assert collector._get_dead_ids("tracks") == {"bad"}
    assert collector.failed_ids == {}
    assert collector._fetch_cached("tracks", ["bad"], 50, call) == []
    assert call.calls == 1


def test_short_response_is_a_failure_not_a_death(collector: SpotifyDataCollector) -> None:
    """Without positions nothing says which ID was missing, so none is dead."""
    items = collector._fetch_cached("tracks", ["a", "b", "c"], 50, lambda _b: [{"id": "a"}])
    assert items == [{"id": "a"}]
    assert collector._get_dead_ids("tracks") == set()
    assert sorted(collector.failed_ids["tracks"]) == ["b", "c"]


def test_rejected_credentials_stop_the_remaining_batches(
    collector: SpotifyDataCollector,
) -> None:
    call = Script(_err(401))
    with pytest.raises(SpotifyFetchError, match="SPOTIFY_CLIENT_ID"):
        collector._fetch_cached("tracks", ["a", "b", "c"], 1, call)
    assert call.calls == 1
    assert sorted(collector.failed_ids["tracks"]) == ["a", "b", "c"]
    assert collector._get_dead_ids("tracks") == set()


def test_raise_if_failed_is_silent_without_failures(collector: SpotifyDataCollector) -> None:
    collector._fetch_cached("tracks", ["a"], 50, lambda b: [{"id": i} for i in b])
    collector.raise_if_failed({"rows": 1})


# -- album tracklist paging ---------------------------------------------------


class FakeAlbumClient:
    """Serves albums whose tracklists run past the first page of 50."""

    def __init__(self, sizes: dict[str, int], fail_pages_for: set[str] | None = None) -> None:
        self.sizes = sizes
        self.fail_pages_for = fail_pages_for or set()
        self.page_calls: list[tuple[str, int]] = []

    def _items(self, album_id: str, offset: int, limit: int) -> list[dict[str, Any]]:
        end = min(self.sizes[album_id], offset + limit)
        return [{"id": f"{album_id}-t{n:03d}"} for n in range(offset, end)]

    def album(self, album_id: str) -> dict[str, Any]:
        total = self.sizes[album_id]
        return {
            "id": album_id,
            "total_tracks": total,
            "tracks": {
                "items": self._items(album_id, 0, 50),
                "next": f"https://api/{album_id}?offset=50" if total > 50 else None,
                "total": total,
            },
        }

    def albums(self, batch: list[str]) -> dict[str, Any]:
        return {"albums": [self.album(a) for a in batch]}

    def album_tracks(self, album_id: str, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        self.page_calls.append((album_id, offset))
        if album_id in self.fail_pages_for:
            raise _err(404)
        total = self.sizes[album_id]
        return {
            "items": self._items(album_id, offset, limit),
            "next": "more" if offset + limit < total else None,
            "total": total,
        }


def test_album_tracklist_is_paged_to_the_end(collector: SpotifyDataCollector) -> None:
    """Tracks 51+ used to be dropped: `tracks.next` was never followed."""
    client = FakeAlbumClient({"small": 12, "big": 120})
    collector.spotify_client = client  # type: ignore[assignment]

    albums = {a["id"]: a for a in collector.fetch_albums(["small", "big"])}

    assert len(albums["small"]["tracks"]["items"]) == 12
    big = [t["id"] for t in albums["big"]["tracks"]["items"]]
    assert big == [f"big-t{n:03d}" for n in range(120)]
    assert client.page_calls == [("big", 50), ("big", 100)]
    # The complete tracklist is what gets cached.
    cached = collector.cache.get("albums", "big")
    assert cached is not None
    assert len(cached["tracks"]["items"]) == 120
    assert cached["tracks"]["next"] is None
    assert not album_tracklist_truncated(cached)


def test_album_with_an_unfetchable_page_is_not_cached_as_whole(
    collector: SpotifyDataCollector,
) -> None:
    client = FakeAlbumClient({"small": 3, "big": 120}, fail_pages_for={"big"})
    collector.spotify_client = client  # type: ignore[assignment]

    albums = collector.fetch_albums(["small", "big"])

    assert [a["id"] for a in albums] == ["small"]
    assert collector.cache.ids("albums") == {"small"}
    assert collector.failed_ids == {"albums": ["big"]}
    assert collector._get_dead_ids("albums") == set()


def test_truncated_cached_albums_are_completed(collector: SpotifyDataCollector) -> None:
    """Albums cached by an older version with only their first page are repaired."""
    client = FakeAlbumClient({"big": 70, "whole": 5})
    collector._save_cache("albums", [client.album("big"), client.album("whole")])
    truncated = collector.cache.get("albums", "big")
    assert truncated is not None and album_tracklist_truncated(truncated)
    collector.spotify_client = client  # type: ignore[assignment]

    assert collector.complete_cached_albums(["big", "whole", "absent"]) == 1

    cached = collector.cache.get("albums", "big")
    assert cached is not None and len(cached["tracks"]["items"]) == 70
    assert client.page_calls == [("big", 50)]
    assert collector.complete_cached_albums(["big", "whole"]) == 0  # nothing left to do
