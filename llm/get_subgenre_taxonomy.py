"""Generate the genre taxonomy file with an LLM batch job (offline tool).

Classifies every Spotify genre tag in `llm/all_subgenres.txt` under one or
more of the parent genres and writes `genre_taxonomy_results.json`, which
`slopify load-genre-taxonomy` loads. Needs the optional `llm` extra
(`uv sync --extra llm`); the provider SDK is imported only when a classifier
for that provider is created, so this module imports without either.

Usage:
    uv run python llm/get_subgenre_taxonomy.py --provider openai
    uv run python llm/get_subgenre_taxonomy.py --provider openai --resume <batch id>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # Run as a script, only this file's directory is importable.
    sys.path.insert(0, str(REPO_ROOT))

# The loader owns the parent list. Importing it (rather than keeping a copy)
# is what guarantees the classifier cannot hand out a parent the loader drops.
from src.load_genre_taxonomy import PARENT_GENRES  # noqa: E402

DEFAULT_GENRES_FILE = REPO_ROOT / "llm" / "all_subgenres.txt"
DEFAULT_OUTPUT_FILE = REPO_ROOT / "genre_taxonomy_results.json"

DEFAULT_PROVIDER = "openai"
POLL_SECONDS = 30.0
# Both providers' batch windows are 24 hours; a little slack on top.
POLL_TIMEOUT_SECONDS = 26 * 60 * 60.0
# Consecutive failed status requests tolerated before giving up.
POLL_MAX_ERRORS = 5

GEMINI_DONE = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}
OPENAI_DONE = {"completed", "failed", "expired", "cancelled"}

BASE_PROMPT = (
    "Given the following list of 'parent' genres, I will provide you a child genre. "
    "Your job is to categorize the child genre into one or more of the parent genres. "
    "So, if the parent genre list was\n\n"
    "[country, pop, metal] and the child genre was pop-country, you would return\n\n"
    '["country", "pop"]\n\n'
    "If the child genre is one of the parent genres exactly, return an empty list.\n\n"
    "Here is the parent list:\n\n" + "\n".join(PARENT_GENRES) + "\n\n"
    "Here is the child genre:\n\n"
    "{genre}\n\n"
    "Return ONLY a JSON array with the parent genres that the child genre belongs to. "
    "Do not include any explanation or additional text."
)


class BatchJobError(RuntimeError):
    """A batch job ended without usable results, or could not be followed."""


def build_prompt(genre: str) -> str:
    """The classification prompt for one genre."""
    # Not str.format: the prompt quotes JSON, and any brace added to it later
    # would be read as a format field.
    return BASE_PROMPT.replace("{genre}", genre)


def parse_parents(text: object) -> list[str] | None:
    """Read a model reply as a list of known parent genres.

    Returns:
        The parents that are in `PARENT_GENRES` (possibly none), or None when
        the reply is not a JSON array of strings at all. None means "no
        answer", which is different from the valid answer "no parents".
    """
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return None
    known = [v.strip().lower() for v in value]
    return [p for p in dict.fromkeys(known) if p in PARENT_GENRES]


def _index_from_key(key: object, count: int) -> int | None:
    """Recover the request index from a `genre-<n>` key."""
    if not isinstance(key, str):
        return None
    prefix, _, number = key.partition("-")
    if prefix != "genre" or not number.isdigit() or int(number) >= count:
        return None
    return int(number)


def _dig(value: Any, *path: str | int) -> Any:
    """Follow keys and indexes through nested JSON; None when any step is absent."""
    for step in path:
        if isinstance(step, int):
            if not isinstance(value, list) or len(value) <= step:
                return None
        elif not isinstance(value, dict) or step not in value:
            return None
        value = value[step]
    return value


def parse_result_lines(
    text: str, child_genres: list[str], provider: Literal["gemini", "openai"]
) -> dict[str, list[str]]:
    """Turn a provider's batch output file into `{genre: [parents]}`.

    A line that reports an error, or whose reply is not a JSON array of
    strings, contributes nothing: that genre is absent from the result, so
    the caller can see the answer is missing instead of reading it as
    "belongs to no parent".
    """
    key_field = "key" if provider == "gemini" else "custom_id"
    reply_path: tuple[str | int, ...] = (
        ("response", "candidates", 0, "content", "parts", 0, "text")
        if provider == "gemini"
        else ("response", "body", "choices", 0, "message", "content")
    )
    results: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as e:
            print(f"Skipping unreadable result line: {e}")
            continue
        index = _index_from_key(_dig(record, key_field), len(child_genres))
        if index is None:
            continue
        genre = child_genres[index]
        parents = parse_parents(_dig(record, *reply_path))
        if parents is None:
            print(f"No usable answer for genre '{genre}': {_dig(record, 'error') or 'bad reply'}")
            continue
        results[genre] = parents
    return results


def poll_until_done(
    fetch: Callable[[], Any],
    state_of: Callable[[Any], str],
    done_states: set[str],
    *,
    job_id: str,
    poll_seconds: float = POLL_SECONDS,
    timeout_seconds: float = POLL_TIMEOUT_SECONDS,
    max_errors: int = POLL_MAX_ERRORS,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Any:
    """Re-fetch a batch job until it reaches a terminal state.

    A failed status request is retried (up to `max_errors` in a row) instead
    of abandoning a job that is still running remotely.

    Raises:
        BatchJobError: On timeout or repeated status failures. The message
            carries the job id, so the run can be picked up with `--resume`.
    """
    deadline = clock() + timeout_seconds
    errors = 0
    while True:
        try:
            job = fetch()
        except Exception as e:  # network trouble while polling
            errors += 1
            if errors >= max_errors:
                raise BatchJobError(
                    f"Lost contact with batch job {job_id} after {errors} failed status "
                    f"requests ({e}). It may still be running; re-run with --resume {job_id}."
                ) from e
            print(f"Status request failed ({e}); retrying")
        else:
            errors = 0
            state = state_of(job)
            if state in done_states:
                print(f"Job finished with state: {state}")
                return job
            print(f"Current state: {state}")
        if clock() >= deadline:
            raise BatchJobError(
                f"Batch job {job_id} did not finish within {timeout_seconds / 3600:.1f} h. "
                f"It may still be running; re-run with --resume {job_id}."
            )
        sleep(poll_seconds)


class GenreTaxonomyClassifier:
    """Classify genre tags under `PARENT_GENRES` with a provider's Batch API."""

    def __init__(
        self,
        api_key: str | None = None,
        provider: Literal["gemini", "openai"] | None = None,
        model: str | None = None,
    ) -> None:
        """Create a classifier for Gemini or OpenAI.

        Args:
            api_key: API key for the chosen provider. If omitted, pulled from env.
            provider: "gemini" or "openai". Defaults to env `LLM_PROVIDER`,
                else "openai".
            model: Optional model name override for the provider.

        Raises:
            ValueError: Unknown provider, or no API key.
            RuntimeError: The provider's SDK is not installed.
        """
        from dotenv import load_dotenv

        load_dotenv()

        chosen = (provider or os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).lower()
        if chosen not in ("gemini", "openai"):
            raise ValueError("provider must be 'gemini' or 'openai'")
        self.provider: Literal["gemini", "openai"] = chosen  # type: ignore[assignment]

        # Exactly one of these is set, and every method goes through
        # `self.provider` to pick it; there is no client attribute that is
        # None for one provider.
        self._gemini: Any = None
        self._gemini_types: Any = None
        self._openai: Any = None

        if self.provider == "gemini":
            self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
            if not self.api_key:
                raise ValueError("Google API key required. Set GOOGLE_API_KEY or pass api_key.")
            self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            try:
                from google import genai
                from google.genai import types
            except ImportError as e:
                raise RuntimeError(
                    "google-genai is required for provider='gemini'. Run `uv sync --extra llm`."
                ) from e
            self._gemini = genai.Client(api_key=self.api_key)
            self._gemini_types = types
        else:
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise ValueError("OpenAI API key required. Set OPENAI_API_KEY or pass api_key.")
            self.model = model or os.getenv("OPENAI_MODEL", "gpt-5-mini")
            try:
                from openai import OpenAI
            except ImportError as e:
                raise RuntimeError(
                    "openai is required for provider='openai'. Run `uv sync --extra llm`."
                ) from e
            self._openai = OpenAI(api_key=self.api_key)

    # ------------------------------------------------------------------
    # Requests
    # ------------------------------------------------------------------

    def _gemini_request(self, genre: str) -> dict[str, Any]:
        return {
            "contents": [{"parts": [{"text": build_prompt(genre)}], "role": "user"}],
            "reasoning": "medium",
            "generation_config": {"response_mime_type": "application/json"},
        }

    def prepare_batch_requests_file(self, child_genres: list[str], output_file: str | Path) -> Path:
        """Write the batch-request JSONL for the selected provider to `output_file`."""
        path = Path(output_file)
        with path.open("w", encoding="utf-8") as f:
            for i, genre in enumerate(child_genres):
                if self.provider == "gemini":
                    request_obj: dict[str, Any] = {
                        "key": f"genre-{i}",
                        "request": self._gemini_request(genre),
                    }
                else:
                    request_obj = {
                        "custom_id": f"genre-{i}",
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": self.model,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a strict genre classifier. "
                                        "Return ONLY a JSON array of allowed parent genres."
                                    ),
                                },
                                {"role": "user", "content": build_prompt(genre)},
                            ],
                            "reasoning_effort": "low",
                        },
                    }
                f.write(json.dumps(request_obj) + "\n")
        print(f"Created {self.provider} batch request file with {len(child_genres)} requests")
        return path

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------

    def submit_batch_file(
        self, input_file: str | Path, display_name: str = "genre-classification"
    ) -> str:
        """Upload a request file and start a batch job. Returns the job id."""
        print(f"Uploading batch file: {input_file}")
        if self.provider == "gemini":
            uploaded = self._gemini.files.upload(
                file=str(input_file),
                config=self._gemini_types.UploadFileConfig(
                    display_name=display_name, mime_type="jsonl"
                ),
            )
            job = self._gemini.batches.create(
                model=self.model, src=uploaded.name, config={"display_name": display_name}
            )
            job_id = job.name
        else:
            with Path(input_file).open("rb") as f:
                uploaded = self._openai.files.create(file=f, purpose="batch")
            job = self._openai.batches.create(
                input_file_id=uploaded.id,
                endpoint="/v1/chat/completions",
                completion_window="24h",
            )
            job_id = job.id
        print(f"Batch job created: {job_id}  (resume with --resume {job_id})")
        return job_id

    def wait_for_job(self, job_id: str, **poll_options: Any) -> Any:
        """Poll a job to completion and return it.

        Raises:
            BatchJobError: The job failed, was cancelled, expired, timed out
                or could not be followed. Returning normally means it
                succeeded, so a caller can never mistake a dead job for an
                empty result.
        """
        if self.provider == "gemini":
            job = poll_until_done(
                lambda: self._gemini.batches.get(name=job_id),
                lambda j: j.state.name,
                GEMINI_DONE,
                job_id=job_id,
                **poll_options,
            )
            state, succeeded = job.state.name, "JOB_STATE_SUCCEEDED"
        else:
            job = poll_until_done(
                lambda: self._openai.batches.retrieve(job_id),
                lambda j: j.status,
                OPENAI_DONE,
                job_id=job_id,
                **poll_options,
            )
            state, succeeded = job.status, "completed"
        if state != succeeded:
            detail = getattr(job, "error", None) or getattr(job, "errors", None) or ""
            raise BatchJobError(f"Batch job {job_id} ended as {state}. {detail}".strip())
        return job

    def _download_results(self, job: Any) -> str:
        """Fetch a finished file-based job's output as text."""
        if self.provider == "gemini":
            file_name = getattr(getattr(job, "dest", None), "file_name", None)
            if not file_name:
                raise BatchJobError("Batch job succeeded but has no result file.")
            print(f"Downloading results from: {file_name}")
            content = self._gemini.files.download(file=file_name)
        else:
            file_id = getattr(job, "output_file_id", None)
            if not file_id:
                # Every request failed: OpenAI then writes only an error file.
                raise BatchJobError(
                    "Batch job completed without an output file "
                    f"(error file: {getattr(job, 'error_file_id', None)})."
                )
            print(f"Downloading results from: {file_id}")
            response = self._openai.files.content(file_id)
            content = getattr(response, "text", None)
            if content is None:
                content = getattr(response, "content", response)
        if isinstance(content, bytes | bytearray):
            return bytes(content).decode("utf-8")
        return str(content)

    def _collect(self, job_id: str, child_genres: list[str], **poll_options: Any) -> dict:
        job = self.wait_for_job(job_id, **poll_options)
        if self.provider == "gemini" and getattr(job.dest, "inlined_responses", None):
            return self._inline_results(job, child_genres)
        return parse_result_lines(self._download_results(job), child_genres, self.provider)

    @staticmethod
    def _inline_results(job: Any, child_genres: list[str]) -> dict[str, list[str]]:
        results: dict[str, list[str]] = {}
        for genre, inline in zip(child_genres, job.dest.inlined_responses, strict=False):
            response = getattr(inline, "response", None)
            parents = parse_parents(getattr(response, "text", None)) if response else None
            if parents is None:
                print(f"No usable answer for genre '{genre}': {getattr(inline, 'error', None)}")
                continue
            results[genre] = parents
        return results

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_batch(
        self,
        child_genres: list[str],
        use_file: bool = False,
        resume_job: str | None = None,
        **poll_options: Any,
    ) -> dict[str, list[str]]:
        """Classify genres and return `{genre: [parents]}`.

        Genres that are themselves parents are answered locally with `[]`.
        A genre the model gave no usable answer for is absent from the
        result.

        Args:
            child_genres: Genres to classify.
            use_file: Force a file-based batch (always used for OpenAI and
                for more than 100 genres).
            resume_job: Id of a job submitted earlier for this same list, in
                the same order; skips submission and collects its results.
            **poll_options: Overrides for `poll_until_done`.

        Raises:
            BatchJobError: The job did not succeed.
        """
        if not child_genres:
            return {}
        if all(g in PARENT_GENRES for g in child_genres):
            return {g: [] for g in child_genres}

        if resume_job:
            print(f"Resuming batch job {resume_job}")
            results = self._collect(resume_job, child_genres, **poll_options)
        elif use_file or len(child_genres) > 100 or self.provider == "openai":
            print(f"Processing {len(child_genres)} genres with a {self.provider} batch file...")
            # A private temporary directory: nothing is written to (or
            # deleted from) whatever directory the script was started in.
            with tempfile.TemporaryDirectory(prefix="genre-batch-") as tmp:
                request_file = self.prepare_batch_requests_file(
                    child_genres, Path(tmp) / "batch_requests.jsonl"
                )
                job_id = self.submit_batch_file(request_file)
            results = self._collect(job_id, child_genres, **poll_options)
        else:
            job = self._gemini.batches.create(
                model=self.model,
                src=[self._gemini_request(g) for g in child_genres],
                config={"display_name": "genre-classification-inline"},
            )
            print(f"Batch job created: {job.name}  (resume with --resume {job.name})")
            results = self._collect(job.name, child_genres, **poll_options)

        for genre in child_genres:
            if genre in PARENT_GENRES:
                results[genre] = []
        return results

    def classify_genre(self, child_genre: str) -> list[str]:
        """Classify a single genre. Works with either provider.

        Raises:
            BatchJobError: The job failed or returned no usable answer.
        """
        if child_genre in PARENT_GENRES:
            return []
        results = self.process_batch([child_genre])
        if child_genre not in results:
            raise BatchJobError(f"No usable answer for genre '{child_genre}'")
        return results[child_genre]


def write_results(
    results: dict[str, list[str]],
    genres: list[str],
    output_file: Path,
    *,
    allow_partial: bool = False,
) -> list[str]:
    """Write the taxonomy file, unless that would lose data.

    The file is replaced atomically, and only when every genre has an answer
    (or `allow_partial` is set and at least one does). Returns the genres
    with no answer.

    Raises:
        BatchJobError: Nothing was written because results are empty or
            incomplete.
    """
    missing = [g for g in genres if g not in results]
    if not results:
        raise BatchJobError(f"No results; {output_file} was left untouched.")
    if missing and not allow_partial:
        raise BatchJobError(
            f"{len(missing)} of {len(genres)} genres have no answer "
            f"(e.g. {', '.join(missing[:5])}); {output_file} was left untouched. "
            "Re-run, or pass --allow-partial to write what there is."
        )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output_file.parent, prefix=output_file.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp_name, output_file)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return missing


def main(argv: list[str] | None = None) -> None:
    """Classify every genre in the genres file and write the taxonomy JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=["gemini", "openai"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--genres", type=Path, default=DEFAULT_GENRES_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--resume", metavar="JOB_ID", default=None, help="Collect an earlier job.")
    parser.add_argument(
        "--timeout-hours", type=float, default=POLL_TIMEOUT_SECONDS / 3600, help="Polling limit."
    )
    parser.add_argument(
        "--allow-partial", action="store_true", help="Write even if some genres have no answer."
    )
    args = parser.parse_args(argv)

    if not args.genres.exists():
        parser.error(f"genres file not found: {args.genres}")
    with args.genres.open(encoding="utf-8") as f:
        genres = list(dict.fromkeys(line.strip() for line in f if line.strip()))

    classifier = GenreTaxonomyClassifier(provider=args.provider, model=args.model)
    print(f"Processing {len(genres)} genres...")
    try:
        results = classifier.process_batch(
            genres,
            use_file=len(genres) > 100,
            resume_job=args.resume,
            timeout_seconds=args.timeout_hours * 3600,
        )
        missing = write_results(results, genres, args.output, allow_partial=args.allow_partial)
    except BatchJobError as e:
        raise SystemExit(f"error: {e}") from e
    print(f"Results saved to {args.output} ({len(results)} genres, {len(missing)} missing)")


if __name__ == "__main__":
    main()
