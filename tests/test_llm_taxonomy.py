"""llm/get_subgenre_taxonomy.py, with the provider SDKs replaced by fakes."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import llm.get_subgenre_taxonomy as tax
from src import load_genre_taxonomy as loader

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# One parent list
# --------------------------------------------------------------------------


def test_classifier_and_loader_share_one_parent_list() -> None:
    assert tax.PARENT_GENRES is loader.PARENT_GENRES
    assert "hip hop" in loader.PARENT_GENRES


def test_prompt_lists_exactly_the_parents() -> None:
    prompt = tax.build_prompt("vapor twitch")
    listed = prompt.split("Here is the parent list:\n\n")[1].split("\n\nHere is the child")[0]

    assert listed.split("\n") == loader.PARENT_GENRES
    assert "vapor twitch" in prompt


def test_prompt_example_is_valid_json() -> None:
    """The example answer used single quotes, which is not the JSON it asks for."""
    example = tax.build_prompt("x").split("you would return\n\n")[1].split("\n")[0]

    assert json.loads(example) == ["country", "pop"]


def test_module_imports_without_either_sdk() -> None:
    code = (
        "import sys\n"
        "sys.modules['openai'] = None\n"
        "sys.modules['google.genai'] = None\n"
        "import llm.get_subgenre_taxonomy as m\n"
        "print(len(m.PARENT_GENRES))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(len(loader.PARENT_GENRES))


def test_script_runs_from_another_directory(tmp_path: Path) -> None:
    script = REPO_ROOT / "llm" / "get_subgenre_taxonomy.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# --------------------------------------------------------------------------
# Reply parsing
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('["rock", "pop"]', ["rock", "pop"]),
        ('["Rock ", "made up", "rock"]', ["rock"]),
        ("[]", []),
        ('{"rock": true}', None),
        ('"rock"', None),
        ("[1, 2]", None),
        ("not json", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_parents(text: object, expected: list[str] | None) -> None:
    assert tax.parse_parents(text) == expected


def _openai_line(i: int, content: object = None, **overrides: object) -> str:
    body: dict = {"choices": [{"message": {"content": content}}]}
    record: dict = {"custom_id": f"genre-{i}", "response": {"body": body}}
    record.update(overrides)
    return json.dumps(record)


def test_openai_result_lines_tolerate_malformed_records() -> None:
    genres = ["a", "b", "c", "d", "e", "f"]
    text = "\n".join(
        [
            _openai_line(0, '["rock"]'),
            _openai_line(1, response={"body": {"choices": []}}),  # empty choices
            _openai_line(2, response=None, error={"message": "boom"}),
            _openai_line(3, '{"not": "a list"}'),
            _openai_line(99, '["rock"]'),  # index out of range
            json.dumps({"custom_id": 5, "response": "a string"}),  # wrong types
            "{broken json",
            json.dumps(["a", "list"]),
            _openai_line(4, "[]"),
        ]
    )

    assert tax.parse_result_lines(text, genres, "openai") == {"a": ["rock"], "e": []}


def test_gemini_result_lines() -> None:
    reply = {"candidates": [{"content": {"parts": [{"text": '["jazz"]'}]}}]}
    text = "\n".join(
        [
            json.dumps({"key": "genre-1", "response": reply}),
            json.dumps({"key": "genre-0", "response": {"candidates": []}}),
        ]
    )

    assert tax.parse_result_lines(text, ["a", "b"], "gemini") == {"b": ["jazz"]}


# --------------------------------------------------------------------------
# Polling
# --------------------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def __call__(self) -> float:
        return self.now


def test_polling_times_out_with_the_job_id() -> None:
    clock = _Clock()

    with pytest.raises(tax.BatchJobError, match="--resume job-1"):
        tax.poll_until_done(
            lambda: "running",
            lambda job: job,
            {"done"},
            job_id="job-1",
            poll_seconds=30,
            timeout_seconds=120,
            sleep=clock.sleep,
            clock=clock,
        )
    assert clock.now == 120


def test_polling_retries_transient_errors() -> None:
    clock = _Clock()
    answers: list[object] = [ConnectionError("blip"), "running", ConnectionError("blip"), "done"]

    def fetch() -> object:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    job = tax.poll_until_done(
        fetch, lambda j: j, {"done"}, job_id="j", sleep=clock.sleep, clock=clock
    )
    assert job == "done"


def test_polling_gives_up_after_repeated_errors() -> None:
    clock = _Clock()

    def fetch() -> object:
        raise ConnectionError("down")

    with pytest.raises(tax.BatchJobError, match="Lost contact with batch job j"):
        tax.poll_until_done(
            fetch, lambda j: j, {"done"}, job_id="j", max_errors=3, sleep=clock.sleep, clock=clock
        )


# --------------------------------------------------------------------------
# OpenAI end to end, against a fake client
# --------------------------------------------------------------------------


class _FakeOpenAI:
    """Just enough of the OpenAI client for one batch round trip."""

    final_status = "completed"
    output = ""

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.uploaded: list[str] = []
        self.created = 0
        outer = self

        class _Files:
            def create(self, file, purpose):  # noqa: ANN001, ANN202, ARG002
                outer.uploaded.append(file.read().decode("utf-8"))
                return SimpleNamespace(id="file-1")

            def content(self, file_id):  # noqa: ANN001, ANN202, ARG002
                return SimpleNamespace(text=outer.output)

        class _Batches:
            def create(self, **kwargs):  # noqa: ANN003, ANN202, ARG002
                outer.created += 1
                return SimpleNamespace(id="batch-1", status="validating")

            def retrieve(self, batch_id):  # noqa: ANN001, ANN202
                has_output = outer.final_status == "completed" and outer.output
                return SimpleNamespace(
                    id=batch_id,
                    status=outer.final_status,
                    output_file_id="out-1" if has_output else None,
                    error_file_id=None,
                    errors=None,
                )

        self.files = _Files()
        self.batches = _Batches()


@pytest.fixture
def openai_classifier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    monkeypatch.setattr(_FakeOpenAI, "final_status", "completed")
    monkeypatch.setattr(_FakeOpenAI, "output", "")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.chdir(tmp_path)
    return tax.GenreTaxonomyClassifier(api_key="k", provider="openai")


def test_default_provider_can_classify_a_single_genre(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`classify_genre` used to call a Gemini-only path on a client that was None."""
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    monkeypatch.setattr(_FakeOpenAI, "output", _openai_line(0, '["rock", "pop"]'))
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.chdir(tmp_path)

    classifier = tax.GenreTaxonomyClassifier()

    assert classifier.provider == "openai"
    assert classifier.classify_genre("pop rock") == ["rock", "pop"]
    assert classifier.classify_genre("rock") == []


def test_batch_leaves_nothing_in_the_working_directory(openai_classifier, tmp_path: Path) -> None:
    _FakeOpenAI.output = "\n".join([_openai_line(0, '["rock"]'), _openai_line(1, '["jazz"]')])

    results = openai_classifier.process_batch(["indie rock", "bebop", "pop"])

    assert results == {"indie rock": ["rock"], "bebop": ["jazz"], "pop": []}
    assert list(tmp_path.iterdir()) == []
    requests = [json.loads(line) for line in openai_classifier._openai.uploaded[0].splitlines()]
    assert [r["custom_id"] for r in requests] == ["genre-0", "genre-1", "genre-2"]


@pytest.mark.parametrize("status", ["cancelled", "expired", "failed"])
def test_dead_batch_raises_instead_of_returning_nothing(openai_classifier, status: str) -> None:
    _FakeOpenAI.final_status = status

    with pytest.raises(tax.BatchJobError, match=f"ended as {status}"):
        openai_classifier.process_batch(["indie rock"])


def test_completed_batch_without_output_raises(openai_classifier) -> None:
    with pytest.raises(tax.BatchJobError, match="without an output file"):
        openai_classifier.process_batch(["indie rock"])


def test_resume_collects_without_resubmitting(openai_classifier) -> None:
    _FakeOpenAI.output = _openai_line(0, '["rock"]')

    results = openai_classifier.process_batch(["indie rock"], resume_job="batch-earlier")

    assert results == {"indie rock": ["rock"]}
    assert openai_classifier._openai.created == 0


def test_missing_sdk_is_reported_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "openai", None)

    with pytest.raises(RuntimeError, match="uv sync --extra llm"):
        tax.GenreTaxonomyClassifier(api_key="k", provider="openai")


# --------------------------------------------------------------------------
# Writing the taxonomy file
# --------------------------------------------------------------------------


def test_empty_results_never_overwrite_the_taxonomy(tmp_path: Path) -> None:
    out = tmp_path / "genre_taxonomy_results.json"
    out.write_text('{"keep": ["rock"]}')

    with pytest.raises(tax.BatchJobError, match="left untouched"):
        tax.write_results({}, ["a"], out)

    assert json.loads(out.read_text()) == {"keep": ["rock"]}


def test_incomplete_results_need_allow_partial(tmp_path: Path) -> None:
    out = tmp_path / "genre_taxonomy_results.json"
    out.write_text('{"keep": ["rock"]}')

    with pytest.raises(tax.BatchJobError, match="1 of 2 genres"):
        tax.write_results({"a": ["rock"]}, ["a", "b"], out)
    assert json.loads(out.read_text()) == {"keep": ["rock"]}

    assert tax.write_results({"a": ["rock"]}, ["a", "b"], out, allow_partial=True) == ["b"]
    assert json.loads(out.read_text()) == {"a": ["rock"]}
    assert [p.name for p in tmp_path.iterdir()] == [out.name]


@pytest.mark.usefixtures("openai_classifier")
def test_main_with_a_cancelled_batch_keeps_the_existing_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _FakeOpenAI.final_status = "cancelled"
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    genres = tmp_path / "genres.txt"
    genres.write_text("indie rock\nbebop\n")
    out = tmp_path / "out.json"
    out.write_text('{"keep": ["rock"]}')

    with pytest.raises(SystemExit, match="ended as cancelled"):
        tax.main(["--provider", "openai", "--genres", str(genres), "--output", str(out)])

    assert json.loads(out.read_text()) == {"keep": ["rock"]}
