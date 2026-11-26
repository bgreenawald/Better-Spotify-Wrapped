"""scripts/bootstrap_worktree.sh, exercised in a throwaway git repository."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_worktree.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash"
)


def _clean_env() -> dict[str, str]:
    """os.environ without GIT_* variables.

    Inside a git hook (e.g. pre-commit) git exports GIT_DIR, GIT_INDEX_FILE and
    friends; inheriting them would point these throwaway repos at the real one.
    """
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _git(cwd: Path, *args: str) -> None:
    env = {
        **_clean_env(),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True)


def _run(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=cwd,
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def repos(tmp_path: Path) -> tuple[Path, Path]:
    """A primary worktree holding shared data, and a second, empty worktree."""
    primary = tmp_path / "primary"
    primary.mkdir()
    _git(primary, "init", "-q")
    (primary / "tracked.txt").write_text("x")
    _git(primary, "add", "tracked.txt")
    _git(primary, "commit", "-q", "-m", "init")

    (primary / "data").mkdir()
    (primary / "data" / "music.db").write_text("precious")
    (primary / ".env").write_text("SECRET=1")
    (primary / ".venv").mkdir()

    second = tmp_path / "second"
    _git(primary, "worktree", "add", "-q", str(second), "-b", "feature")
    return primary, second


def test_links_what_the_source_has_and_nothing_else(repos: tuple[Path, Path]) -> None:
    primary, second = repos

    result = _run(second)

    assert result.returncode == 0, result.stderr
    assert (second / "data").is_symlink()
    assert (second / "data" / "music.db").read_text() == "precious"
    assert (second / ".env").read_text() == "SECRET=1"
    # Absent from the source: no dangling link is created.
    assert not (second / "resources").is_symlink()
    assert not (second / "tmp").is_symlink()
    # Not linked by default: its editable install points at the primary worktree.
    assert not (second / ".venv").exists()


def test_with_venv_opts_in(repos: tuple[Path, Path]) -> None:
    _primary, second = repos

    assert _run(second, "--with-venv").returncode == 0
    assert (second / ".venv").is_symlink()


def test_force_keeps_a_real_directory_when_the_source_is_missing(
    repos: tuple[Path, Path],
) -> None:
    """--force used to `rm -rf` the destination before noticing there was no source."""
    _primary, second = repos
    (second / "resources").mkdir()
    (second / "resources" / "keep.txt").write_text("mine")

    result = _run(second, "--force")

    assert result.returncode == 0, result.stderr
    assert (second / "resources" / "keep.txt").read_text() == "mine"
    assert not (second / "resources").is_symlink()


def test_force_never_deletes_a_non_empty_real_directory(repos: tuple[Path, Path]) -> None:
    primary, second = repos
    (second / "data").mkdir()
    (second / "data" / "local.db").write_text("also precious")

    result = _run(second, "--force")

    assert result.returncode == 1
    assert "Refusing to delete non-empty directory" in result.stderr
    assert (second / "data" / "local.db").read_text() == "also precious"
    assert (primary / "data" / "music.db").read_text() == "precious"
    # The other paths were still linked.
    assert (second / ".env").is_symlink()


def test_force_replaces_files_symlinks_and_empty_directories(repos: tuple[Path, Path]) -> None:
    primary, second = repos
    (second / ".env").write_text("OLD=1")
    (second / "data").mkdir()

    result = _run(second, "--force")

    assert result.returncode == 0, result.stderr
    assert (second / ".env").read_text() == "SECRET=1"
    assert (second / "data").is_symlink()
    assert (primary / ".env").read_text() == "SECRET=1"


def test_force_replacing_a_symlink_leaves_its_target_alone(
    repos: tuple[Path, Path], tmp_path: Path
) -> None:
    _primary, second = repos
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep.txt").write_text("mine")
    (second / "data").symlink_to(elsewhere)

    result = _run(second, "--force")

    assert result.returncode == 0, result.stderr
    assert (elsewhere / "keep.txt").read_text() == "mine"
    assert (second / "data" / "music.db").read_text() == "precious"


def test_without_force_existing_paths_are_left_alone(repos: tuple[Path, Path]) -> None:
    _primary, second = repos
    (second / ".env").write_text("OLD=1")

    result = _run(second)

    assert result.returncode == 0, result.stderr
    assert (second / ".env").read_text() == "OLD=1"
    assert not (second / ".env").is_symlink()


def test_missing_from_path_is_reported(repos: tuple[Path, Path]) -> None:
    """A --from whose parent does not exist used to exit silently under `set -e`."""
    _primary, second = repos

    result = _run(second, "--from", str(second / "no" / "such" / "dir"))

    assert result.returncode == 1
    assert "does not exist or is not a directory" in result.stderr


def test_linking_a_worktree_to_itself_is_refused(repos: tuple[Path, Path]) -> None:
    primary, _second = repos

    result = _run(primary, "--from", ".", "--force")

    assert result.returncode == 1
    assert "same worktree" in result.stderr
    assert (primary / "data" / "music.db").read_text() == "precious"
    assert not (primary / "data").is_symlink()


def test_same_worktree_is_detected_through_a_symlinked_path(
    repos: tuple[Path, Path], tmp_path: Path
) -> None:
    """REPO_ROOT and --from are both canonicalized before they are compared."""
    primary, _second = repos
    alias = tmp_path / "alias"
    alias.symlink_to(primary)

    result = _run(primary, "--from", str(alias), "--force")

    assert result.returncode == 1
    assert "same worktree" in result.stderr
    assert not (primary / "data").is_symlink()


def test_dry_run_changes_nothing(repos: tuple[Path, Path]) -> None:
    _primary, second = repos
    (second / ".env").write_text("OLD=1")

    result = _run(second, "--force", "--dry-run")

    assert result.returncode == 0, result.stderr
    assert (second / ".env").read_text() == "OLD=1"
    assert not (second / "data").exists()
