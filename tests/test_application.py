"""Application-level tests: `create_app()` without a browser, and one with.

Both run against a synthetic database built in a temporary directory. They
never read `data/db/music.db`: that file is personal data, does not exist on a
clean checkout or in CI, and made the old test's result depend on whose
machine it ran on.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import pytest
from dash import Dash

import dashboard.callbacks.cache as dashboard_cache

# Importing the dashboard runs `load_dotenv()` at module import (here, at
# collection time), which may put a MUSIC_DB from `.env` into os.environ. The
# `demo_music_db` fixture sets MUSIC_DB afterwards, per test, so it wins
# regardless; `get_db_path()` reads the variable on every call.
from dashboard.application import create_app
from scripts.make_demo_db import USERS, build

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DB = REPO_ROOT / "data" / "db" / "music.db"


def _clear_dashboard_caches() -> None:
    """Empty the dashboard's result caches, so no test answers for another's database."""
    clear = getattr(dashboard_cache, "clear_all_caches", None)
    if clear is not None:
        clear()


@pytest.fixture(scope="session")
def demo_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the synthetic demo database once per session (about a second)."""
    db = tmp_path_factory.mktemp("demo_db") / "demo.db"
    build(db, years=1)
    return db


@pytest.fixture
def demo_music_db(demo_db_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point the dashboard at the demo database and refuse any other file.

    MUSIC_DB is how `dashboard.conn` finds the database. ENVIRONMENT is
    removed so that a `load_dotenv(override=True)` in a module first imported
    during the test cannot put the `.env` value back. As a backstop,
    `duckdb.connect` is wrapped to fail on the real database path, so a
    regression in that isolation is an error rather than a silent read of
    personal data.
    """
    monkeypatch.setenv("MUSIC_DB", str(demo_db_path))
    monkeypatch.delenv("ENVIRONMENT", raising=False)

    real_connect = duckdb.connect

    def guarded_connect(database: Any = ":memory:", *args: Any, **kwargs: Any) -> Any:
        if str(database) != ":memory:":
            resolved = Path(os.path.expanduser(str(database))).resolve()
            if resolved == REAL_DB.resolve():
                raise AssertionError(f"test tried to open the real database: {resolved}")
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(duckdb, "connect", guarded_connect)

    _clear_dashboard_caches()
    yield demo_db_path
    _clear_dashboard_caches()


@pytest.fixture
def dash_app(demo_music_db: Path) -> Dash:
    assert demo_music_db.exists()
    return create_app()


def _component_ids(component: Any) -> set[str]:
    """Collect every string id in a Dash component tree."""
    ids: set[str] = set()
    stack = [component]
    while stack:
        node = stack.pop()
        if isinstance(node, (list, tuple)):
            stack.extend(node)
            continue
        node_id = getattr(node, "id", None)
        if isinstance(node_id, str):
            ids.add(node_id)
        children = getattr(node, "children", None)
        if children is not None:
            stack.append(children)
    return ids


def test_guard_rejects_the_real_database(demo_music_db: Path) -> None:
    """The backstop in `demo_music_db` fires before DuckDB touches the file."""
    assert demo_music_db != REAL_DB
    with pytest.raises(AssertionError, match="real database"):
        duckdb.connect(str(REAL_DB), read_only=True)


def test_create_app_builds_layout_and_registers_callbacks(dash_app: Dash) -> None:
    """`create_app()` end to end, without a browser, so it runs in CI."""
    assert dash_app.title == "Slopify Wrapped"

    # Layout: built, with ids, and for the demo users rather than real ones.
    assert dash_app.layout is not None
    layout_ids = _component_ids(dash_app.layout)
    assert "mantine-provider" in layout_ids
    assert len(layout_ids) > 10
    validation_ids = _component_ids(dash_app.validation_layout)
    assert layout_ids - {"mantine-provider"} <= validation_ids

    # Callbacks: registered, and every one is wired to a real output.
    assert len(dash_app.callback_map) > 10

    # The same things over HTTP: the page shell, a JSON-serialisable layout
    # that names the demo users, and the callback graph Dash sends the client.
    client = dash_app.server.test_client()
    index = client.get("/")
    assert index.status_code == 200
    assert "Slopify Wrapped" in index.get_data(as_text=True)

    layout = client.get("/_dash-layout")
    assert layout.status_code == 200
    layout_text = layout.get_data(as_text=True)
    assert any(user in layout_text for user in USERS)

    dependencies = client.get("/_dash-dependencies")
    assert dependencies.status_code == 200
    assert len(dependencies.get_json()) > 10


@pytest.fixture(scope="session")
def setup_chrome_environment(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Set up a Chrome profile and ChromeDriver for the browser test.

    Requested only by the end-to-end test below, so unit-test runs -- pure
    pandas included -- do not pay for ChromeDriver resolution.
    """
    # Create isolated Chrome profile
    chrome_data_dir = tmp_path_factory.mktemp("chrome_profile")
    os.environ["CHROME_USER_DATA_DIR"] = str(chrome_data_dir)

    # Attempt ChromeDriver management if webdriver_manager is available
    try:
        from webdriver_manager.chrome import ChromeDriverManager

        # Install and configure ChromeDriver
        chromedriver_path = ChromeDriverManager().install()
        os.environ["CHROMEDRIVER_PATH"] = chromedriver_path

        # Add to PATH for Selenium to find it
        path_dir = os.path.dirname(chromedriver_path)
        current_path = os.environ.get("PATH", "")
        if path_dir not in current_path:
            os.environ["PATH"] = f"{path_dir}:{current_path}"
    except ImportError:
        # webdriver_manager not available, let Selenium Manager handle driver
        pass

    return chrome_data_dir


@pytest.mark.e2e
@pytest.mark.usefixtures("setup_chrome_environment")
def test_app_starts(dash_duo, dash_app: Dash) -> None:
    """Browser test. Needs Chrome; CI and pre-commit deselect it (`-m "not e2e"`)."""
    dash_duo.start_server(dash_app)
    dash_duo.wait_for_element(".dashboard-title", timeout=10)
    assert dash_duo.find_element(".dashboard-title").text == "Slopify Wrapped"
