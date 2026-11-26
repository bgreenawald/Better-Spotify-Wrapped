"""
Module to create and run Dash Spotify Dashboard application.

Updated to use preloaded DuckDB data rather than loading JSON/API at runtime.
"""

import contextlib
import logging
import os
import sys
from pathlib import Path

# Running this file directly (`python dashboard/application.py`, the command
# both README and CLAUDE.md document) puts dashboard/ on sys.path rather than
# the repository root, so `import dashboard...` below failed with
# ModuleNotFoundError. Put the root on the path first so the documented
# command works; `python -m dashboard.application` was unaffected.
if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dash_bootstrap_components as dbc
import dash_mantine_components as dmc  # type: ignore
import duckdb
import pandas as pd
from dash import Dash, _dash_renderer
from dotenv import load_dotenv

# dash-mantine-components 3 requires React 19, but Dash still loads React 18
# by default, and the page renders blank with only a console error. Opt in to
# 19 before any app is created.
if int(dmc.__version__.split(".")[0]) >= 3:
    _dash_renderer._set_react_version("19.2.4")

from dashboard.callbacks.callbacks import register_callbacks
from dashboard.callbacks.trends import TREND_SELECTIONS, trend_section
from dashboard.conn import DatabaseUnavailableError, get_db_connection
from dashboard.layouts.layouts import create_layout
from src.metrics.utils import local_ts_sql

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Only override environment variables in explicit local/test scenarios to prevent overwriting deploy-time env vars
should_override = os.environ.get("ENVIRONMENT", "") in ["local", "dev", "development", "test"]
load_dotenv(override=should_override)


def _load_layout_bounds(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load just what the layout needs to build its filter controls.

    The layout uses only three things from this frame: the set of user ids,
    the overall min/max timestamp for the date pickers, and the distinct years
    for the year dropdown. It previously received the entire enriched plays
    table -- 525k rows and ~318 MB resident -- to answer those three
    questions.

    Returning two rows per (user, year) is enough: the global min and max are
    exact, every year is present, and every user appears.

    Args:
        conn: Open DuckDB connection.

    Returns:
        A small DataFrame with `user_id` and `ts` columns.
    """
    local_ts = local_ts_sql("played_at")
    sql = f"""
        SELECT user_id,
               EXTRACT(year FROM {local_ts}) AS yr,
               MIN({local_ts}) AS min_ts,
               MAX({local_ts}) AS max_ts
        FROM fact_plays
        GROUP BY user_id, yr
        ORDER BY user_id, yr
    """
    empty = pd.DataFrame({"user_id": pd.Series(dtype=str), "ts": pd.Series(dtype="datetime64[ns]")})
    try:
        agg = conn.execute(sql).df()
    except duckdb.CatalogException:
        # No schema at all (a fresh file, or MUSIC_DB=":memory:"). The page
        # still loads, with empty filters, and the log says what to run.
        logger.warning("fact_plays does not exist; run `slopify init-db` and the ingest steps.")
        return empty
    if agg.empty:
        return empty

    rows = pd.concat(
        [
            agg[["user_id", "min_ts"]].rename(columns={"min_ts": "ts"}),
            agg[["user_id", "max_ts"]].rename(columns={"max_ts": "ts"}),
        ],
        ignore_index=True,
    )
    rows["ts"] = pd.to_datetime(rows["ts"], errors="coerce")
    return rows.dropna(subset=["ts"]).reset_index(drop=True)


def create_app() -> Dash:
    """Create and configure the Dash application.

    Reads the user ids and timestamp bounds the filters need, builds the
    layout and registers the callbacks. It does not load play data: each
    callback queries DuckDB for what it needs.

    Returns:
        Dash: Configured Dash application.

    Raises:
        Exception: Propagated from opening the database.
    """
    # Path to dashboard assets directory
    assets_path = Path(__file__).parent / "assets"
    # Highcharts and its modules are plain files in assets/, which Dash serves
    # as <script> tags in alphabetical order: highcharts.js first, then
    # highcharts_renderer.js, sunburst.js (which bundles treemap) and venn.js.
    # That is the only way they are loaded; the renderer no longer injects
    # them a second time (Highcharts error #16).
    app = Dash(
        __name__,
        title="Slopify Wrapped",
        assets_folder=str(assets_path),
        external_stylesheets=[dbc.themes.BOOTSTRAP],
    )
    # Allow callbacks to reference components that are rendered dynamically
    # (Tab 2 only mounts one selected chart at a time)
    app.config.suppress_callback_exceptions = True

    # Read the layout's bounds. conn is bound before the try, so a failure in
    # get_db_connection() cannot reach the finally with the name unbound -- that
    # raised NameError, which contextlib.suppress then hid.
    conn = None
    try:
        conn = get_db_connection()
        history_df = _load_layout_bounds(conn)
    except Exception:
        logger.exception("Error reading from DuckDB:")
        raise
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()

    # Initialize app layout and register callbacks
    logger.info("Initializing layout and callbacks...")
    base_layout = create_layout(history_df)
    app.layout = dmc.MantineProvider(
        id="mantine-provider",
        defaultColorScheme="light",
        withCssVariables=True,
        theme={
            "primaryColor": "green",
        },
        children=base_layout,
    )

    # The validation layout adds the Trends sections, which are mounted one at
    # a time, so Dash can check callbacks against every id they use. They come
    # from the same function that renders them rather than a hand-kept copy.
    # It reuses `base_layout` (building it twice doubled start-up work) and
    # keeps the provider, since the theme callback writes to `mantine-provider`.
    app.validation_layout = dmc.MantineProvider(
        id="mantine-provider",
        children=[
            base_layout,
            *(trend_section(selection, history_df) for selection in TREND_SELECTIONS),
        ],
    )

    # A callback that cannot open the database (an ingest holds the write
    # lock) answers 503 with the explanation instead of a bare 500 traceback.
    @app.server.errorhandler(DatabaseUnavailableError)
    def _database_unavailable(error: DatabaseUnavailableError):
        return str(error), 503

    register_callbacks(app, history_df)
    logger.info("App initialization complete.")

    return app


def debug_enabled() -> bool:
    """Whether to run the Dash dev server in debug mode.

    Off unless `DASH_DEBUG` is set to a true value: debug mode serves an
    interactive debugger that runs arbitrary code, so it must be asked for.
    """
    return os.environ.get("DASH_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


if __name__ == "__main__":
    try:
        app = create_app()
    except (DatabaseUnavailableError, OSError) as e:
        # A missing or locked database is an operator problem with a known
        # remedy; say it without a traceback.
        sys.exit(f"Cannot start the dashboard: {e}")
    app.run(debug=debug_enabled())
