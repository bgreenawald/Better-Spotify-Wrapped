"""App shell: database connection, empty-database start-up, assets and theme wiring.

None of these read `data/db/music.db`; each builds what it needs under
`tmp_path` or uses an in-memory database.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from dashboard import application, conn
from dashboard.components.filters import (
    create_social_date_range_filter,
    create_year_range_filter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS = REPO_ROOT / "dashboard" / "assets"


def _find(component, component_id: str):
    """Return the first component with `component_id` in a layout tree, or None."""
    if getattr(component, "id", None) == component_id:
        return component
    children = getattr(component, "children", None)
    if children is None:
        return None
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        found = _find(child, component_id)
        if found is not None:
            return found
    return None


@pytest.fixture
def empty_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A database with the schema and no rows, as after `slopify init-db`."""
    db = tmp_path / "empty.db"
    con = duckdb.connect(str(db))
    con.execute((REPO_ROOT / "DDL.sql").read_text())
    con.close()
    monkeypatch.setenv("MUSIC_DB", str(db))
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    return db


# --- dashboard/conn.py -------------------------------------------------------


def test_memory_database_is_not_opened_read_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUSIC_DB", ":memory:")
    con = conn.get_db_connection()
    try:
        # DuckDB refuses read_only for :memory:, so reaching here is the fix;
        # a write shows the connection is an ordinary one.
        con.execute("CREATE TABLE t AS SELECT 1 AS x")
        assert con.execute("SELECT x FROM t").fetchone() == (1,)
    finally:
        con.close()


@pytest.mark.usefixtures("empty_db")
def test_file_database_is_opened_read_only() -> None:
    with conn.db_cursor() as con, pytest.raises(duckdb.Error):
        con.execute("CREATE TABLE t AS SELECT 1 AS x")


def test_missing_database_file_is_an_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUSIC_DB", str(tmp_path / "nope.db"))
    with pytest.raises(OSError, match="not found"):
        conn.get_db_connection()


@pytest.mark.usefixtures("empty_db")
def test_locked_database_raises_a_readable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def locked(*_args, **_kwargs):
        raise duckdb.IOException("IO Error: Could not set lock on file")

    monkeypatch.setattr(conn.duckdb, "connect", locked)
    with pytest.raises(conn.DatabaseUnavailableError) as excinfo:
        conn.get_db_connection()
    message = str(excinfo.value)
    assert "being written by another process" in message
    assert isinstance(excinfo.value.__cause__, duckdb.IOException)


@pytest.mark.usefixtures("empty_db")
def test_connecting_does_not_log_at_info(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger=conn.logger.name), conn.db_cursor():
        pass
    assert not [r for r in caplog.records if r.name == conn.logger.name]


# --- filters with no plays ---------------------------------------------------


@pytest.mark.parametrize("factory", [create_year_range_filter, create_social_date_range_filter])
def test_date_filters_fall_back_to_today_without_plays(factory) -> None:
    empty = pd.DataFrame({"user_id": pd.Series(dtype=str), "ts": pd.Series(dtype="datetime64[ns]")})
    component = factory(empty)
    picker = next(c for c in component.children if type(c).__name__ == "DatePickerInput")
    assert picker.value == [date.today(), date.today()]
    assert picker.minDate == date.today()
    # NaT here used to fail when Dash serialised the layout.
    json.dumps(component.to_plotly_json(), default=str)


def test_year_range_filter_uses_data_bounds() -> None:
    df = pd.DataFrame({"ts": pd.to_datetime(["2021-03-04 10:00", "2023-11-05 23:00"])})
    component = create_year_range_filter(df)
    picker = next(c for c in component.children if type(c).__name__ == "DatePickerInput")
    assert picker.value == [date(2021, 3, 4), date(2023, 11, 5)]


# --- create_app --------------------------------------------------------------


@pytest.mark.usefixtures("empty_db")
def test_create_app_builds_a_layout_from_an_empty_database() -> None:
    app = application.create_app()
    assert app.layout.id == "mantine-provider"
    assert _find(app.layout, "user-id-dropdown").options == []
    assert _find(app.layout, "date-range-mc").value == [date.today(), date.today()]


def test_layout_bounds_tolerate_a_database_without_tables() -> None:
    con = duckdb.connect(":memory:")
    try:
        bounds = application._load_layout_bounds(con)
    finally:
        con.close()
    assert bounds.empty
    assert list(bounds.columns) == ["user_id", "ts"]


@pytest.mark.usefixtures("empty_db")
def test_validation_layout_has_the_provider_and_reuses_the_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    real_create_layout = application.create_layout

    def counting(df):
        calls.append(1)
        return real_create_layout(df)

    monkeypatch.setattr(application, "create_layout", counting)
    app = application.create_app()

    assert len(calls) == 1
    validation = app.validation_layout
    assert validation.id == "mantine-provider"
    # Ids only the Trends sections have, which is why the validation layout exists.
    assert _find(validation, "theme-store") is not None
    assert _find(validation, "tab-2-chart-selector") is not None


@pytest.mark.usefixtures("empty_db")
def test_no_server_callback_takes_theme_store_as_input() -> None:
    app = application.create_app()
    theme_ids = ("theme-store", "theme-toggle")
    theme_callbacks = [
        cb for cb in app.callback_map.values() if any(i["id"] in theme_ids for i in cb["inputs"])
    ]
    # Clientside callbacks appear in callback_map without a Python function.
    assert all("callback" not in cb for cb in theme_callbacks), [
        cb["inputs"] for cb in theme_callbacks if "callback" in cb
    ]
    # ...and the theme callback itself is registered.
    assert any("mantine-provider.forceColorScheme" in key for key in app.callback_map)


@pytest.mark.usefixtures("empty_db")
def test_database_unavailable_is_a_503_with_the_explanation() -> None:
    app = application.create_app()

    @app.server.route("/_test_db_unavailable")
    def _boom():
        raise conn.DatabaseUnavailableError("locked; try again")

    response = app.server.test_client().get("/_test_db_unavailable")
    assert response.status_code == 503
    assert response.get_data(as_text=True) == "locked; try again"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, False), ("", False), ("0", False), ("false", False), ("1", True), ("True", True)],
)
def test_debug_is_off_unless_dash_debug_is_set(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool
) -> None:
    if value is None:
        monkeypatch.delenv("DASH_DEBUG", raising=False)
    else:
        monkeypatch.setenv("DASH_DEBUG", value)
    assert application.debug_enabled() is expected


# --- assets ------------------------------------------------------------------


@pytest.mark.usefixtures("empty_db")
def test_highcharts_assets_are_served_once_in_dependency_order() -> None:
    app = application.create_app()
    html = app.server.test_client().get("/").get_data(as_text=True)
    scripts = ["highcharts.js", "highcharts_renderer.js", "sunburst.js", "venn.js"]
    positions = []
    for name in scripts:
        # Dash appends ?m=<mtime> to asset URLs.
        assert html.count(f"/assets/{name}?") == 1, name
        positions.append(html.index(f"/assets/{name}?"))
    assert positions == sorted(positions)
    assert "treemap.js" not in html


def test_renderer_does_not_reload_highcharts_when_it_is_present() -> None:
    source = (ASSETS / "highcharts_renderer.js").read_text()
    assert not (ASSETS / "treemap.js").exists()
    assert "treemap.js" not in source.replace("separate treemap.js", "")
    # The sunburst bundle carries the treemap series it extends.
    assert "Series/Treemap/TreemapSeries.js" in (ASSETS / "sunburst.js").read_text()
    for vendored in ("highcharts.js", "sunburst.js", "venn.js"):
        assert "sourceMappingURL" not in (ASSETS / vendored).read_text()


def test_dead_dash2_selectors_are_gone_from_the_stylesheet() -> None:
    css = (ASSETS / "styles.css").read_text()
    for dead in (".Select-", ".DateRangePickerInput", ".rc-slider-", ".global-settings-button"):
        assert dead not in css, dead
    assert ".tab-loader" in css  # the spinner layouts._data_loading renders


# --- chart functions, run under node -----------------------------------------

NODE = shutil.which("node")

TOOLTIP_SCRIPT = """
global.window = {};  // the renderer attaches its Dash namespace to window
const r = require(process.argv[2]);
const F = r.CHART_FUNCTIONS;
const evil = '<img src=x onerror=alert(1)> & "q"';
const out = {
  names: Object.keys(F).sort(),
  track: F.topTrackTooltip.call({point: {y: 12, custom: {track: evil, artist: 'A<b>'}}}),
  artist: F.topArtistTooltip.call({point: {y: 7, custom: {artist: evil, unique: 3}}}),
  album: F.topAlbumTooltip.call(
    {point: {y: 4.26, custom: {album: evil, artist: '<3', mqpc: 2}}}),
  venn: F.vennTooltip.call({point: {name: evil, value: 5, sets: ['a', 'b']}}),
  vennSets: F.vennTooltip.call({point: {sets: ['<a>', 'b'], value: 2}}),
  asPointFormatter: F.topTrackTooltip.call({y: 1, options: {custom: {track: 'T', artist: 'A'}}}),
  empty: [F.topTrackTooltip.call({}), F.topArtistTooltip.call({point: {}}),
          F.topAlbumTooltip.call(undefined), F.vennTooltip.call({point: {}})],
  resolved: typeof r.resolveChartFunctions(
    {tooltip: {formatter: {__chartFn: 'vennTooltip'}}}).tooltip.formatter,
  unknown: r.resolveChartFunctions({f: {__chartFn: 'nope'}}).f === undefined,
};
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_tooltip_formatters_escape_and_survive_missing_fields(tmp_path: Path) -> None:
    script = tmp_path / "tooltips.js"
    script.write_text(TOOLTIP_SCRIPT)
    # The renderer logs the unknown-function case to stderr; only stdout is JSON.
    result = subprocess.run(
        [NODE, str(script), str(ASSETS / "highcharts_renderer.js")],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    out = json.loads(result.stdout)

    assert {"topTrackTooltip", "topArtistTooltip", "topAlbumTooltip", "vennTooltip"} <= set(
        out["names"]
    )
    escaped = "&lt;img src=x onerror=alert(1)&gt; &amp; &quot;q&quot;"
    assert out["track"] == f"Track: {escaped}<br/>Artist: A&lt;b&gt;<br/>Plays: 12"
    assert out["artist"] == f"Artist: {escaped}<br/>Unique Tracks: 3<br/>Plays: 7"
    assert out["album"] == (
        f"Album: {escaped}<br/>Artist: &lt;3<br/>Album Score: 4.3<br/>MQPC: 2.0"
    )
    assert out["venn"] == f"<b>{escaped}</b>: 5"
    assert out["vennSets"] == "<b>&lt;a&gt; ∩ b</b>: 2"
    assert out["asPointFormatter"] == "Track: T<br/>Artist: A<br/>Plays: 1"
    for text in out["empty"]:
        assert "undefined" not in text and "null" not in text and "NaN" not in text
    assert out["resolved"] == "function"
    assert out["unknown"] is True
