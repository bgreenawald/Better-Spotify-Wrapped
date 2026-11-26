"""Tests for the date-range controls' edge cases (dashboard/callbacks/date_range.py).

The everyday behaviour is pinned in test_dashboard_callbacks.py; these cover
an empty database, the chip after a reset, clamping and half-picked ranges.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest
from dash import Dash
from dash.exceptions import PreventUpdate

from dashboard.callbacks import date_range

TABS = (
    ("date-range-mc", "date-range-preset", "alice"),
    ("social-date-range-mc", "social-date-range-preset", ["alice"]),
)


def _callback(app: Dash, name: str, *, output_prefix: str):
    for key, cb in app.callback_map.items():
        fn = getattr(cb.get("callback"), "__wrapped__", None)
        if fn is not None and fn.__name__ == name and key.lstrip(".").startswith(output_prefix):
            return fn
    raise LookupError(f"no callback {name} with output {output_prefix}")


def _app(df: pd.DataFrame) -> Dash:
    app = Dash(__name__)
    date_range.register(app, df)
    return app


@pytest.fixture
def app() -> Dash:
    """alice has two years of plays; bob's reach further back."""
    return _app(
        pd.DataFrame(
            {
                "ts": pd.to_datetime(
                    ["2022-06-01 08:00", "2024-06-30 23:30", "2015-01-10 12:00", "2024-03-01 09:00"]
                ),
                "user_id": ["alice", "alice", "bob", "bob"],
            }
        )
    )


@pytest.fixture
def empty_app() -> Dash:
    """What an empty `fact_plays` gives the layout: no rows at all."""
    return _app(
        pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns]"), "user_id": pd.Series(dtype=str)})
    )


def test_as_date_tolerates_missing_timestamps() -> None:
    assert date_range._as_date(pd.NaT) is None
    assert date_range._as_date(None) is None
    assert date_range._as_date(pd.Timestamp("2024-05-06 17:30")) == datetime(2024, 5, 6)


@pytest.mark.parametrize(("range_id", "_preset_id", "selection"), TABS)
def test_an_empty_database_changes_nothing(
    empty_app: Dash, range_id: str, _preset_id: str, selection
) -> None:
    """`min()` of no rows is NaT, which used to raise TypeError in `_as_date`."""
    reset = _callback(empty_app, "reset_date_range", output_prefix=range_id)
    apply = _callback(empty_app, "apply_date_preset", output_prefix=range_id)
    with pytest.raises(PreventUpdate):
        reset(1, selection)
    for preset in ("60d", "ytd", "2y", "5y", "all"):
        with pytest.raises(PreventUpdate):
            apply(preset, selection)


def test_unreadable_timestamps_are_skipped() -> None:
    app = _app(pd.DataFrame({"ts": ["2024-01-05", None], "user_id": ["alice", "alice"]}))
    reset = _callback(app, "reset_date_range", output_prefix="date-range-mc")
    assert reset(1, "alice")[0] == [datetime(2024, 1, 5), datetime(2024, 1, 5)]


@pytest.mark.parametrize(("_range_id", "preset_id", "_selection"), TABS)
def test_reset_moves_the_chip_to_all(app: Dash, _range_id: str, preset_id: str, _selection) -> None:
    """Reset selects the full range, so the previous preset's chip must not stay lit."""
    mark = _callback(app, "mark_preset_on_reset", output_prefix=preset_id)
    assert mark(1) == "all"
    with pytest.raises(PreventUpdate):
        mark(0)
    with pytest.raises(PreventUpdate):
        mark(None)


@pytest.mark.parametrize(("range_id", "_preset_id", "selection"), TABS)
def test_reset_and_all_agree(app: Dash, range_id: str, _preset_id: str, selection) -> None:
    """The chip says "All" after a reset only if the two give the same range."""
    reset = _callback(app, "reset_date_range", output_prefix=range_id)
    apply = _callback(app, "apply_date_preset", output_prefix=range_id)
    assert reset(1, selection)[0] == apply("all", selection)[0]


def test_presets_do_not_start_before_the_data(app: Dash) -> None:
    apply = _callback(app, "apply_date_preset", output_prefix="date-range-mc")
    first, last = datetime(2022, 6, 1), datetime(2024, 6, 30)
    # Five years back from mid-2024 is 2019; alice's plays start in 2022.
    assert apply("5y", "alice") == ([first, last], "preset")
    # Presets that fit inside the data are untouched.
    assert apply("2y", "alice") == ([datetime(2022, 6, 30), last], "preset")
    assert apply("ytd", "alice") == ([datetime(2024, 1, 1), last], "preset")
    # bob's history is long enough for the full five years.
    assert apply("5y", "bob")[0] == [datetime(2019, 3, 1), datetime(2024, 3, 1)]


def test_social_presets_clamp_to_the_selected_users(app: Dash) -> None:
    apply = _callback(app, "apply_date_preset", output_prefix="social-date-range-mc")
    assert apply("5y", ["alice"])[0][0] == datetime(2022, 6, 1)
    assert apply("5y", ["alice", "bob"])[0][0] == datetime(2019, 6, 30)


@pytest.mark.parametrize(
    "value",
    [["2024-01-01", None], [None, "2024-02-01"], [None, None], ["2024-01-01"], [], None],
)
def test_a_half_picked_range_is_incomplete(app: Dash, value) -> None:
    """Mid-selection the picker reports `[start, None]`; that is not a manual change yet."""
    assert not date_range.is_complete_range(value)
    on_change = _callback(app, "set_preset_on_date_change", output_prefix="date-range-preset")
    with pytest.raises(PreventUpdate):
        on_change(value, None)


def test_a_full_range_is_complete() -> None:
    assert date_range.is_complete_range(["2024-01-01", "2024-02-01"])
    assert date_range.is_complete_range((datetime(2024, 1, 1), datetime(2024, 2, 1)))
