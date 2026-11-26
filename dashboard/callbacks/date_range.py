"""Date-range controls: the reset button, the preset chips and their feedback.

The Wrapped/Trends tabs and the Social tab each carry a full set of these, with
their own component ids and their own idea of "the selected users" -- one
dropdown value against a list of them. The two sets had drifted into six
near-identical callbacks; they are now one machine registered twice.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import dash
import pandas as pd
from dash import Dash, Input, Output, State
from dash.exceptions import PreventUpdate

# Preset chip -> how far back from the end of the data it reaches. "ytd" and
# "all" are anchored rather than relative, so they are handled separately.
# Years are calendar offsets, not 365-day multiples: "Last 2y" from
# 2024-03-01 must start on 2022-03-01, and 2 * 365 days lands a day late
# whenever the span crosses a 29 February.
_RELATIVE_PRESETS = {
    "60d": pd.DateOffset(days=60),
    "2y": pd.DateOffset(years=2),
    "5y": pd.DateOffset(years=5),
}

# A selector narrows the full frame to the rows the control should span.
Selector = Callable[[pd.DataFrame, object], pd.DataFrame]


def _as_date(ts) -> datetime | None:
    """Drop the time of day; these controls pick whole days.

    A missing timestamp (`NaT`, as the min/max of no rows) gives None.
    """
    if ts is None or pd.isna(ts):
        return None
    return datetime(ts.year, ts.month, ts.day)


def is_complete_range(value) -> bool:
    """Whether the picker holds both ends of a range.

    Mid-selection it reports `[start, None]`; acting on that queries a range
    nobody asked for, so callbacks reading the picker should wait.
    """
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(value)


def _bounds(df: pd.DataFrame, selector: Selector, selection) -> tuple[datetime, datetime]:
    """The first and last day present for the current selection.

    Falls back to the whole frame when the selection matches nothing, so the
    picker still lands on a usable range instead of raising.

    Raises:
        PreventUpdate: There are no plays at all (an empty database), so there
            is no range to move the picker to.
    """
    subset = selector(df, selection)
    if subset.empty:
        subset = df
    ts = pd.to_datetime(subset["ts"], errors="coerce")
    start, end = _as_date(ts.min()), _as_date(ts.max())
    if start is None or end is None:
        raise PreventUpdate
    return start, end


def _single_user(df: pd.DataFrame, user_id) -> pd.DataFrame:
    """Rows for the one user the global dropdown has selected."""
    if not user_id:
        return df
    return df[df.get("user_id") == user_id]


def _many_users(df: pd.DataFrame, users_selected) -> pd.DataFrame:
    """Rows for the several users the Social tab has selected."""
    if not users_selected:
        return df
    return df[df.get("user_id").isin(users_selected)]


def _register_controls(
    app: Dash,
    df: pd.DataFrame,
    *,
    range_id: str,
    source_id: str,
    preset_id: str,
    reset_id: str,
    selection_id: str,
    selector: Selector,
) -> None:
    """Register one tab's reset / preset / manual-change callbacks.

    Args:
        app: Dash application instance.
        df: Frame holding the `ts` and `user_id` columns the bounds come from.
        range_id: The Mantine date-range picker.
        source_id: Store recording what caused the last change, so a
            programmatic change is not mistaken for the user typing a date.
        preset_id: The preset chip group.
        reset_id: The "reset to full range" button.
        selection_id: The user selector this tab reads.
        selector: Narrows `df` to that selection.
    """

    @app.callback(
        Output(range_id, "value", allow_duplicate=True),
        Output(source_id, "data", allow_duplicate=True),
        Input(reset_id, "n_clicks"),
        State(selection_id, "value"),
        prevent_initial_call=True,
    )
    def reset_date_range(n_clicks: int, selection):
        """Reset the date picker to span the full range of the data."""
        if not n_clicks:
            raise PreventUpdate
        start, end = _bounds(df, selector, selection)
        return [start, end], "reset"

    @app.callback(
        Output(preset_id, "value", allow_duplicate=True),
        Input(reset_id, "n_clicks"),
        prevent_initial_call=True,
    )
    def mark_preset_on_reset(n_clicks: int):
        """Move the chip to "All", which is the range a reset selects.

        Otherwise the chip of whatever preset came before stayed highlighted
        over a range it no longer described.
        """
        if not n_clicks:
            raise PreventUpdate
        return "all"

    @app.callback(
        Output(range_id, "value", allow_duplicate=True),
        Output(source_id, "data", allow_duplicate=True),
        Input(preset_id, "value"),
        State(selection_id, "value"),
        prevent_initial_call=True,
    )
    def apply_date_preset(preset: str, selection):
        """Translate a preset chip into an explicit date range."""
        if not preset or preset == "custom":
            raise PreventUpdate
        min_date, end = _bounds(df, selector, selection)
        if preset in _RELATIVE_PRESETS:
            start = (pd.Timestamp(end) - _RELATIVE_PRESETS[preset]).to_pydatetime()
        elif preset == "ytd":
            start = datetime(end.year, 1, 1)
        elif preset == "all":
            start = min_date
        else:
            raise PreventUpdate
        # "Last 5y" over two years of data starts where the data does; the
        # picker cannot show a date before its minimum.
        return [max(start, min_date), end], "preset"

    @app.callback(
        Output(preset_id, "value"),
        Output(source_id, "data", allow_duplicate=True),
        Input(range_id, "value"),
        State(source_id, "data"),
        prevent_initial_call=True,
    )
    def set_preset_on_date_change(value, source):
        """Mark the preset "custom", but only when the user moved the dates."""
        if not is_complete_range(value):
            raise PreventUpdate
        if source in {"preset", "reset"}:
            # Clear the source so a later manual change is still detected.
            return dash.no_update, None
        return "custom", "manual"


def register(app: Dash, df: pd.DataFrame) -> None:
    """Register the date-range controls for both tabs."""
    _register_controls(
        app,
        df,
        range_id="date-range-mc",
        source_id="date-range-source",
        preset_id="date-range-preset",
        reset_id="reset-date-range",
        selection_id="user-id-dropdown",
        selector=_single_user,
    )
    _register_controls(
        app,
        df,
        range_id="social-date-range-mc",
        source_id="social-date-range-source",
        preset_id="social-date-range-preset",
        reset_id="social-reset-date-range",
        selection_id="social-users-dropdown",
        selector=_many_users,
    )
