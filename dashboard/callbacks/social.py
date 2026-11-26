"""Social tab: overlap between several users' listening.

`compute_social_data` does the shared/exclusive-region work for the selected
users and writes it to `social-data`; `render_social` turns one chosen region
into a Venn diagram and a table of what sits inside it.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations

import pandas as pd
from dash import Dash, Input, Output, State, html
from dash.exceptions import PreventUpdate

from dashboard.callbacks.helpers import chart_fn, register_highcharts_renderer
from dashboard.conn import db_cursor
from src.metrics.social import CONSIDER_LIMITS, compute_social_regions

# A Venn diagram of more than three sets cannot be drawn to scale, and the
# metrics layer only builds regions for two or three users.
MAX_USERS = 3
SELECT_USERS_MESSAGE = "Select 2–3 users to compare."
CLICK_PROMPT = "Click a region to show details"


def parse_date_range(value) -> tuple[pd.Timestamp | None, pd.Timestamp | None] | None:
    """Read the date picker's value as a (start, end) pair.

    Args:
        value: `[start, end]` as the picker sends it; either may be missing.

    Returns:
        The bounds, each None when unset or unreadable; or None when exactly
        one end is set, which is the picker mid-selection rather than a range
        anybody asked for.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None, None
    start, end = (pd.to_datetime(v, errors="coerce") if v else None for v in value)
    start = None if pd.isna(start) else start
    end = None if pd.isna(end) else end
    if (start is None) != (end is None):
        return None
    return start, end


def region_key(members: tuple[str, ...]) -> str:
    """The `regions`/`totals` key the metrics layer uses for a set of users."""
    return f"{members[0]}_only" if len(members) == 1 else "_".join(members)


def display_labels(users: list[str], user_labels: dict[str, str]) -> dict[str, str]:
    """One distinct display label per user.

    Highcharts identifies Venn sets by these strings, so two users sharing a
    display name would be drawn as a single circle; such labels get the user
    id appended.
    """
    labels = {u: str(user_labels.get(str(u)) or u) for u in users}
    seen = Counter(labels.values())
    return {u: (f"{label} ({u})" if seen[label] > 1 else label) for u, label in labels.items()}


def venn_regions(users: list[str], totals: dict, labels: dict[str, str]) -> list[dict]:
    """Every region of the diagram: one per non-empty subset of the users.

    `totals` counts each region exclusively (items shared by exactly those
    users), while Highcharts sizes a Venn set by everything inside it, so a
    point's `value` adds in every region that contains it.

    Returns:
        One dict per region with its `key`, `title`, the member `labels`, the
        `exclusive` count and the Highcharts `value`; singles first, then
        pairs, then the three-way intersection.
    """
    subsets = [c for size in range(1, len(users) + 1) for c in combinations(users, size)]
    exclusive = {s: int(totals.get(region_key(s), 0) or 0) for s in subsets}
    out = []
    for subset in subsets:
        names = [labels[u] for u in subset]
        out.append(
            {
                "key": region_key(subset),
                "title": f"{names[0]} only" if len(names) == 1 else " ∩ ".join(names),
                "labels": names,
                "exclusive": exclusive[subset],
                "value": sum(n for other, n in exclusive.items() if set(subset) <= set(other)),
            }
        )
    return out


def venn_options(regions: list[dict]) -> dict:
    """Highcharts options for the Venn diagram.

    The tooltip is the renderer's `vennTooltip`, which escapes the labels; the
    options never ask Highcharts to parse them as HTML.
    """
    points = [
        {
            "sets": r["labels"],
            "value": r["value"],
            "name": r["title"] if len(r["labels"]) > 1 else r["labels"][0],
            "name_key": r["key"],
            # Items in exactly this region, which is what the list below the
            # chart shows; `value` also counts the regions nested inside it.
            "custom": {"exclusive": r["exclusive"], "title": r["title"]},
        }
        for r in regions
    ]
    return {
        "chart": {"type": "venn", "height": 380},
        "title": {"text": None},
        "credits": {"enabled": False},
        "tooltip": {"formatter": chart_fn("vennTooltip")},
        "plotOptions": {"series": {"states": {"inactive": {"opacity": 0.25}}, "cursor": "pointer"}},
        "series": [{"type": "venn", "data": points}],
    }


def _request_key(*parts) -> str:
    """A stable signature of one computation's inputs."""
    return json.dumps(parts, sort_keys=True, default=str)


def register(app: Dash) -> None:
    """Register the Social tab's callbacks."""
    # -------------------------- Social tab callbacks --------------------------

    @app.callback(
        Output("social-data", "data"),
        Output("social-selected-region", "data"),
        [
            # The tab is an Input so that arriving on it computes for the
            # filters as they now stand; while another tab is showing, nothing
            # here touches the database.
            Input("main-tabs", "value"),
            Input("social-users-dropdown", "value"),
            Input("social-date-range-mc", "value"),
            Input("social-mode", "value"),
            Input("social-genre-hide-level0-radio", "value"),
            # Global filters respected
            Input("excluded-artists-filter-dropdown", "value"),
            Input("excluded-genres-filter-dropdown", "value"),
            Input("excluded-albums-filter-dropdown", "value"),
            Input("excluded-tracks-filter-dropdown", "value"),
            Input("exclude-december", "value"),
            Input("remove-incognito", "value"),
        ],
        State("social-data", "data"),
    )
    def compute_social_data(
        tab,
        users,
        date_range_value,
        mode,
        hide_parent_genres,
        excluded_artists,
        excluded_genres,
        excluded_albums,
        excluded_tracks,
        exclude_december,
        remove_incognito,
        previous=None,
    ):
        if tab != "social":
            raise PreventUpdate
        bounds = parse_date_range(date_range_value)
        if bounds is None:
            # Half-picked range: wait for the second click.
            raise PreventUpdate
        start, end = bounds

        selected = [str(u) for u in (users or [])]
        mode = mode or "tracks"
        key = _request_key(
            selected,
            start,
            end,
            mode,
            bool(hide_parent_genres),
            sorted(excluded_artists or []),
            sorted(excluded_genres or []),
            sorted(excluded_albums or []),
            sorted(excluded_tracks or []),
            bool(exclude_december),
            bool(remove_incognito),
        )
        if previous and previous.get("request_key") == key:
            # Coming back to the tab with nothing changed: keep what is shown,
            # including the selected region.
            raise PreventUpdate

        # Whatever region was selected described the previous comparison, so
        # every new result starts with none.
        if len(selected) < 2:
            return {"error": SELECT_USERS_MESSAGE, "users": selected, "request_key": key}, None

        compared = selected[:MAX_USERS]
        with db_cursor() as con:
            kwargs = {
                "con": con,
                "users": compared,
                "start": start,
                "end": end,
                "mode": mode,
                "exclude_december": bool(exclude_december),
                "remove_incognito": bool(remove_incognito),
                "excluded_tracks": excluded_tracks,
                "excluded_artists": excluded_artists,
                "excluded_albums": excluded_albums,
                "excluded_genres": excluded_genres,
                "limit_per_region": 10,
            }
            if mode == "genres":
                kwargs["hide_parent_genres"] = bool(hide_parent_genres)
            out = dict(compute_social_regions(**kwargs))
        out["request_key"] = key
        if len(selected) > MAX_USERS:
            labels = display_labels(compared, out.get("user_labels") or {})
            out["notice"] = (
                f"{len(selected)} users are selected, but only {MAX_USERS} can be compared at "
                f"once. Showing the first {MAX_USERS}: "
                f"{', '.join(labels[u] for u in compared)}."
            )
        return out, None

    # Show/hide Social genre parent toggle depending on mode
    @app.callback(
        Output("social-genre-hide-level0-container", "style"),
        Input("social-mode", "value"),
    )
    def toggle_social_genre_parent_visibility(mode):
        if mode == "genres":
            return {"display": "block"}
        return {"display": "none"}

    @app.callback(
        Output("social-venn-options", "data"),
        Output("social-region-lists", "children"),
        Input("social-data", "data"),
        Input("social-selected-region", "data"),
    )
    def render_social(data, selected_region):
        if not data or data.get("error"):
            msg = data.get("error") if data else SELECT_USERS_MESSAGE
            return None, html.Div(msg)

        users = [str(u) for u in data.get("users", [])]
        regions = data.get("regions", {})
        totals = data.get("totals", {})
        labels = display_labels(users, data.get("user_labels") or {})
        notice = html.Div(data["notice"], className="card-subtitle") if data.get("notice") else None

        user_counts = data.get("user_counts", {})
        silent = [labels[u] for u in users if user_counts.get(u, 0) == 0]
        if silent:
            return None, html.Div(
                [
                    notice,
                    html.Div(
                        f"No plays in range for {', '.join(silent)}; "
                        "adjust the filters or deselect them."
                    ),
                ]
            )

        venn = venn_regions(users, totals, labels)
        options = venn_options(venn)
        mode = data.get("mode", "tracks")

        def _region_block(title: str, items: list[dict], total: int | None = None):
            rows = []
            for it in items[:10]:
                ranks = it.get("ranks", {})
                detail = " | ".join(
                    f"{labels[u]}: r{ranks.get(u, '-')}, {it.get('counts', {}).get(u, 0)} plays"
                    for u in users
                    if u in ranks
                )
                ta = it.get("top_artists") if mode == "genres" else None
                tail = f" — Top: {', '.join([str(x) for x in ta[:2]])}" if ta else ""
                rows.append(
                    html.Li([html.Span(it.get("name", "")), html.Span(f" ({detail}){tail}")])
                )
            if not rows:
                rows = [html.Li("No items in this region")]
            subtitle = None
            if total is not None and total > len(items):
                subtitle = html.Div(
                    f"+ {total - len(items)} more not shown", className="card-subtitle"
                )
            return html.Div(
                [html.H5(title, className="card-title"), subtitle, html.Ul(rows)], className="card"
            )

        # A key left over from a different set of users names no region here;
        # treat it as nothing selected rather than guessing a heading for it.
        titles = {r["key"]: r["title"] for r in venn}
        if selected_region in titles:
            block = _region_block(
                titles[selected_region],
                regions.get(selected_region, []),
                totals.get(selected_region),
            )
        else:
            block = html.Div([html.Div(CLICK_PROMPT, className="card-subtitle")], className="card")

        cap = CONSIDER_LIMITS.get(mode, 10)
        caps = ", ".join(f"{name.capitalize()} {limit}" for name, limit in CONSIDER_LIMITS.items())
        note = html.Div(
            (
                "Note: region totals are exact. Ranking considers the top "
                f"{cap} items for this mode ({caps}) "
                "and the lists show up to 10. Less-specific regions exclude "
                "items already shown in a more-specific one."
            ),
            className="card-subtitle",
        )

        return options, html.Div([notice, note, html.Div([block], className="graph-container")])

    # Highcharts Social render + selection
    register_highcharts_renderer(
        app, "social-venn-container", "social-venn-options", function_name="render_venn"
    )
