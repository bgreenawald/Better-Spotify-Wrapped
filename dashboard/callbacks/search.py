"""Server-side search for the dashboard's dropdowns.

The filter dropdowns cover tens of thousands of artists, albums and tracks.
Shipping every option to the browser made the initial payload enormous, so each
dropdown instead queries as the user types.

All seven dropdowns behaved identically apart from their query -- same
three-character minimum, same "keep the current selection visible" step, same
guard on a missing user. Only the query is written out per dropdown now.
"""

from __future__ import annotations

from collections.abc import Callable

from dash import Dash, Input, Output, State
from dash.exceptions import PreventUpdate

from dashboard.conn import db_cursor

# Searching on one or two characters matches most of the library, which is both
# slow and useless as a narrowing step.
MIN_SEARCH_CHARS = 3

# A common fragment ("the") matches thousands of names; nobody scrolls that
# far, they type another letter.
MAX_RESULTS = 100

# A fetcher takes an open connection, the users whose plays to search (None
# for everybody's) and the search text, and returns Dash dropdown options.
Fetcher = Callable[[object, "list[str] | None", str], list[dict]]

_LIKE_ESCAPES = str.maketrans({"\\": "\\\\", "%": "\\%", "_": "\\_"})
_CONTAINS = "ILIKE ? ESCAPE '\\'"


def like_pattern(search: str) -> str:
    """A "contains" pattern for `_CONTAINS` that matches `search` literally.

    `%` and `_` are wildcards to LIKE, so searching for "100%" would otherwise
    match every name containing "100".
    """
    return f"%{search.translate(_LIKE_ESCAPES)}%"


def _merge_selected(options: list[dict], selected: list[str] | str | None) -> list[dict]:
    """Ensure selected values remain visible in options."""
    if not selected:
        return options
    if isinstance(selected, str):
        selected = [selected]
    existing = {o.get("value") for o in options}
    merged = options[:]
    for v in selected:
        if v not in existing and v is not None:
            merged.append({"label": v, "value": v})
    return merged


def search_scope(user_id, tab=None, social_users=None) -> tuple[bool, list[str] | None]:
    """Whose plays a global-filter search should cover.

    On the Social tab the single-user dropdown is disabled and the exclusions
    apply to the users being compared, so the search covers them (everybody
    while none is chosen) rather than whoever the disabled dropdown still holds.

    Returns:
        Whether a search can run, and the users to restrict it to (None for
        no restriction).
    """
    if tab == "social":
        return True, [str(u) for u in social_users] if social_users else None
    if not user_id:
        return False, None
    return True, [str(user_id)]


def _register_search(
    app: Dash, dropdown_id: str, fetcher: Fetcher, *, global_filter: bool = False
) -> None:
    """Register one typed-search callback for a dropdown.

    The callback also runs once on page load. These dropdowns persist their
    selection in the browser but are created with no options, and a selected
    value with no matching option is not drawn; the load-time run puts the
    persisted selection back among the options.

    Args:
        app: Dash application instance.
        dropdown_id: The dropdown whose `options` this callback fills.
        fetcher: Runs the query and shapes the options.
        global_filter: True for the exclusion dropdowns shared by every tab,
            which follow the Social tab's users while that tab is showing.
    """
    states = [State(dropdown_id, "value")]
    if global_filter:
        states += [State("main-tabs", "value"), State("social-users-dropdown", "value")]

    @app.callback(
        Output(dropdown_id, "options"),
        [
            Input(dropdown_id, "search_value"),
            Input("user-id-dropdown", "value"),
        ],
        states,
    )
    def _search(search_value, user_id, selected_values, tab=None, social_users=None):
        can_search, users = search_scope(user_id, tab, social_users)
        search = (search_value or "").strip()
        options: list[dict] = []
        if can_search and len(search) >= MIN_SEARCH_CHARS:
            with db_cursor() as con:
                options = fetcher(con, users, search)
        elif not can_search and not selected_values:
            raise PreventUpdate
        return _merge_selected(options, selected_values)


def _user_clause(users: list[str] | None) -> tuple[str, list[str]]:
    """The `ve.user_id` restriction for a search, and its parameters."""
    if not users:
        return "", []
    return f"ve.user_id IN ({', '.join('?' * len(users))}) AND ", list(users)


def _enriched_name_fetcher(column: str) -> Fetcher:
    """A fetcher listing one distinct name column from `v_plays_enriched`.

    `column` is interpolated into the SQL, so it must stay a literal chosen
    here rather than anything reaching this module from a request.
    """

    def fetch(con, users: list[str] | None, search: str) -> list[dict]:
        user_sql, params = _user_clause(users)
        sql = (
            f"SELECT DISTINCT ve.{column} AS name "
            "FROM v_plays_enriched ve "
            f"WHERE {user_sql}ve.{column} {_CONTAINS} "
            f"AND ve.{column} IS NOT NULL "
            f"ORDER BY ve.{column} "
            f"LIMIT {MAX_RESULTS}"
        )
        df_opt = con.execute(sql, [*params, like_pattern(search)]).df()
        return [{"label": n, "value": n} for n in df_opt["name"].tolist()]

    return fetch


def _fetch_genres(con, _users, search: str) -> list[dict]:
    """Canonical genres, labelled with their depth in the taxonomy.

    The query itself ignores the users: the taxonomy is shared across them.
    """
    sql = (
        "SELECT name, COALESCE(level, 0) AS level "
        "FROM dim_genres "
        f"WHERE COALESCE(active, TRUE) AND (name {_CONTAINS} OR slug {_CONTAINS}) "
        "ORDER BY level, name "
        f"LIMIT {MAX_RESULTS}"
    )
    pattern = like_pattern(search)
    df_opt = con.execute(sql, [pattern, pattern]).df()
    if df_opt.empty:
        return []
    names = df_opt["name"].astype(str).tolist()
    levels = df_opt["level"].astype(int).tolist()
    # Show level in the label; keep raw name as the value
    return [{"label": f"{n} (L{lvl})", "value": n} for n, lvl in zip(names, levels, strict=False)]


def _fetch_track_with_artist(con, users: list[str] | None, search: str) -> list[dict]:
    """Tracks as "Title - Artist", which is what the Trends dropdown keys on."""
    user_sql, params = _user_clause(users)
    sql = (
        "SELECT DISTINCT (ve.track_name || ' - ' || ve.artist_name) AS track_artist "
        "FROM v_plays_enriched ve "
        f"WHERE {user_sql}(ve.track_name {_CONTAINS} OR ve.artist_name {_CONTAINS}) "
        "AND ve.track_name IS NOT NULL AND ve.artist_name IS NOT NULL "
        "ORDER BY track_artist "
        f"LIMIT {MAX_RESULTS}"
    )
    pattern = like_pattern(search)
    df_opt = con.execute(sql, [*params, pattern, pattern]).df()
    return [{"label": v, "value": v} for v in df_opt["track_artist"].tolist()]


def register(app: Dash) -> None:
    """Register every dropdown search callback."""
    for dropdown_id, fetcher in (
        ("excluded-artists-filter-dropdown", _enriched_name_fetcher("artist_name")),
        ("excluded-albums-filter-dropdown", _enriched_name_fetcher("album_name")),
        ("excluded-tracks-filter-dropdown", _enriched_name_fetcher("track_name")),
        ("excluded-genres-filter-dropdown", _fetch_genres),
    ):
        _register_search(app, dropdown_id, fetcher, global_filter=True)
    _register_search(app, "artist-filter-dropdown", _enriched_name_fetcher("artist_name"))
    _register_search(app, "track-filter-dropdown", _fetch_track_with_artist)
