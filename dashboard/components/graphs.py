from dash import dcc, html
from dash.development.base_component import Component

# Dim the content rather than hide it while a spinner shows.
LOADING_OVERLAY_STYLE = {"visibility": "visible", "backgroundColor": "rgba(0,0,0,0.15)"}


def chart_loading(options_id: str, container_id: str, min_height: int) -> Component:
    """A chart's options store and container, inside the spinner that covers them.

    `dcc.Loading` shows only while one of its *descendants* is being updated
    by a server callback. The container is filled by a clientside callback,
    which never counts, so the store the server writes has to sit inside the
    loader too; outside it, the spinner never appeared.

    Args:
        options_id: Id of the `dcc.Store` holding the Highcharts options.
        container_id: Id of the div the chart is drawn into.
        min_height: Height in pixels to reserve before the chart exists.

    Returns:
        The loader.
    """
    return dcc.Loading(
        children=[
            dcc.Store(id=options_id),
            html.Div(
                id=container_id,
                children=html.Div(id=f"{container_id}-root"),
                style={"minHeight": f"{min_height}px"},
            ),
        ],
        # Building options from data already in the browser takes a few
        # milliseconds; do not flash a spinner for that.
        delay_show=150,
        overlay_style=LOADING_OVERLAY_STYLE,
        type="default",
    )


def create_top_tracks_graph() -> Component:
    """Create the card for 'Most Played Tracks' (Highcharts, drawn clientside)."""
    return html.Div(
        className="graph-card card",
        children=[
            html.H3("Most Played Tracks", className="card-title"),
            chart_loading("top-tracks-options", "top-tracks-container", 440),
        ],
    )


def create_top_artists_graph() -> Component:
    """Create the card for Top Artists (Highcharts)."""
    return html.Div(
        className="graph-card card",
        children=[
            html.H3("Top Artists", className="card-title"),
            chart_loading("top-artists-options", "top-artists-container", 440),
        ],
    )


def create_top_genres_graph() -> Component:
    """Create the card for the Top Genres sunburst (Highcharts).

    Inner ring: parent genres (level 0). Outer ring: level 1 sub-genres; one
    mapped to several parents appears under each.
    """
    return html.Div(
        className="graph-card card",
        children=[
            html.H3("Top Genres", className="card-title"),
            chart_loading("top-genres-options", "top-genres-container", 450),
        ],
    )


def create_top_albums_graph() -> Component:
    """Create the card for Top Albums (Highcharts) with expandable track details."""
    return html.Div(
        className="graph-card card",
        children=[
            html.H3("Top Albums", className="card-title"),
            chart_loading("top-albums-options", "top-albums-container", 440),
            html.Div(
                id="album-track-details",
                style={"marginTop": "20px", "display": "none"},
                children=[
                    html.H4(id="album-track-details-title", style={"marginBottom": "10px"}),
                    html.Div(id="album-track-details-table"),
                ],
            ),
        ],
    )


def create_graphs_section_tab_one() -> Component:
    """Compose the first tab section with tracks, artists, albums, and genres."""
    return html.Div(
        children=[
            # Row 1: Tracks and Artists
            html.Div(
                children=[
                    create_top_tracks_graph(),
                    create_top_artists_graph(),
                ],
                className="graph-container",
            ),
            # Row 2: Albums and Genres
            html.Div(
                children=[
                    create_top_albums_graph(),
                    create_top_genres_graph(),
                ],
                className="graph-container",
            ),
        ]
    )
