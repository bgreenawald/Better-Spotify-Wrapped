import pandas as pd
from dash import html

from src.metrics.utils import artist_key_series, recording_key_series

MS_PER_HOUR: int = 1000 * 60 * 60


def format_stat(value: int | float) -> str:
    """Format a numeric statistic for display.

    Args:
        value (int or float): Numeric value to format.

    Returns:
        str: Number formatted with comma separators and one decimal
            place for floats.
    """
    if isinstance(value, float):
        # Format floats with one decimal and comma separators.
        return f"{value:,.1f}"
    # Format integers with comma separators.
    return f"{value:,}"


# What each Wrapped statistic means, shown as a tooltip on its row. The two
# averages in particular answer different questions and need saying apart.
STAT_HELP: dict[str, str] = {
    "Total Listening Time": "Time actually played, summed over every counted play.",
    "Unique Tracks": "Distinct recordings played (one song across its releases counts once).",
    "Unique Artists": "Distinct primary artists played.",
    "Average per Day": "Listening time divided by every calendar day in the range.",
    "Average per Day Listened": "Listening time divided by the days with at least one play.",
    "Days Listened": "Days with at least one play, out of the days in the range.",
    "Most Active Day": "The day with the most listening time.",
}


def summarize_listening(filtered_df: pd.DataFrame) -> dict[str, str]:
    """Preformatted Wrapped statistics for a set of plays.

    Args:
        filtered_df: Plays from `get_filtered_plays`, with `ms_played`, `ts`,
            `master_metadata_track_name` and `master_metadata_album_artist_name`.

    Returns:
        Statistic name -> display value, in display order.
    """
    total_hours = filtered_df["ms_played"].sum() / MS_PER_HOUR
    # Two denominators, each labelled, because they answer different
    # questions and used to be conflated: the Trends tab divided by calendar
    # days while this divided by days with any listening, so two "average per
    # day" figures on one dashboard disagreed.
    dates = filtered_df["ts"].dt.date
    active_days = dates.nunique()
    span_days = (dates.max() - dates.min()).days + 1 if active_days else 0
    avg_per_calendar_day = total_hours / span_days if span_days > 0 else 0.0
    avg_per_active_day = total_hours / active_days if active_days > 0 else 0.0
    daily_ms = filtered_df.groupby(dates)["ms_played"].sum()
    most_active_day = daily_ms.idxmax().strftime("%Y-%m-%d") if not daily_ms.empty else "—"
    return {
        "Total Listening Time": f"{format_stat(total_hours)} hours",
        # Counted by identity, as the rankings below them are: distinct
        # recordings and distinct artist ids, not distinct display names.
        "Unique Tracks": format_stat(int(recording_key_series(filtered_df).nunique())),
        "Unique Artists": format_stat(int(artist_key_series(filtered_df).nunique())),
        "Average per Day": f"{format_stat(avg_per_calendar_day)} hours",
        "Average per Day Listened": f"{format_stat(avg_per_active_day)} hours",
        "Days Listened": f"{format_stat(active_days)} of {format_stat(span_days)}",
        "Most Active Day": most_active_day,
    }


def create_stats_table(stats: dict[str, str]) -> html.Table:
    """Render `summarize_listening` output as a two-column table.

    Each metric's cell carries its `STAT_HELP` text as a tooltip.

    Args:
        stats: Statistic name -> display value.

    Returns:
        The table.
    """
    return html.Table(
        [
            html.Thead(html.Tr([html.Th("Metric"), html.Th("Value")])),
            html.Tbody(
                [
                    html.Tr(
                        [
                            html.Td(
                                html.Abbr(metric, title=STAT_HELP[metric])
                                if metric in STAT_HELP
                                else metric
                            ),
                            html.Td(value),
                        ]
                    )
                    for metric, value in stats.items()
                ]
            ),
        ],
        className="stats-table",
    )
