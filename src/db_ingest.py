"""Database ingestion utilities for loading Spotify listening history.

This module provides a function to load listening history JSON records into the
normalized schema defined in DDL.sql, specifically inserting into `fact_plays`
and ensuring minimal supporting rows exist in `dim_users` and `dim_tracks`.

Assumptions/Notes:
- Tables are created ahead of time by applying `DDL.sql` to the DuckDB DB.
- We only ingest music track plays (skip podcast episodes).
- `track_id` uses the Spotify Track ID directly (PK), not a derived UUID.
- Minimal `dim_tracks` attributes are populated from the history export; fields
  like `album_id`, `duration_ms` of the track, and `explicit` may be unknown.
"""

from __future__ import annotations

import datetime as dt
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

# Local import kept optional to avoid hard dependency; function accepts either
# a directory path of JSON exports or a prebuilt DataFrame of records.
try:
    from src.io import load_spotify_history  # type: ignore
except Exception:  # pragma: no cover - defensive import
    load_spotify_history = None  # type: ignore


@dataclass
class IngestResult:
    """Counts from one ingest run.

    Attributes:
        inserted_plays: Plays written to `fact_plays`.
        deduped_plays: Rows already present, skipped by the anti-join.
        inserted_tracks: New rows written to `dim_tracks`.
        existing_tracks: Tracks already known.
        skipped_rows: Export rows dropped before insert because they had an
            unparseable timestamp or no usable Spotify track URI. Reported so a
            silently lossy export is visible rather than just a lower total.
        skipped_episodes: Podcast rows, which this table does not model.
    """

    inserted_plays: int
    deduped_plays: int
    inserted_tracks: int
    existing_tracks: int
    skipped_rows: int = 0
    skipped_episodes: int = 0


def _extract_spotify_track_id(uri: str | None) -> str | None:
    """Extract a Spotify track ID from a URI or URL.

    Args:
        uri: A `spotify:track:ID` URI, an open.spotify.com track URL, or a
            missing value. Non-strings (including NaN, which is truthy and
            used to raise AttributeError here) return None.

    Returns:
        The track ID, or None if it cannot be parsed.
    """
    # NaN is truthy, so `if not uri` let it through to .startswith().
    if not isinstance(uri, str) or not uri:
        return None
    # Accept both `spotify:track:ID` and `https://open.spotify.com/track/ID` forms
    if uri.startswith("spotify:track:"):
        return uri.split(":")[-1]
    if "open.spotify.com/track/" in uri:
        # Strip query params if present
        part = uri.split("open.spotify.com/track/")[-1]
        return part.split("?")[0]
    return None


def _to_timestamp(ts: object) -> str | None:
    """Normalize input timestamp to ISO 8601 string without timezone.

    Args:
        ts: Input timestamp as object (could be pd.Timestamp, str, dt.datetime, or None).

    Returns:
        ISO 8601 string without timezone, or None if invalid.
    """
    # pd.NaT subclasses datetime.datetime but is not a pd.Timestamp, so it used
    # to reach the datetime branch and come back as the *string* "NaT". That
    # passed the caller's .notna() guard, reached the timestamp insert, and
    # failed the single ingest transaction -- rolling back every good row with
    # an unhelpful message.
    if ts is None or (not isinstance(ts, str) and pd.isna(ts)):
        return None
    if isinstance(ts, pd.Timestamp):
        t = ts
        # If timezone-aware (either tzinfo or pandas tz), convert to UTC then drop tz
        if getattr(t, "tzinfo", None) is not None or getattr(t, "tz", None) is not None:
            t = t.tz_convert("UTC").tz_localize(None)
        return t.to_pydatetime().isoformat(sep=" ", timespec="seconds")
    if isinstance(ts, str):
        try:
            # Parse as UTC, then drop tz to get a naive datetime
            parsed = pd.to_datetime(ts, errors="coerce", utc=True)
            if pd.isna(parsed):
                return None
            return parsed.tz_localize(None).to_pydatetime().isoformat(sep=" ", timespec="seconds")
        except Exception:
            return None
    if isinstance(ts, dt.datetime):
        d = ts
        if d.tzinfo is not None:
            d = d.astimezone(dt.timezone.utc).replace(tzinfo=None)
        return d.isoformat(sep=" ", timespec="seconds")
    return None


def _ensure_user(conn: duckdb.DuckDBPyConnection, user_id: str) -> None:
    exists = conn.execute(
        "SELECT 1 FROM dim_users WHERE user_id = ? LIMIT 1",
        [user_id],
    ).fetchall()
    if not exists:
        conn.execute(
            "INSERT INTO dim_users (user_id) VALUES (?)",
            [user_id],
        )


def load_history_into_fact_plays(
    *,
    db_path: str | Path,
    user_id: str,
    history_dir: str | Path | None = None,
    history_df: pd.DataFrame | None = None,
) -> IngestResult:
    """Load listening history into `fact_plays` and supporting dims.

    Provide either `history_dir` (a directory with Spotify JSON export files)
    or `history_df` (a preloaded DataFrame). Podcast plays (episode rows) are
    skipped; only music tracks with a Spotify track URI are ingested.

    Args:
        db_path: PathLike to the database file (e.g., `data/db/music.db`).
        user_id: Non-empty application-level user identifier (UUID string).
        history_dir: Directory containing `*.json` history files.
        history_df: Preloaded DataFrame containing listening history records.

    Returns:
        IngestResult: Counts of inserted vs deduped records.
    """

    # Runtime validations
    if (history_dir is None) == (history_df is None):
        raise ValueError("Exactly one of history_dir or history_df must be provided")

    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")

    if history_df is not None:
        required_columns = {"spotify_track_uri", "ts"}
        if not required_columns.issubset(history_df.columns):
            missing = required_columns - set(history_df.columns)
            raise ValueError(
                f"history_df is missing required columns: {', '.join(sorted(missing))}"
            )
    else:
        # history_dir provided, validate it exists and is a directory
        history_path = Path(history_dir) if not isinstance(history_dir, Path) else history_dir
        if not history_path.exists():
            raise ValueError(f"history_dir path '{history_path}' does not exist")
        if not history_path.is_dir():
            raise ValueError(f"history_dir path '{history_path}' is not a directory")

    if history_df is None:
        history_df = load_spotify_history(str(history_dir))  # type: ignore[arg-type]

    # Normalize and filter rows
    df = history_df.copy()

    # Defensive check for required columns
    required_cols = {"ts", "spotify_track_uri"}
    missing = sorted(c for c in required_cols if c not in df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}. Got: {sorted(df.columns)}")

    # Deduplicate
    df = df.drop_duplicates(subset=["spotify_track_uri", "ts"], keep="first")

    # Ensure timestamp is string ISO
    df["played_at_iso"] = df["ts"].apply(_to_timestamp)

    # Extract Spotify track IDs
    df["spotify_track_id_only"] = df["spotify_track_uri"].apply(_extract_spotify_track_id)
    # Filter to track plays only
    mask_tracks = df["spotify_track_id_only"].notna() & df["played_at_iso"].notna()
    if "spotify_episode_uri" in df.columns:
        mask_tracks &= df["spotify_episode_uri"].isna()
    if "episode_name" in df.columns:
        mask_tracks &= df["episode_name"].isna()

    # Count what is being dropped and why, so a lossy export is reportable.
    unusable = int((~(df["spotify_track_id_only"].notna() & df["played_at_iso"].notna())).sum())
    episode_mask = pd.Series(False, index=df.index)
    if "spotify_episode_uri" in df.columns:
        episode_mask |= df["spotify_episode_uri"].notna()
    if "episode_name" in df.columns:
        episode_mask |= df["episode_name"].notna()
    skipped_episodes = int(episode_mask.sum())
    # A row with no track id that is also an episode is counted as an episode.
    skipped_rows = max(0, unusable - int((episode_mask & ~mask_tracks).sum()))
    if skipped_rows:
        logging.warning(
            "Dropping %d export row(s) with an unparseable timestamp or no track URI",
            skipped_rows,
        )
    if skipped_episodes:
        logging.info("Skipping %d podcast episode row(s)", skipped_episodes)

    df_tracks = df.loc[mask_tracks].copy()
    # Remove within-batch dups after normalization
    df_tracks = df_tracks.drop_duplicates(
        subset=["spotify_track_id_only", "played_at_iso"],
        keep="first",
    )
    # Prepare bulk frames
    # Tracks to consider
    tracks_cols = ["spotify_track_id_only"]
    if "master_metadata_track_name" in df_tracks.columns:
        tracks_cols.append("master_metadata_track_name")
    tracks_df = (
        df_tracks[tracks_cols]
        .dropna(subset=["spotify_track_id_only"])
        .drop_duplicates(subset=["spotify_track_id_only"])
        .rename(columns={"master_metadata_track_name": "track_name"})
        .reset_index(drop=True)
    )
    if "track_name" not in tracks_df.columns:
        tracks_df["track_name"] = None
    # Derive track_id (Spotify ID) and safe track_name
    if not tracks_df.empty:
        tracks_df["track_id"] = tracks_df["spotify_track_id_only"]
        tracks_df["track_name"] = tracks_df.apply(
            lambda r: r["track_name"]
            if (pd.notna(r["track_name"]) and str(r["track_name"]).strip())
            else f"spotify:{r['spotify_track_id_only']}",
            axis=1,
        )

    # Plays to consider
    def _clean_ms(v: object) -> int | None:
        if v is None:
            return None
        if isinstance(v, float) and pd.isna(v):
            return None
        try:
            return int(v)  # type: ignore[arg-type]
        except Exception:
            return None

    plays_df = pd.DataFrame()
    if not df_tracks.empty:
        plays_df = pd.DataFrame(
            {
                "play_id": [str(uuid.uuid4()) for _ in range(len(df_tracks))],
                "user_id": user_id,
                "track_id": df_tracks["spotify_track_id_only"],
                "played_at": df_tracks["played_at_iso"],
                "device_type": df_tracks.get("platform"),
                "duration_ms": df_tracks["ms_played"].apply(_clean_ms)
                if "ms_played" in df_tracks.columns
                else None,
                "conn_country": df_tracks.get("conn_country"),
                "ip_addr": df_tracks.get("ip_addr"),
                "reason_start": df_tracks.get("reason_start"),
                "reason_end": df_tracks.get("reason_end"),
                "shuffle": df_tracks.get("shuffle"),
                "skipped": df_tracks.get("skipped"),
                "offline": df_tracks.get("offline"),
                "offline_timestamp": df_tracks.get("offline_timestamp").apply(_to_timestamp)
                if "offline_timestamp" in df_tracks.columns
                else None,
                "incognito_mode": df_tracks.get("incognito_mode"),
            }
        )

    # Connect to DuckDB
    db_path = str(db_path)
    conn = duckdb.connect(db_path)
    try:
        conn.execute("BEGIN TRANSACTION;")
        # Ensure user exists
        _ensure_user(conn, user_id=user_id)

        inserted_tracks = 0
        existing_tracks = 0
        inserted_plays = 0
        deduped_plays = 0

        # Bulk upsert tracks using anti-join
        if not tracks_df.empty:
            conn.register("to_tracks", tracks_df[["track_id", "track_name"]])
            inserted_tracks = conn.execute(
                """
                SELECT COUNT(*) FROM to_tracks t
                ANTI JOIN dim_tracks d ON d.track_id = t.track_id
                """
            ).fetchall()[0][0]
            existing_tracks = int(len(tracks_df) - inserted_tracks)
            conn.execute(
                """
                INSERT INTO dim_tracks (track_id, track_name, album_id, duration_ms, explicit)
                SELECT t.track_id, t.track_name, NULL, NULL, NULL
                FROM to_tracks t
                ANTI JOIN dim_tracks d ON d.track_id = t.track_id
                """
            )

        # Bulk insert plays using anti-join on dedupe key
        if not plays_df.empty:
            conn.register("df_plays", plays_df)
            inserted_plays = conn.execute(
                """
                SELECT COUNT(*)
                FROM df_plays p
                ANTI JOIN fact_plays f
                  ON f.user_id = p.user_id AND f.track_id = p.track_id AND f.played_at = p.played_at
                """
            ).fetchall()[0][0]
            deduped_plays = int(len(plays_df) - inserted_plays)

            conn.execute(
                """
                INSERT INTO fact_plays (
                    play_id,
                    user_id,
                    track_id,
                    played_at,
                    context_type,
                    context_id,
                    device_type,
                    duration_ms,
                    conn_country,
                    ip_addr,
                    reason_start,
                    reason_end,
                    shuffle,
                    skipped,
                    offline,
                    offline_timestamp,
                    incognito_mode
                )
                SELECT
                    p.play_id,
                    p.user_id,
                    p.track_id,
                    p.played_at,
                    NULL,
                    NULL,
                    p.device_type,
                    p.duration_ms,
                    p.conn_country,
                    p.ip_addr,
                    p.reason_start,
                    p.reason_end,
                    p.shuffle,
                    p.skipped,
                    p.offline,
                    p.offline_timestamp,
                    p.incognito_mode
                FROM df_plays p
                ANTI JOIN fact_plays f
                  ON f.user_id = p.user_id AND f.track_id = p.track_id AND f.played_at = p.played_at
                """
            )
    except Exception:
        conn.rollback()
        raise
    else:
        conn.commit()
        return IngestResult(
            inserted_plays=inserted_plays,
            deduped_plays=deduped_plays,
            inserted_tracks=inserted_tracks,
            existing_tracks=existing_tracks,
            skipped_rows=skipped_rows,
            skipped_episodes=skipped_episodes,
        )
    finally:
        conn.close()


__all__ = [
    "IngestResult",
    "load_history_into_fact_plays",
]
