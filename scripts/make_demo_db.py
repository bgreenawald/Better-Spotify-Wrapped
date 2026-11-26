"""Build a small synthetic database to try the dashboard without a Spotify export.

Every user, artist, album and track here is invented, so the result is safe to
screenshot or share. Listening is shaped to look plausible: each user favours a
few genres, plays follow a long-tailed popularity curve, and daily volume
varies by weekday and season.

Usage:
    uv run python scripts/make_demo_db.py --db data/db/demo.db
    MUSIC_DB=data/db/demo.db uv run python dashboard/application.py
"""

from __future__ import annotations

import argparse
import uuid
import zlib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# parent -> children
GENRES = {
    "Rock": ["Indie rock", "Alternative rock", "Shoegaze"],
    "Pop": ["Synth-pop", "Dance pop", "Indie pop"],
    "Electronic": ["House", "Techno", "Ambient"],
    "Hip hop": ["Trap", "Boom bap"],
    "Jazz": ["Bebop", "Jazz fusion"],
}

ADJECTIVES = [
    "Velvet",
    "Neon",
    "Paper",
    "Hollow",
    "Silver",
    "Quiet",
    "Electric",
    "Golden",
    "Midnight",
    "Glass",
]
NOUNS = [
    "Harbor",
    "Comets",
    "Lanterns",
    "Engines",
    "Foxes",
    "Satellites",
    "Orchards",
    "Rivers",
    "Static",
    "Wolves",
]
WORDS = [
    "Light",
    "Echo",
    "Summer",
    "Static",
    "Bloom",
    "Drift",
    "Signal",
    "Ember",
    "Tide",
    "Orbit",
    "Mirror",
    "Rain",
    "Glow",
    "Ghost",
    "Fever",
    "Motion",
    "Gravity",
    "Velvet",
    "Canyon",
    "Morning",
    "Neon",
    "Paper",
    "Daydream",
    "Wildfire",
    "Shadow",
    "Satellite",
]

USERS = {
    # user -> genre parents they favour, in order
    "demo.alex": ["Rock", "Electronic", "Pop"],
    "demo.sam": ["Pop", "Hip hop"],
    "demo.jordan": ["Jazz", "Electronic"],
}


def build(db_path: Path, seed: int = 7, years: int = 3) -> None:
    """Write the demo database, replacing any file already at `db_path`.

    Args:
        db_path: Where to write the database.
        seed: Seed for the random generator; the same seed gives the same data.
        years: Whole years of listening history to invent, at least 1.

    Raises:
        ValueError: If `years` is less than 1.
    """
    if years < 1:
        raise ValueError(f"years must be at least 1, got {years}")
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # The write-ahead log belongs to the old file. Left behind, DuckDB would
    # try to replay it into the new one.
    for stale in (db_path, db_path.with_name(db_path.name + ".wal")):
        stale.unlink(missing_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        con.execute((ROOT / "DDL.sql").read_text(encoding="utf-8"))
        # One transaction: a failure part-way leaves an empty schema rather
        # than a database that looks populated but is not.
        con.execute("BEGIN TRANSACTION")
        try:
            _populate(con, np.random.default_rng(seed), years)
        except Exception:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")
    finally:
        con.close()


def _populate(con: duckdb.DuckDBPyConnection, rng: np.random.Generator, years: int) -> None:
    """Fill every table of a freshly created schema."""

    # Genres: parents at level 0, children at level 1.
    genre_ids: dict[str, int] = {}
    parent_of: dict[str, str] = {}
    for parent, children in GENRES.items():
        for name, level in [(parent, 0)] + [(c, 1) for c in children]:
            # The id comes from the table's sequence, as it does in
            # `load-genre-taxonomy`. Explicit ids left the sequence at 1, so
            # loading a taxonomy into the demo database hit a duplicate key.
            genre_ids[name] = con.execute(
                "INSERT INTO dim_genres (slug, name, level) VALUES (?, ?, ?) RETURNING genre_id",
                [name.lower().replace(" ", "_"), name, level],
            ).fetchall()[0][0]
            if level:
                parent_of[name] = parent
                con.execute(
                    "INSERT INTO genre_hierarchy VALUES (?, ?)",
                    [genre_ids[parent], genre_ids[name]],
                )

    # Artists, each with one child genre (plus sometimes a second).
    children = list(parent_of)
    artists = []
    names = {f"{a} {n}" for a in ADJECTIVES for n in NOUNS}
    for i, name in enumerate(sorted(names)[:: len(names) // 40][:40]):
        genres = list(rng.choice(children, size=int(rng.integers(1, 3)), replace=False))
        artists.append({"id": f"demoartist{i:02d}", "name": name, "genres": genres})
        con.execute("INSERT INTO dim_artists VALUES (?, ?)", [f"demoartist{i:02d}", name])
        for g in genres:
            con.execute(
                "INSERT INTO artist_genres VALUES (?, ?)", [f"demoartist{i:02d}", genre_ids[g]]
            )
            # The raw tag the ingest would have recorded from Spotify.
            con.execute(
                "INSERT INTO tag_evidence VALUES "
                "('artist', ?, 'spotify', ?, 'genre', 1.0, CURRENT_TIMESTAMP)",
                [f"demoartist{i:02d}", g.lower()],
            )

    # Albums of 8-12 tracks for each artist, plus a couple of singles.
    tracks = []
    for artist in artists:
        for a in range(int(rng.integers(1, 3))):
            album_id = f"{artist['id']}_al{a}"
            title = " ".join(rng.choice(WORDS, size=2, replace=False))
            year = int(rng.integers(2008, 2025))
            con.execute(
                "INSERT INTO dim_albums (album_id, album_name, release_year) VALUES (?, ?, ?)",
                [album_id, title, year],
            )
            for t in range(int(rng.integers(8, 13))):
                tracks.append((f"{album_id}_t{t}", album_id, artist["id"]))
        for s in range(2):
            tracks.append((f"{artist['id']}_single{s}", None, artist["id"]))
    for track_id, album_id, artist_id in tracks:
        title = " ".join(rng.choice(WORDS, size=int(rng.integers(1, 4)), replace=False))
        con.execute(
            "INSERT INTO dim_tracks (track_id, track_isrc, track_name, album_id, duration_ms, "
            "explicit) VALUES (?, ?, ?, ?, ?, ?)",
            [
                track_id,
                f"DEMO{zlib.crc32(track_id.encode()):010d}",
                title,
                album_id,
                int(rng.integers(150_000, 300_000)),
                bool(rng.random() < 0.1),
            ],
        )
        con.execute(
            "INSERT INTO bridge_track_artists VALUES (?, ?, 'primary')", [track_id, artist_id]
        )

    # Plays.
    track_frame = pd.DataFrame(tracks, columns=["track_id", "album_id", "artist_id"])
    artist_parent = {a["id"]: [parent_of[g] for g in a["genres"]] for a in artists}
    end = pd.Timestamp("2025-11-30")
    days = pd.date_range(end - pd.DateOffset(years=years), end, freq="D")
    durations = dict(con.execute("SELECT track_id, duration_ms FROM dim_tracks").fetchall())
    for user, favourites in USERS.items():
        con.execute("INSERT INTO dim_users (user_id, display_name) VALUES (?, ?)", [user, user])
        weight_by_parent = {p: 3.0 / (rank + 1) for rank, p in enumerate(favourites)}
        affinity = track_frame["artist_id"].map(
            lambda a, w=weight_by_parent: max(w.get(p, 0.0005) for p in artist_parent[a])
        )
        # Long-tailed popularity on top of genre affinity.
        popularity = 1.0 / np.arange(1, len(track_frame) + 1) ** 0.5
        weights = affinity.to_numpy() * rng.permutation(popularity)
        weights /= weights.sum()
        rows = []
        for day in days:
            season = 1.0 + 0.3 * np.sin(2 * np.pi * day.day_of_year / 365)
            weekend = 1.25 if day.day_of_week >= 5 else 1.0
            n = int(rng.poisson(14 * season * weekend))
            if rng.random() < 0.08:  # some days off
                n = 0
            picks = rng.choice(len(track_frame), size=n, p=weights)
            seconds = np.sort(rng.integers(7 * 3600, 24 * 3600, size=n))
            for pick, second in zip(picks, seconds, strict=True):
                track_id = track_frame.at[pick, "track_id"]
                full = durations[track_id]
                rows.append(
                    {
                        "play_id": str(uuid.UUID(int=int(rng.integers(0, 2**63)))),
                        "user_id": user,
                        "track_id": track_id,
                        "played_at": day + pd.Timedelta(seconds=int(second)),
                        "duration_ms": int(full * min(1.0, rng.uniform(0.6, 1.1))),
                        "reason_start": "trackdone",
                        "reason_end": "trackdone",
                        "shuffle": bool(rng.random() < 0.4),
                        "skipped": bool(rng.random() < 0.05),
                        "offline": False,
                        "incognito_mode": bool(rng.random() < 0.02),
                    }
                )
        if not rows:
            continue
        plays = pd.DataFrame(rows).drop_duplicates(["user_id", "track_id", "played_at"])
        con.register("demo_plays", plays)
        con.execute(
            "INSERT INTO fact_plays (play_id, user_id, track_id, played_at, duration_ms, "
            "reason_start, reason_end, shuffle, skipped, offline, incognito_mode) "
            "SELECT play_id, user_id, track_id, played_at, duration_ms, reason_start, "
            "reason_end, shuffle, skipped, offline, incognito_mode FROM demo_plays"
        )
        con.unregister("demo_plays")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Path("data/db/demo.db"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--years", type=int, default=3, help="Years of history (at least 1).")
    args = parser.parse_args()
    if args.years < 1:
        parser.error("--years must be at least 1")
    build(args.db, seed=args.seed, years=args.years)
    print(f"Wrote {args.db}")


if __name__ == "__main__":
    main()
