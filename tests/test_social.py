import pandas as pd


def _setup_duckdb_with_minimal_schema(con):
    con.execute(
        """
        CREATE TABLE dim_tracks (
            track_id   TEXT PRIMARY KEY,
            track_name TEXT NOT NULL,
            album_id   TEXT
        );
        CREATE TABLE dim_artists (
            artist_id   TEXT PRIMARY KEY,
            artist_name TEXT NOT NULL
        );
        CREATE TABLE bridge_track_artists (
            track_id  TEXT NOT NULL,
            artist_id TEXT NOT NULL,
            role      TEXT NOT NULL
        );
        CREATE TABLE fact_plays (
            user_id TEXT NOT NULL,
            track_id TEXT NOT NULL,
            played_at TIMESTAMP NOT NULL,
            skipped BOOLEAN,
            incognito_mode BOOLEAN,
            duration_ms INTEGER,
            reason_start TEXT,
            reason_end TEXT
        );
        CREATE TABLE dim_genres (
            genre_id   INTEGER PRIMARY KEY,
            name       TEXT NOT NULL
        );
        CREATE TABLE artist_genres (
            artist_id  TEXT NOT NULL,
            genre_id   INTEGER NOT NULL
        );
        """
    )
    # The queries join this view rather than the raw bridge, so that two
    # 'primary' rows for one track cannot duplicate its plays.
    con.execute(
        """
        CREATE VIEW v_primary_artist_per_track AS
        WITH ranked AS (
          SELECT b.track_id, b.artist_id, a.artist_name,
                 ROW_NUMBER() OVER (PARTITION BY b.track_id ORDER BY a.artist_name) AS rn
          FROM bridge_track_artists b
          JOIN dim_artists a ON a.artist_id = b.artist_id
          WHERE b.role = 'primary'
        )
        SELECT track_id, artist_id, artist_name FROM ranked WHERE rn = 1;
        """
    )


def test_social_tracks_two_users_basic():
    import duckdb

    from src.metrics.social import compute_social_regions

    con = duckdb.connect(":memory:")
    try:
        _setup_duckdb_with_minimal_schema(con)
        # Tracks and artists
        con.executemany(
            "INSERT INTO dim_tracks(track_id, track_name, album_id) VALUES (?, ?, ?)",
            [("t1", "Track One", None), ("t2", "Track Two", None), ("t3", "Track Three", None)],
        )
        con.executemany(
            "INSERT INTO dim_artists(artist_id, artist_name) VALUES (?, ?)",
            [("a1", "Artist A"), ("a2", "Artist B")],
        )
        con.executemany(
            "INSERT INTO bridge_track_artists(track_id, artist_id, role) VALUES (?, ?, ?)",
            [("t1", "a1", "primary"), ("t2", "a1", "primary"), ("t3", "a2", "primary")],
        )

        # Plays: u1 plays t1 twice and t2 once; u2 plays t1 once and t3 once
        rows = []

        def add_play(user, tid, ts):
            rows.append((user, tid, ts, False, False, 60_000, "fw", "fw"))

        add_play("u1", "t1", "2024-01-01 10:00:00")
        add_play("u1", "t1", "2024-01-01 11:00:00")
        add_play("u1", "t2", "2024-01-02 10:00:00")
        add_play("u2", "t1", "2024-01-01 12:00:00")
        add_play("u2", "t3", "2024-01-03 09:00:00")
        con.executemany(
            "INSERT INTO fact_plays(user_id, track_id, played_at, skipped, incognito_mode, duration_ms, reason_start, reason_end) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

        out = compute_social_regions(
            con=con,
            users=["u1", "u2"],
            start=pd.Timestamp("2024-01-01"),
            end=pd.Timestamp("2024-01-31"),
            mode="tracks",
            exclude_december=True,
            remove_incognito=True,
        )
        assert out["users"] == ["u1", "u2"]
        regions = out["regions"]
        # Intersection region should include t1 only
        inter = regions.get("u1_u2", [])
        assert any(item["name"] == "Track One" for item in inter)
        assert all(item["name"] != "Track Two" for item in inter)
        # u1_only excludes shared tracks and enforces expected top rank for user1
        u1_only = regions.get("u1_only", [])
        assert len(u1_only) > 0
        assert "Track One" not in {t["name"] for t in u1_only}
        # Top exclusive for u1 should be Track Two (shared t1 excluded)
        assert u1_only[0]["name"] == "Track Two"
    finally:
        con.close()


def test_social_artists_and_genres():
    import duckdb

    from src.metrics.social import compute_social_regions

    con = duckdb.connect(":memory:")
    try:
        _setup_duckdb_with_minimal_schema(con)
        con.executemany(
            "INSERT INTO dim_tracks(track_id, track_name, album_id) VALUES (?, ?, ?)",
            [("t1", "T1", None), ("t2", "T2", None)],
        )
        con.executemany(
            "INSERT INTO dim_artists(artist_id, artist_name) VALUES (?, ?)",
            [("a1", "Alpha"), ("a2", "Beta")],
        )
        con.executemany(
            "INSERT INTO bridge_track_artists(track_id, artist_id, role) VALUES (?, ?, ?)",
            [("t1", "a1", "primary"), ("t2", "a2", "primary")],
        )
        con.executemany(
            "INSERT INTO dim_genres(genre_id, name) VALUES (?, ?)", [(1, "Pop"), (2, "Rock")]
        )
        con.executemany(
            "INSERT INTO artist_genres(artist_id, genre_id) VALUES (?, ?)", [("a1", 1), ("a2", 2)]
        )
        rows = [
            ("u1", "t1", "2024-02-01 10:00:00", False, False, 60_000, "fw", "fw"),
            ("u2", "t2", "2024-02-01 10:00:00", False, False, 60_000, "fw", "fw"),
        ]
        con.executemany(
            "INSERT INTO fact_plays(user_id, track_id, played_at, skipped, incognito_mode, duration_ms, reason_start, reason_end) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

        artists = compute_social_regions(
            con=con, users=["u1", "u2"], start=None, end=None, mode="artists"
        )
        assert artists["regions"]["u1_u2"] == []  # no shared artists

        genres = compute_social_regions(
            con=con, users=["u1", "u2"], start=None, end=None, mode="genres"
        )
        # Different single-genre plays; no intersection expected
        assert genres["regions"]["u1_u2"] == []
    finally:
        con.close()


def test_venn_totals_are_not_capped_at_the_consider_limit():
    """Totals are the real region sizes, not the ranking cap.

    They were clamped to CONSIDER_LIMITS, so every region of a heavy listener
    displayed the same number (250 for tracks) and the Venn drew equal circles
    regardless of the actual overlap.
    """
    import duckdb

    from src.metrics.social import CONSIDER_LIMITS, compute_social_regions

    con = duckdb.connect(":memory:")
    try:
        _setup_duckdb_with_minimal_schema(con)

        limit = CONSIDER_LIMITS["tracks"]
        n = limit + 40  # Comfortably past the old cap.
        for i in range(n):
            tid = f"t{i}"
            con.execute("INSERT INTO dim_tracks VALUES (?, ?, NULL)", [tid, f"Song {i}"])
            # Both users play every track, so the shared region is all of them.
            for user in ("u1", "u2"):
                con.execute(
                    "INSERT INTO fact_plays VALUES (?, ?, ?, false, false, 200000, "
                    "'clickrow', 'trackdone')",
                    [user, tid, pd.Timestamp("2024-06-01 10:00:00")],
                )

        out = compute_social_regions(
            con=con,
            users=["u1", "u2"],
            start=pd.Timestamp("2024-01-01"),
            end=pd.Timestamp("2024-12-31"),
            mode="tracks",
            exclude_december=False,
        )
    finally:
        con.close()

    shared = out["totals"]["u1_u2"]
    assert shared == n, f"expected the true {n}, got {shared}"
    assert shared > limit, "the cap should no longer bound the reported total"


def test_recording_played_under_two_titles_is_one_shared_item():
    """One ISRC is one row in the overlap, whatever each user's title for it.

    u1 played the single ("Song") and u2 the album cut ("Song - Remastered").
    The region used to group by (entity_id, entity_name), listing the
    recording twice with a joint rank taken from one user each.
    """
    import duckdb

    from src.metrics.social import compute_social_regions

    con = duckdb.connect(":memory:")
    try:
        _setup_duckdb_with_minimal_schema(con)
        con.execute("ALTER TABLE dim_tracks ADD COLUMN track_isrc TEXT")
        con.executemany(
            "INSERT INTO dim_tracks(track_id, track_name, album_id, track_isrc) VALUES (?, ?, ?, ?)",
            [
                ("single", "Song", None, "ISRC1"),
                ("album", "Song - Remastered", None, "ISRC1"),
                ("other", "Other", None, "ISRC2"),
            ],
        )
        con.execute("INSERT INTO dim_artists VALUES ('a1', 'Artist A')")
        con.executemany(
            "INSERT INTO bridge_track_artists VALUES (?, 'a1', 'primary')",
            [("single",), ("album",), ("other",)],
        )
        plays = [
            # u1: "Song" x3 is their #1.
            ("u1", "single", "2024-01-01 10:00:00"),
            ("u1", "single", "2024-01-01 11:00:00"),
            ("u1", "single", "2024-01-01 12:00:00"),
            # u2: "Other" x2 is their #1, "Song - Remastered" their #2.
            ("u2", "other", "2024-01-02 10:00:00"),
            ("u2", "other", "2024-01-02 11:00:00"),
            ("u2", "album", "2024-01-02 12:00:00"),
        ]
        con.executemany(
            "INSERT INTO fact_plays VALUES (?, ?, ?, FALSE, FALSE, 60000, 'fw', 'fw')", plays
        )

        out = compute_social_regions(
            con=con,
            users=["u1", "u2"],
            start=pd.Timestamp("2024-01-01"),
            end=pd.Timestamp("2024-01-31"),
            mode="tracks",
            exclude_december=True,
            remove_incognito=True,
        )

        shared = out["regions"]["u1_u2"]
        # One row, named for the more-played title.
        assert [item["name"] for item in shared] == ["Song"]
        assert out["totals"]["u1_u2"] == 1
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Venn invariants: regions partition the entities, and agree with `totals`.
# ---------------------------------------------------------------------------


def _build_db(con, *, tracks, plays, artist_genres=(), genres=(), genre_columns=False):
    """Load a compact scenario.

    Args:
        con: Empty DuckDB connection.
        tracks: track_id -> primary artist id, or a list of them for a track
            carrying several 'primary' rows.
        plays: user_id -> {track_id: play count}.
        artist_genres: (artist_id, genre_id) pairs.
        genres: (genre_id, name) or (genre_id, name, level, active) rows.
        genre_columns: Give dim_genres the `level` and `active` columns.
    """
    _setup_duckdb_with_minimal_schema(con)
    if genre_columns:
        con.execute("ALTER TABLE dim_genres ADD COLUMN level INTEGER")
        con.execute("ALTER TABLE dim_genres ADD COLUMN active BOOLEAN")
    artists = set()
    for tid, primary in tracks.items():
        con.execute("INSERT INTO dim_tracks VALUES (?, ?, NULL)", [tid, f"Song {tid}"])
        for aid in [primary] if isinstance(primary, str) else primary:
            artists.add(aid)
            con.execute("INSERT INTO bridge_track_artists VALUES (?, ?, 'primary')", [tid, aid])
    for aid in sorted(artists):
        con.execute("INSERT INTO dim_artists VALUES (?, ?)", [aid, f"Artist {aid}"])
    for row in genres:
        if genre_columns:
            con.execute("INSERT INTO dim_genres VALUES (?, ?, ?, ?)", list(row))
        else:
            con.execute("INSERT INTO dim_genres VALUES (?, ?)", list(row))
    for aid, gid in artist_genres:
        con.execute("INSERT INTO artist_genres VALUES (?, ?)", [aid, gid])
    rows = []
    for user, counts in plays.items():
        for tid, n in counts.items():
            for i in range(n):
                ts = pd.Timestamp("2024-03-01") + pd.Timedelta(minutes=len(rows) + i)
                rows.append((user, tid, ts, False, False, 60_000, "fw", "fw"))
    if rows:
        con.executemany("INSERT INTO fact_plays VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)


def _run(con, users, mode, **kwargs):
    from src.metrics.social import compute_social_regions

    return compute_social_regions(con=con, users=users, start=None, end=None, mode=mode, **kwargs)


def _expected_regions(sets_by_user):
    """Brute-force strict Venn regions: key -> set of entity ids."""
    import itertools

    users = list(sets_by_user)
    out = {}
    for size in range(1, len(users) + 1):
        for req in itertools.combinations(users, size):
            members = set.intersection(*(sets_by_user[u] for u in req))
            for other in users:
                if other not in req:
                    members = members - sets_by_user[other]
            out[f"{req[0]}_only" if size == 1 else "_".join(req)] = members
    return out


def _assert_partition(out, sets_by_user):
    """Every region lists exactly its strict members; regions are disjoint."""
    expected = _expected_regions(sets_by_user)
    assert set(out["regions"]) == set(expected)
    assert set(out["totals"]) == set(expected)
    seen = {}
    for key, members in expected.items():
        listed = [item["id"] for item in out["regions"][key]]
        assert len(listed) == len(set(listed)), f"{key} lists an item twice"
        assert set(listed) == members, key
        assert out["totals"][key] == len(members), key
        for eid in listed:
            assert eid not in seen, f"{eid} is in both {seen.get(eid)} and {key}"
            seen[eid] = key
        # Ranks and counts name exactly the users the region is about.
        req = {key[: -len("_only")]} if key.endswith("_only") else set(key.split("_"))
        for item in out["regions"][key]:
            assert set(item["ranks"]) == req
            assert set(item["counts"]) == req


# One artist per track, one genre per artist: the same Venn in every mode.
_THREE_USER_PLAYS = {
    "u1": {"abc": 5, "ab": 4, "ac": 3, "a": 2, "a2": 1},
    "u2": {"abc": 1, "ab": 2, "bc": 3, "b": 4},
    "u3": {"abc": 2, "ac": 1, "bc": 1, "c": 6},
}
_TRACKS = {t: f"art-{t}" for t in ("abc", "ab", "ac", "bc", "a", "a2", "b", "c")}


def _three_user_db(con):
    genres = [(i, f"Genre {t}") for i, t in enumerate(_TRACKS, start=1)]
    _build_db(
        con,
        tracks=_TRACKS,
        plays=_THREE_USER_PLAYS,
        genres=genres,
        artist_genres=[(f"art-{t}", i) for i, t in enumerate(_TRACKS, start=1)],
    )
    return {t: str(i) for i, t in enumerate(_TRACKS, start=1)}


def _entity_sets(plays, mode, genre_ids):
    convert = {
        "tracks": lambda t: t,
        "artists": lambda t: f"art-{t}",
        "genres": lambda t: genre_ids[t],
    }[mode]
    return {u: {convert(t) for t in counts} for u, counts in plays.items()}


def test_regions_partition_the_entities_for_two_and_three_users():
    import duckdb
    import pytest

    for users in (["u1", "u2"], ["u1", "u2", "u3"]):
        for mode in ("tracks", "artists", "genres"):
            con = duckdb.connect(":memory:")
            try:
                genre_ids = _three_user_db(con)
                out = _run(con, users, mode)
            finally:
                con.close()
            plays = {u: _THREE_USER_PLAYS[u] for u in users}
            _assert_partition(out, _entity_sets(plays, mode, genre_ids))
            assert out["user_counts"] == {u: sum(plays[u].values()) for u in users}
            if mode == "genres":
                for key, items in out["regions"].items():
                    for item in items:
                        assert item["top_artists"], f"{key} genre has no top artists"
            else:
                assert all(i["top_artists"] is None for v in out["regions"].values() for i in v)

    # Spot-check the 3-user numbers rather than only the brute-force oracle.
    con = duckdb.connect(":memory:")
    try:
        _three_user_db(con)
        out = _run(con, ["u1", "u2", "u3"], "tracks")
    finally:
        con.close()
    assert out["totals"] == {
        "u1_u2_u3": 1,
        "u1_u2": 1,
        "u1_u3": 1,
        "u2_u3": 1,
        "u1_only": 2,
        "u2_only": 1,
        "u3_only": 1,
    }
    (abc,) = out["regions"]["u1_u2_u3"]
    assert abc["ranks"] == {"u1": 1, "u2": 4, "u3": 2}
    assert abc["counts"] == {"u1": 5, "u2": 1, "u3": 2}
    assert abc["joint_rank"] == pytest.approx(7 / 3)
    assert [i["id"] for i in out["regions"]["u1_only"]] == ["a", "a2"]
    (ab,) = out["regions"]["u1_u2"]
    assert ab["ranks"] == {"u1": 2, "u2": 3}
    assert ab["joint_rank"] == 2.5


def test_shared_item_past_the_consider_limit_is_not_listed_as_exclusive(monkeypatch):
    """Two users, identical libraries: nothing is exclusive to either.

    The "only" lists used to exclude just the top-CONSIDER_LIMITS shared
    picks, so every shared item ranked past the limit was listed as exclusive
    to both users while `totals` said each had 0 exclusive items.
    """
    import duckdb

    from src.metrics import social

    monkeypatch.setitem(social.CONSIDER_LIMITS, "tracks", 2)
    tracks = {f"t{i}": "a1" for i in range(6)}
    counts = {f"t{i}": 6 - i for i in range(6)}
    con = duckdb.connect(":memory:")
    try:
        _build_db(con, tracks=tracks, plays={"u1": counts, "u2": counts})
        out = _run(con, ["u1", "u2"], "tracks")
    finally:
        con.close()

    assert out["totals"] == {"u1_u2": 6, "u1_only": 0, "u2_only": 0}
    assert out["regions"]["u1_only"] == []
    assert out["regions"]["u2_only"] == []
    # The limit still bounds how many shared items are listed.
    assert [i["id"] for i in out["regions"]["u1_u2"]] == ["t0", "t1"]


def test_three_way_item_past_the_consider_limit_is_in_no_other_region(monkeypatch):
    """A 3-way shared item belongs to the 3-way region alone.

    Past the limit it used to appear in all three "only" lists at once.
    """
    import duckdb

    from src.metrics import social

    for mode in ("tracks", "artists", "genres"):
        monkeypatch.setitem(social.CONSIDER_LIMITS, mode, 1)
    # Three tracks shared by all, one shared by a pair, one exclusive each.
    plays = {
        "u1": {"s0": 9, "s1": 8, "s2": 7, "p12": 2, "x1": 1},
        "u2": {"s0": 9, "s1": 8, "s2": 7, "p12": 2, "x2": 1},
        "u3": {"s0": 9, "s1": 8, "s2": 7, "x3": 1},
    }
    tracks = {t: f"art-{t}" for t in ("s0", "s1", "s2", "p12", "x1", "x2", "x3")}
    genres = [(i, f"Genre {t}") for i, t in enumerate(tracks, start=1)]
    genre_ids = {t: str(i) for i, t in enumerate(tracks, start=1)}
    for mode in ("tracks", "artists", "genres"):
        con = duckdb.connect(":memory:")
        try:
            _build_db(
                con,
                tracks=tracks,
                plays=plays,
                genres=genres,
                artist_genres=[(f"art-{t}", int(g)) for t, g in genre_ids.items()],
            )
            out = _run(con, ["u1", "u2", "u3"], mode)
        finally:
            con.close()

        sets = _entity_sets(plays, mode, genre_ids)
        expected = _expected_regions(sets)
        assert out["totals"] == {k: len(v) for k, v in expected.items()}, mode
        # Listed items are capped at 1 but always come from the strict region.
        for key, members in expected.items():
            listed = {i["id"] for i in out["regions"][key]}
            assert listed <= members, (mode, key)
            assert len(listed) == min(1, len(members)), (mode, key)
        shared_by_all = expected["u1_u2_u3"]
        for key in ("u1_only", "u2_only", "u3_only", "u1_u2", "u1_u3", "u2_u3"):
            assert not {i["id"] for i in out["regions"][key]} & shared_by_all, (mode, key)


def test_limit_per_region_caps_lists_but_not_totals():
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        _three_user_db(con)
        out = _run(con, ["u1", "u2", "u3"], "tracks", limit_per_region=1)
    finally:
        con.close()
    assert out["totals"]["u1_only"] == 2
    assert [i["id"] for i in out["regions"]["u1_only"]] == ["a"]
    assert all(len(v) <= 1 for v in out["regions"].values())


def test_user_with_no_plays_is_reported_with_zero():
    """A selected user with nothing in range has a 0 count, not a missing key."""
    import duckdb

    for users in (["u1", "ghost"], ["u1", "ghost", "u2"]):
        con = duckdb.connect(":memory:")
        try:
            _build_db(con, tracks={"t1": "a1"}, plays={"u1": {"t1": 2}, "u2": {"t1": 1}})
            out = _run(con, users, "tracks")
        finally:
            con.close()
        assert out["user_counts"]["ghost"] == 0
        assert set(out["user_counts"]) == set(users)
        assert out["regions"]["ghost_only"] == []
        assert out["totals"]["ghost_only"] == 0
        assert out["user_labels"]["ghost"] == "ghost"

    # Nobody has plays: still one entry per requested user.
    con = duckdb.connect(":memory:")
    try:
        _build_db(con, tracks={"t1": "a1"}, plays={})
        out = _run(con, ["u1", "u2"], "tracks")
    finally:
        con.close()
    assert out["user_counts"] == {"u1": 0, "u2": 0}
    assert out["regions"] == {} and out["totals"] == {}


def test_track_with_two_primary_artists_is_counted_once():
    """Two 'primary' bridge rows must not double a play (or split an artist).

    The view picks one primary artist per track (alphabetically first), so
    "multi" belongs to Artist a1 only.
    """
    import duckdb

    def build(con):
        _build_db(
            con,
            tracks={"multi": ["a1", "a2"], "solo": "a2"},
            plays={"u1": {"multi": 3, "solo": 1}, "u2": {"multi": 2}},
            genres=[(1, "Pop"), (2, "Rock")],
            # Both of the track's artists carry Pop; only a2 carries Rock.
            artist_genres=[("a1", 1), ("a2", 1), ("a2", 2)],
        )

    con = duckdb.connect(":memory:")
    try:
        build(con)
        artists = _run(con, ["u1", "u2"], "artists")
        genres = _run(con, ["u1", "u2"], "genres")
    finally:
        con.close()

    assert artists["user_counts"] == {"u1": 4, "u2": 2}
    (shared,) = artists["regions"]["u1_u2"]
    assert shared["id"] == "a1"
    assert shared["counts"] == {"u1": 3, "u2": 2}
    # a2 is u1's through "solo" alone -- not also a shared artist via "multi".
    (only,) = artists["regions"]["u1_only"]
    assert (only["id"], only["counts"]) == ("a2", {"u1": 1})
    assert artists["totals"] == {"u1_u2": 1, "u1_only": 1, "u2_only": 0}

    (pop,) = genres["regions"]["u1_u2"]
    assert pop["name"] == "Pop"
    # 3 plays of "multi" + 1 of "solo" for u1; not 7 from the fan-out.
    assert pop["counts"] == {"u1": 4, "u2": 2}
    assert pop["top_artists"] == ["Artist a1"]
    (rock,) = genres["regions"]["u1_only"]
    assert (rock["name"], rock["counts"]) == ("Rock", {"u1": 1})


def test_inactive_and_parent_genres_are_left_out():
    import duckdb

    def run(**kwargs):
        con = duckdb.connect(":memory:")
        try:
            _build_db(
                con,
                tracks={"t1": "a1", "t2": "a2"},
                plays={"u1": {"t1": 2, "t2": 1}, "u2": {"t1": 1}},
                # (genre_id, name, level, active); NULL active counts as active.
                genres=[(1, "Rock", 0, True), (2, "Indie Rock", 1, None), (3, "Retired", 1, False)],
                artist_genres=[("a1", 1), ("a1", 2), ("a1", 3), ("a2", 3)],
                genre_columns=True,
            )
            return _run(con, ["u1", "u2"], "genres", **kwargs)
        finally:
            con.close()

    out = run()
    assert {i["name"] for i in out["regions"]["u1_u2"]} == {"Rock", "Indie Rock"}
    # "Retired" was u1's only genre for a2, and it is inactive.
    assert out["totals"] == {"u1_u2": 2, "u1_only": 0, "u2_only": 0}
    assert all(i["name"] != "Retired" for v in out["regions"].values() for i in v)

    hidden = run(hide_parent_genres=True)
    assert [i["name"] for i in hidden["regions"]["u1_u2"]] == ["Indie Rock"]
    assert hidden["totals"]["u1_u2"] == 1


def test_genre_top_artists_prefer_artists_all_users_played():
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        _build_db(
            con,
            # All three artists are Pop. "mine"/"yours" are each one user's
            # favourite; "ours" is the only artist both played.
            tracks={"t_mine": "mine", "t_yours": "yours", "t_ours": "ours"},
            plays={"u1": {"t_mine": 5, "t_ours": 1}, "u2": {"t_yours": 5, "t_ours": 2}},
            genres=[(1, "Pop")],
            artist_genres=[("mine", 1), ("yours", 1), ("ours", 1)],
        )
        out = _run(con, ["u1", "u2"], "genres")
    finally:
        con.close()
    (pop,) = out["regions"]["u1_u2"]
    assert pop["counts"] == {"u1": 6, "u2": 7}
    assert pop["top_artists"] == ["Artist ours"]


def test_filtered_plays_are_scanned_once_per_call():
    """One statement reads fact_plays, whatever the mode or user count."""
    import duckdb

    class Counting:
        def __init__(self, con):
            self._con = con
            self.play_queries = 0

        def execute(self, sql, *args, **kwargs):
            if "fact_plays" in sql:
                self.play_queries += 1
                assert sql.count("FROM fact_plays") == 1
            return self._con.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._con, name)

    for mode in ("tracks", "artists", "genres"):
        con = duckdb.connect(":memory:")
        try:
            _three_user_db(con)
            counting = Counting(con)
            out = _run(counting, ["u1", "u2", "u3"], mode)
        finally:
            con.close()
        assert out["totals"]["u1_u2_u3"] == 1
        assert counting.play_queries == 1, mode
