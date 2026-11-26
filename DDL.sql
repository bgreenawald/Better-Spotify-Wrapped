-- Slopify Wrapped schema.
--
-- Every table here is written and read by code. Removed on 2026-10-29 as
-- unreachable (recoverable from git history if any of it is revived):
--
--   dim_moods, map_mood, track_moods   -- the mood half had no code at all,
--     and no data source: the Spotify audio features that would supply mood
--     scores are never fetched anywhere in this project.
--   track_genres                       -- read by two guarded fallbacks, never
--     written, so those paths could not fire. Genres come from artist_genres.
--   agg_user_{genre,mood}_{daily,monthly}  -- rollups with no writer and no
--     reader. A monthly aggregate straight off fact_plays measures ~4ms, so
--     they optimized nothing.
--
-- Keep this file honest: a table nothing touches belongs in git history, not
-- here, because DDL doubles as the project's description of itself.
--
-- Columns marked "unused" below are never written by the pipeline (NULL) and
-- never read. They stay because CREATE TABLE IF NOT EXISTS cannot remove a column
-- from a database that already exists, so dropping them here would only make
-- new and old databases differ; do not build on them.

CREATE TABLE IF NOT EXISTS dim_users (
  user_id         TEXT PRIMARY KEY,      -- internal UUID
  display_name    TEXT,
  country         TEXT,                  -- unused
  created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dim_tracks (
  track_id         TEXT PRIMARY KEY, -- Spotify ID
  track_mbid       TEXT,                   -- unused
  track_isrc       TEXT,
  track_name       TEXT NOT NULL,
  album_id         TEXT,                   -- Spotify ID (album)
  duration_ms      INT,
  explicit         BOOLEAN,
  created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dim_albums (
  album_id         TEXT PRIMARY KEY,       -- Spotify ID
  album_name       TEXT NOT NULL,
  release_year     INT,
  label            TEXT                    -- unused
);

CREATE TABLE IF NOT EXISTS dim_artists (
  artist_id        TEXT PRIMARY KEY,       -- Spotify ID
  artist_name      TEXT NOT NULL
);

-- Bridge between tracks and artists (handles features, remixers, etc.)
CREATE TABLE IF NOT EXISTS bridge_track_artists (
  track_id   TEXT NOT NULL REFERENCES dim_tracks(track_id),
  artist_id  TEXT NOT NULL REFERENCES dim_artists(artist_id),
  role       TEXT NOT NULL,                -- 'primary' | 'feature' | 'remixer'
  PRIMARY KEY (track_id, artist_id, role)
);

CREATE TABLE IF NOT EXISTS fact_plays (
  play_id       TEXT PRIMARY KEY,         -- UUID
  user_id       TEXT NOT NULL REFERENCES dim_users(user_id),
  track_id      TEXT NOT NULL REFERENCES dim_tracks(track_id),
  played_at     TIMESTAMP NOT NULL,
  context_type  TEXT,                     -- unused (not in the export)
  context_id    TEXT,                     -- unused (not in the export)
  device_type   TEXT,
  duration_ms   INT,                      -- actual listened ms
  conn_country  TEXT,                     -- from export: connection country
  ip_addr       TEXT,                     -- unused: the export's IP address is deliberately not stored
  reason_start  TEXT,                     -- from export: reason_start
  reason_end    TEXT,                     -- from export: reason_end
  shuffle       BOOLEAN,                  -- from export
  skipped       BOOLEAN,                  -- from export
  offline       BOOLEAN,                  -- from export
  offline_timestamp TIMESTAMP,            -- from export
  incognito_mode BOOLEAN,                 -- from export
  UNIQUE(user_id, track_id, played_at)    -- dedup key
);

-- DuckDB: prefer an explicit sequence to auto-increment
CREATE SEQUENCE IF NOT EXISTS seq_dim_genres START 1;

-- Canonical genres (slug-based external key; hierarchy modeled separately)
CREATE TABLE IF NOT EXISTS dim_genres (
  genre_id   INTEGER PRIMARY KEY DEFAULT nextval('seq_dim_genres'),
  slug       TEXT UNIQUE NOT NULL,   -- stable external key
  name       TEXT NOT NULL,          -- display name
  level      INTEGER,                -- 0 = parent, 1 = child, etc.
  active     BOOLEAN DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS tag_evidence (
  entity_type    TEXT NOT NULL,    -- 'track' | 'artist' | 'release'
  entity_key     TEXT NOT NULL,    -- track_id / artist_id / album_id
  source         TEXT NOT NULL,    -- 'spotify' (the only source the ingest writes)
  tag_raw        TEXT NOT NULL,    -- exact string from API
  tag_kind       TEXT NOT NULL,    -- 'genre'
  weight_raw     REAL,             -- source-provided weight, or 1.0
  observed_at    TIMESTAMP NOT NULL,
  PRIMARY KEY (entity_type, entity_key, source, tag_raw, tag_kind)
);

CREATE TABLE IF NOT EXISTS map_genre (
  source         TEXT NOT NULL,
  tag_raw        TEXT NOT NULL,
  genre_id       INTEGER NOT NULL REFERENCES dim_genres(genre_id),
  confidence     REAL NOT NULL,   -- 0–1
  PRIMARY KEY (source, tag_raw)
);


CREATE TABLE IF NOT EXISTS genre_hierarchy (
  parent_genre_id INTEGER NOT NULL REFERENCES dim_genres(genre_id),
  child_genre_id  INTEGER NOT NULL REFERENCES dim_genres(genre_id),
  PRIMARY KEY (parent_genre_id, child_genre_id),
  CHECK (parent_genre_id <> child_genre_id)
);
CREATE INDEX IF NOT EXISTS idx_genre_h_child  ON genre_hierarchy(child_genre_id);
CREATE INDEX IF NOT EXISTS idx_genre_h_parent ON genre_hierarchy(parent_genre_id);

CREATE TABLE IF NOT EXISTS artist_genres (
  artist_id      TEXT NOT NULL REFERENCES dim_artists(artist_id),
  genre_id       INTEGER NOT NULL REFERENCES dim_genres(genre_id),
  PRIMARY KEY (artist_id, genre_id)
);

-- ========================
-- Indexes (query accelerators)
-- ========================
-- Note: DuckDB is columnar and often scans efficiently without indexes.
-- These indexes target frequent join/filter keys used throughout the app.

-- fact_plays: frequent filters by user_id and played_at, and joins by track_id
CREATE INDEX IF NOT EXISTS idx_fact_plays_user_time ON fact_plays(user_id, played_at);
CREATE INDEX IF NOT EXISTS idx_fact_plays_track     ON fact_plays(track_id);
-- No separate index on (user_id, track_id, played_at): the UNIQUE constraint on
-- those columns already maintains one. The DROP removes the duplicate from
-- databases created before this change.
DROP INDEX IF EXISTS idx_fact_plays_user_track_played;

-- dim_tracks: deliberately no index on album_id. DuckDB runs an UPDATE of an
-- indexed column as delete + insert, and the delete trips the foreign keys
-- from fact_plays and bridge_track_artists ("key is still referenced"), so
-- `ingest-track-albums` could not set album_id on a freshly built database.
-- The DROP removes the index from databases created before this change.
DROP INDEX IF EXISTS idx_dim_tracks_album;

-- bridge_track_artists: frequent join by (track_id, role='primary'); sometimes by (artist_id, role)
CREATE INDEX IF NOT EXISTS idx_bridge_track_role  ON bridge_track_artists(track_id, role);
CREATE INDEX IF NOT EXISTS idx_bridge_artist_role ON bridge_track_artists(artist_id, role);

-- artist_genres: joins by both sides
CREATE INDEX IF NOT EXISTS idx_artist_genres_artist ON artist_genres(artist_id);
CREATE INDEX IF NOT EXISTS idx_artist_genres_genre  ON artist_genres(genre_id);

-- dim_albums: album_id is the PRIMARY KEY, which is already indexed. The DROP
-- removes the duplicate index from databases created before this change.
DROP INDEX IF EXISTS idx_dim_albums_album_id;

-- ========================
-- Convenience Views
-- ========================
-- Views are CREATE OR REPLACE so that `init-db` brings an existing database's
-- definitions up to date; IF NOT EXISTS would keep the old ones forever.
--
-- Primary artist per track. Ordered by artist_name, then artist_id: two
-- primary artists can share a name, and without the second key the winner
-- could change from one query to the next.
CREATE OR REPLACE VIEW v_primary_artist_per_track AS
WITH ranked AS (
  SELECT b.track_id,
         b.artist_id,
         a.artist_name,
         ROW_NUMBER() OVER (PARTITION BY b.track_id ORDER BY a.artist_name, b.artist_id) AS rn
  FROM bridge_track_artists b
  JOIN dim_artists a ON a.artist_id = b.artist_id
  WHERE b.role = 'primary'
)
SELECT track_id, artist_id, artist_name
FROM ranked
WHERE rn = 1;

-- Enriched plays with track/album and primary artist. The artist name comes
-- from v_primary_artist_per_track, which already joined dim_artists.
CREATE OR REPLACE VIEW v_plays_enriched AS
SELECT
  p.user_id,
  p.played_at,
  p.duration_ms,
  p.reason_start,
  p.reason_end,
  p.skipped,
  p.incognito_mode,
  p.track_id,
  t.track_name,
  t.album_id,
  al.album_name,
  pa.artist_id,
  pa.artist_name
FROM fact_plays p
LEFT JOIN dim_tracks t ON t.track_id = p.track_id
LEFT JOIN v_primary_artist_per_track pa ON pa.track_id = p.track_id
LEFT JOIN dim_albums  al ON al.album_id = t.album_id;
