-- Placeholder seed data: this file ships generic example users only.
-- Keep real seed data (actual user ids/names) in a local, untracked file.
--
-- Optional, and not part of the pipeline: `slopify ingest-history` creates
-- the user row it needs. Apply it by hand after `slopify init-db` to give
-- users a display name, e.g. with the DuckDB CLI:
--
--   duckdb data/db/music.db < SEED.sql
--
-- Safe to run more than once: existing users are left untouched.

INSERT INTO dim_users (user_id, display_name, country) VALUES
('user_one', 'Example User', 'US'),
('user_two', 'Second User', 'US'),
('user_three', 'Third User', 'US'),
('user_four', 'Fourth User', 'US')
ON CONFLICT (user_id) DO NOTHING;
