-- Players pick a nickname; the browser keeps a secret key (stored here hashed).
CREATE TABLE players (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  name_key TEXT NOT NULL UNIQUE,  -- lower-cased name, for uniqueness
  key_hash TEXT NOT NULL,
  ip_hash TEXT,                   -- for rate-limiting sign-ups
  created_at INTEGER NOT NULL
);
CREATE INDEX players_ip ON players(ip_hash, created_at);

-- One row per game started against the engine.
CREATE TABLE games (
  id TEXT PRIMARY KEY,
  player_id INTEGER NOT NULL REFERENCES players(id),
  level TEXT NOT NULL,            -- casual | club | expert | master
  color TEXT NOT NULL,            -- w | b (the player's side)
  started_at INTEGER NOT NULL,
  finished_at INTEGER,
  result TEXT,                    -- win | loss | draw (from the player's side); NULL while in play
  reason TEXT,                    -- checkmate | resign | abandon | stalemate | repetition | material | fifty
  plies INTEGER
);
CREATE INDEX games_player ON games(player_id, finished_at);
CREATE INDEX games_finished ON games(finished_at);
