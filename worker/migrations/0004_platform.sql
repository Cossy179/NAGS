-- Only explicit registrations count towards the founding cohort.
CREATE TABLE accounts (
  member INTEGER PRIMARY KEY AUTOINCREMENT,
  player_id INTEGER NOT NULL UNIQUE REFERENCES players(id),
  login_hash TEXT NOT NULL UNIQUE,
  identity_hash TEXT UNIQUE,
  provider TEXT,
  joined INTEGER NOT NULL,
  invite TEXT NOT NULL UNIQUE,
  referred_by INTEGER REFERENCES players(id),
  avatar TEXT NOT NULL DEFAULT 'N',
  vote TEXT,
  progress TEXT NOT NULL DEFAULT '{}',
  revision INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX account_referrals ON accounts(referred_by);
CREATE TABLE sessions (
  digest TEXT PRIMARY KEY, player_id INTEGER NOT NULL REFERENCES accounts(player_id), expires INTEGER NOT NULL
);
CREATE INDEX session_expiry ON sessions(expires);
CREATE TABLE challenges (
  digest TEXT PRIMARY KEY, binding TEXT NOT NULL, provider TEXT NOT NULL,
  identity_hash TEXT, expires INTEGER NOT NULL
);
CREATE INDEX challenge_expiry ON challenges(expires);
CREATE TABLE quotas (bucket TEXT PRIMARY KEY, hits INTEGER NOT NULL, expires INTEGER NOT NULL);
CREATE INDEX quota_expiry ON quotas(expires);
-- Private, self-reported games. Never join these into Elo or the public leaderboard.
CREATE TABLE practice (
  player_id INTEGER NOT NULL REFERENCES accounts(player_id),
  id TEXT NOT NULL, finished_at INTEGER NOT NULL, color TEXT NOT NULL,
  opponent TEXT NOT NULL, mode TEXT NOT NULL, result TEXT NOT NULL,
  moves TEXT NOT NULL, accuracy REAL,
  PRIMARY KEY(player_id,id)
);
CREATE INDEX practice_history ON practice(player_id, finished_at DESC);
ALTER TABLE games ADD COLUMN accuracy REAL;
CREATE TABLE activity (
  day INTEGER NOT NULL, visitor TEXT NOT NULL, source TEXT NOT NULL, event TEXT NOT NULL, hits INTEGER NOT NULL,
  PRIMARY KEY(day,visitor,event)
);
CREATE INDEX visitor_days ON activity(visitor,day);
