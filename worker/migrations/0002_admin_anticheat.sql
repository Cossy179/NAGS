-- Full game record, kept for review and anti-cheat analysis.
ALTER TABLE games ADD COLUMN moves TEXT;          -- space-separated UCI moves
ALTER TABLE games ADD COLUMN times TEXT;          -- JSON array: ms spent on each ply (client-reported)
ALTER TABLE games ADD COLUMN blurs INTEGER;       -- times the tab lost focus on the player's turn
ALTER TABLE games ADD COLUMN flags TEXT;          -- JSON array of anti-cheat flags
ALTER TABLE games ADD COLUMN suspicion INTEGER NOT NULL DEFAULT 0;  -- 0..100
ALTER TABLE games ADD COLUMN analysis TEXT;       -- JSON from tools/anticheat.py (engine analysis)
ALTER TABLE games ADD COLUMN verdict TEXT;        -- NULL (unreviewed) | clean | cheat
ALTER TABLE games ADD COLUMN review_note TEXT;
ALTER TABLE games ADD COLUMN reviewed_at INTEGER;
CREATE INDEX games_suspicion ON games(suspicion, finished_at);

ALTER TABLE players ADD COLUMN banned INTEGER NOT NULL DEFAULT 0;

-- Failed admin sign-ins, for lock-out; and an audit trail of admin actions.
CREATE TABLE admin_failures (ip_hash TEXT NOT NULL, at INTEGER NOT NULL);
CREATE INDEX admin_failures_ip ON admin_failures(ip_hash, at);
CREATE TABLE admin_log (
  id INTEGER PRIMARY KEY,
  at INTEGER NOT NULL,
  ip_hash TEXT,
  action TEXT NOT NULL,
  detail TEXT
);
