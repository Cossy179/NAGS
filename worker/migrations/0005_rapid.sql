-- Human games never modify players.elo or games (bot ratings).
ALTER TABLE accounts ADD COLUMN rapid_elo INTEGER NOT NULL DEFAULT 1200;
ALTER TABLE accounts ADD COLUMN rapid_games INTEGER NOT NULL DEFAULT 0;
CREATE TABLE rapid_queue (
  player INTEGER PRIMARY KEY REFERENCES accounts(player_id),
  joined INTEGER NOT NULL, seen INTEGER NOT NULL, network TEXT NOT NULL, rated INTEGER NOT NULL
);
CREATE TABLE rapid_matches (
  id TEXT PRIMARY KEY, white INTEGER NOT NULL REFERENCES accounts(player_id),
  black INTEGER NOT NULL REFERENCES accounts(player_id),
  rated INTEGER NOT NULL, created INTEGER NOT NULL, started INTEGER, finished INTEGER,
  winner TEXT, reason TEXT, moves TEXT, times TEXT, delta INTEGER, voided INTEGER DEFAULT 0, CHECK(black != white)
);
CREATE INDEX rapid_white ON rapid_matches(white,finished,created);
CREATE INDEX rapid_black ON rapid_matches(black,finished,created);
CREATE TABLE rapid_reports (
  match TEXT REFERENCES rapid_matches(id), reporter INTEGER REFERENCES accounts(player_id),
  target INTEGER NOT NULL REFERENCES accounts(player_id), category TEXT NOT NULL,
  created INTEGER NOT NULL, reviewed INTEGER, PRIMARY KEY(match,reporter)
);
CREATE INDEX rapid_blocks ON rapid_reports(reporter,target);
CREATE INDEX rapid_pending ON rapid_reports(reviewed,created);

-- The match transition and both updates are one transaction, including on retries.
CREATE TRIGGER rapid_rate AFTER UPDATE OF finished ON rapid_matches
WHEN OLD.finished IS NULL AND NEW.finished IS NOT NULL AND NEW.rated=1
BEGIN
  UPDATE accounts SET rapid_games=rapid_games+1,
    rapid_elo=rapid_elo+CASE player_id WHEN NEW.white THEN NEW.delta ELSE -NEW.delta END
    WHERE player_id IN (NEW.white,NEW.black);
END;
CREATE TRIGGER rapid_refund AFTER UPDATE OF voided ON rapid_matches
WHEN OLD.voided=0 AND NEW.voided=1 AND NEW.finished IS NOT NULL AND NEW.rated=1
BEGIN
  UPDATE accounts SET rapid_games=rapid_games-1,
    rapid_elo=rapid_elo-CASE player_id WHEN NEW.white THEN NEW.delta ELSE -NEW.delta END
    WHERE player_id IN (NEW.white,NEW.black);
END;
