-- Elo rating per player, earned against the engine. Each finished game stores
-- the rating change it caused; games with elo_delta NULL (including all games
-- from before this migration) are rated by the Worker in finish order.
ALTER TABLE players ADD COLUMN elo REAL NOT NULL DEFAULT 1200;
ALTER TABLE players ADD COLUMN rated_games INTEGER NOT NULL DEFAULT 0;
ALTER TABLE games ADD COLUMN elo_delta REAL;
CREATE INDEX players_elo ON players(elo);

-- Moderating a game changes the history that later ratings depend on.
ALTER TABLE players ADD COLUMN rating_dirty INTEGER NOT NULL DEFAULT 0;
ALTER TABLE players ADD COLUMN rating_revision INTEGER NOT NULL DEFAULT 0;
CREATE TRIGGER games_elo_moderation
AFTER UPDATE OF verdict ON games
WHEN (OLD.verdict IS 'cheat') <> (NEW.verdict IS 'cheat')
BEGIN
  UPDATE players SET rating_dirty = 1, rating_revision = rating_revision + 1
  WHERE id = NEW.player_id;
END;
