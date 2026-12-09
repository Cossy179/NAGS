-- Elo rating per player, earned against the engine. Each finished game stores
-- the rating change it caused; games with elo_delta NULL (including all games
-- from before this migration) are rated by the Worker in finish order.
ALTER TABLE players ADD COLUMN elo REAL NOT NULL DEFAULT 1200;
ALTER TABLE players ADD COLUMN rated_games INTEGER NOT NULL DEFAULT 0;
ALTER TABLE games ADD COLUMN elo_delta REAL;
CREATE INDEX players_elo ON players(elo);
