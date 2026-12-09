// Local SQLite check of the Worker's real leaderboard queries and migrations.
// Run with Node 22.13+ after npm ci. No HTTP service or Cloudflare account needed.
import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
import { readFileSync, readdirSync } from 'node:fs';
import worker from '../src/index.js';

const db = new DatabaseSync(':memory:');
const migrations = new URL('../migrations/', import.meta.url);
for (const file of readdirSync(migrations).filter((name) => name.endsWith('.sql')).sort()) {
  db.exec(readFileSync(new URL(file, migrations), 'utf8'));
}
const prepare = (sql, args = []) => {
  const stmt = db.prepare(sql);
  const rows = stmt.columns().length > 0;
  const execute = () => rows ? { results: stmt.all(...args) } : { meta: stmt.run(...args) };
  return { bind: (...values) => prepare(sql, values), all: execute, run: execute, first: () => stmt.get(...args), execute };
};
const DB = { prepare, batch(stmts) {
  db.exec('BEGIN');
  try {
    const out = stmts.map((stmt) => stmt.execute());
    db.exec('COMMIT');
    return out;
  } catch (err) { db.exec('ROLLBACK'); throw err; }
} };
const board = async () => {
  const response = await worker.fetch(new Request('http://localhost/api/leaderboard'), { DB });
  assert.equal(response.status, 200);
  return response.json();
};
db.exec(`INSERT INTO players (id, name, name_key, key_hash, created_at) VALUES
  (1, 'Knight', 'knight', 'fixture', 1), (2, 'Bishop', 'bishop', 'fixture', 1);
  INSERT INTO games (id, player_id, level, color, started_at, finished_at, result)
  VALUES ('first', 1, 'club', 'w', 1, 2, 'win'),
         ('second', 1, 'club', 'w', 3, 4, 'loss'),
         ('third', 2, 'casual', 'w', 5, 6, 'win');`);
const before = await board();
assert.equal(before.totals.games, 3);
assert.ok(before.ratings.find((p) => p.name === 'Knight').elo > 1200);
db.exec("UPDATE games SET verdict = 'cheat' WHERE id = 'first'");
const moderated = await board();
assert.equal(moderated.totals.games, 2);
assert.equal(moderated.totals.player_wins, 1);
assert.equal(moderated.recent.length, 2);
assert.equal(moderated.winners.some((p) => p.name === 'Knight'), false);
assert.ok(moderated.ratings.find((p) => p.name === 'Knight').elo < 1200);
db.exec("UPDATE games SET verdict = 'clean' WHERE id = 'first'");
const restored = await board();
assert.deepEqual(restored.ratings, before.ratings);
db.exec("UPDATE players SET banned = 1 WHERE id = 2");
const banned = await board();
assert.equal(banned.totals.games, 2);
assert.equal(banned.totals.players, 1);
assert.equal(banned.ratings.some((p) => p.name === 'Bishop'), false);
console.log('Leaderboard totals, Elo backfill, moderation and restoration passed.');
