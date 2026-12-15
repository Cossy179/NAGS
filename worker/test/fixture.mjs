// Local D1 adapter using the actual SQL migrations and transactional batches.
import { DatabaseSync } from 'node:sqlite';
import { readFileSync, readdirSync } from 'node:fs';

export const db = new DatabaseSync(':memory:');
const migrations = new URL('../migrations/', import.meta.url);
for (const file of readdirSync(migrations)
  .filter((name) => name.endsWith('.sql'))
  .sort()) {
  db.exec(readFileSync(new URL(file, migrations), 'utf8'));
}
const prepare = (sql, args = []) => {
  const stmt = db.prepare(sql);
  const rows = stmt.columns().length > 0;
  const execute = () => (rows ? { results: stmt.all(...args) } : { meta: stmt.run(...args) });
  return {
    bind: (...values) => prepare(sql, values),
    all: execute,
    run: execute,
    first: () => stmt.get(...args),
    execute,
  };
};
export const DB = {
  prepare,
  batch(stmts) {
    db.exec('BEGIN');
    try {
      const out = stmts.map((stmt) => stmt.execute());
      db.exec('COMMIT');
      return out;
    } catch (err) {
      db.exec('ROLLBACK');
      throw err;
    }
  },
};
