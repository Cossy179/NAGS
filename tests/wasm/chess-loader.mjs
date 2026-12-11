// Shared by tests that need chess.js: cd tests/wasm && npm i --no-save chess.js@1.0.0
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
let mod;
try { mod = await import(require.resolve('chess.js')); }
catch { console.error('chess.js missing: run `cd tests/wasm && npm i --no-save chess.js@1.0.0`'); process.exit(1); }
export const Chess = mod.Chess;
