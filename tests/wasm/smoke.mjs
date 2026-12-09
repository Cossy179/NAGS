// Smoke test for the browser build: node tests/wasm/smoke.mjs build-wasm/nags.js
import { createRequire } from 'module';
import path from 'path';
import './leaderboard.mjs';
import './game-ui.mjs';
import './keyboard-board.mjs';
const require = createRequire(import.meta.url);
const createNags = require(path.resolve(process.argv[2] ?? 'build-wasm/nags.js'));
const lines = [];
const nags = await createNags({ print: (l) => lines.push(l) });
const cmd = (c) => nags.ccall('nags_command', 'number', ['string'], [c]);
const t0 = Date.now();
for (const c of ['uci', 'isready', 'position startpos moves e2e4', 'go movetime 1000',
                 'position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1', 'go depth 6']) cmd(c);
console.log(lines.filter((l) => !l.startsWith('option')).join('\n'));
const best = lines.filter((l) => l.startsWith('bestmove'));
const ok = lines.includes('uciok') && lines.includes('readyok') &&
  /^bestmove [a-h][78][a-h][56]/.test(best[0] ?? '') && /^bestmove d1d8/.test(best[1] ?? '');
console.log(ok ? `OK (${Date.now() - t0} ms)` : 'FAILED');
process.exit(ok ? 0 : 1);
