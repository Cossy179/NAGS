// Browser regressions for the puzzle page: node tests/wasm/e2e-puzzles.cjs <dir containing NAGS/>
const { chromium, devices } = require('playwright');
const http = require('http'), fs = require('fs'), path = require('path');
const root = process.argv[2];
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.json': 'application/json' };
const server = http.createServer((q, r) => {
  let p = decodeURIComponent(new URL(q.url, 'http://x').pathname);
  if (p.endsWith('/')) p += 'index.html';
  const f = path.join(root, p);
  if (!fs.existsSync(f)) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { 'content-type': types[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r);
}).listen(8766);
const B = 'http://localhost:8766/NAGS/puzzles.html';
const data = JSON.parse(fs.readFileSync(path.join(root, 'NAGS/data/puzzles.json'), 'utf8'));
(async () => {
  const { Chess } = await import(require.resolve('chess.js', { paths: [__dirname] }));
  const browser = await chromium.launch();
  let fail = 0;
  const ok = (c, m) => { console.log((c ? 'OK   ' : 'FAIL ') + m); if (!c) fail++; };
  const ctx = await browser.newContext(devices['Pixel 7']);
  const page = await ctx.newPage();
  const errs = []; page.on('pageerror', (e) => errs.push(e.message));
  const tapMove = async (uci) => { await page.tap(`.sq[data-sq="${uci.slice(0, 2)}"]`); await page.tap(`.sq[data-sq="${uci.slice(2, 4)}"]`); };
  const ready = () => page.waitForFunction(() => /Your move/.test(document.getElementById('status').textContent), null, { timeout: 10000 });

  // 1. Wrong move, then Retry before the piece snaps back, then the right move.
  const pz = data.puzzles.find((p) => !p.moves[1][4]);
  const g = new Chess(pz.fen); g.move({ from: pz.moves[0].slice(0, 2), to: pz.moves[0].slice(2, 4), promotion: pz.moves[0][4] });
  const wrong = g.moves({ verbose: true }).find((m) => !m.promotion && m.from + m.to !== pz.moves[1] && !m.san.includes('#'));
  await page.goto(`${B}#${pz.id}`);
  await ready();
  await tapMove(wrong.from + wrong.to);
  await page.tap('#retryBtn'); // well inside the 650 ms snap-back
  await ready();
  await page.waitForTimeout(800); // let any cancelled snap-back timer's slot pass
  await tapMove(pz.moves[1]);
  await page.waitForFunction(() => /Correct|Solved/.test(document.getElementById('status').textContent), null, { timeout: 5000 })
    .then(() => ok(true, 'correct move accepted after Retry during snap-back'), () => ok(false, 'board frozen after Retry during snap-back'));

  // 2. Revealing the daily solution is not a solve and gives no tick.
  await page.goto(`${B}#daily`);
  await ready();
  const before = await page.textContent('#stats');
  await page.tap('#solutionBtn');
  await page.waitForFunction(() => /Solution shown/.test(document.getElementById('status').textContent), null, { timeout: 15000 });
  const after = await page.textContent('#stats');
  const solved = (s) => +s.match(/Solved (\d+)/)[1];
  ok(solved(after) === solved(before), `reveal does not increase solved total (${before} -> ${after})`);
  ok(/Solutions seen 1/.test(after), 'reveal is tracked separately');
  ok(!/✓/.test(await page.textContent('#dailyLink')), 'revealed daily gets no tick');
  await page.reload(); await ready();
  ok(!/✓/.test(await page.textContent('#dailyLink')) && solved(await page.textContent('#stats')) === solved(before), 'still not counted after reload');
  ok(errs.length === 0, 'no page errors ' + errs.join(' | '));
  await browser.close(); server.close();
  process.exit(fail ? 1 : 0);
})();
