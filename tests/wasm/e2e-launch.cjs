const { chromium, devices } = require('playwright');
const http = require('http'), fs = require('fs'), path = require('path');
const root = process.argv[2];
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.json': 'application/json', '.wasm': 'application/wasm', '.webp': 'image/webp', '.woff2': 'font/woff2' };
const apiHits = [];
http.createServer((q, r) => {
  let p = decodeURIComponent(new URL(q.url, 'http://x').pathname);
  if (p.endsWith('/')) p += 'index.html';
  const f = path.join(root, p);
  if (!fs.existsSync(f)) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { 'content-type': types[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r);
}).listen(8765);
const B = 'http://localhost:8765/NAGS/';
(async () => {
  const browser = await chromium.launch();
  const out = [];
  const ok = (c, m) => { out.push((c ? 'OK   ' : 'FAIL ') + m); if (!c) process.exitCode = 1; };
  for (const [label, opts] of [['phone', devices['Pixel 7']], ['desktop', { viewport: { width: 1280, height: 800 } }]]) {
    const ctx = await browser.newContext(opts);
    // Never reach the production leaderboard from tests.
    await ctx.route(/nags-leaderboard/, (rt) => { apiHits.push(rt.request().url()); rt.abort(); });
    const page = await ctx.newPage();
    const errs = []; page.on('pageerror', (e) => errs.push(e.message));
    const tap = async (sel) => (label === 'phone' ? page.tap(sel) : page.click(sel));
    // Home -> Play now -> move -> bot reply -> resign -> review
    await page.goto(B);
    const engineOnHome = await page.evaluate(() => performance.getEntriesByType('resource').some((e) => /nags\.(js|wasm)|engine-worker/.test(e.name)));
    ok(!engineOnHome, `${label}: homepage does not load the engine`);
    await page.getByRole('link', { name: /play now/i }).first().click();
    await page.waitForURL(/play\.html/);
    await page.waitForSelector('#enginePill.ready', { timeout: 60000 });
    ok(true, `${label}: engine starts on play.html`);
    ok(await page.locator('#bots button').count() === 5, `${label}: five bot presets shown`);
    await tap('#bots button[data-bot="b200"]');
    if (label === 'phone') { await tap('.sq[data-sq="e2"]'); await tap('.sq[data-sq="e4"]'); }
    else { await page.focus('.sq[data-sq="e2"]'); await page.keyboard.press('Enter'); await page.keyboard.press('ArrowUp'); await page.keyboard.press('ArrowUp'); await page.keyboard.press('Enter'); }
    await page.waitForFunction(() => document.querySelectorAll('#moves .m').length >= 2 && document.querySelectorAll('#moves .m')[1].textContent.trim(), null, { timeout: 30000 });
    ok(true, `${label}: human move (${label === 'phone' ? 'touch' : 'keyboard'}) and bot reply`);
    ok(/Pawnstorm/.test(await page.textContent('#levelBadge')), `${label}: badge shows frozen bot`);
    page.once('dialog', (d) => d.accept());
    await page.click('#resignBtn');
    await page.waitForSelector('#over:not([hidden])');
    await page.click('#overReviewBtn');
    await page.waitForFunction(() => /Accuracy/.test(document.querySelector('#rvAcc')?.textContent || ''), null, { timeout: 60000 });
    ok(true, `${label}: game review completes`);
    await page.goBack(); await page.waitForURL(B);
    ok(true, `${label}: back returns to homepage`);
    // The hero jumps to the live board. Its heading links to the full puzzle page.
    await page.locator('a[href="#daily"]').click();
    await page.waitForURL(B + '#daily');
    await page.waitForSelector('#hintBtn:enabled');
    ok(await page.locator('#dailyBoard .sq').count() === 64, `${label}: daily board ready on the homepage`);
    await page.getByRole('button', { name: 'Hint', exact: true }).click();
    await page.waitForSelector('#dailyBoard .sq.hint');
    await page.getByRole('heading', { name: /daily puzzle/i }).getByRole('link').click();
    await page.waitForURL(/puzzles\.html#daily/);
    await page.waitForSelector('#puzzleApp .sq', { timeout: 30000 });
    ok(true, `${label}: daily puzzle loads at ${page.url().replace(B, '')}`);
    // Home -> contract
    await page.goto(B);
    await page.getByRole('link', { name: /play contract/i }).click();
    await page.waitForURL(/contract=daily/);
    await page.waitForSelector('#contract:not([hidden])', { timeout: 30000 });
    await page.waitForSelector('#enginePill.ready', { timeout: 60000 });
    ok(!(await page.textContent('#levelBadge')).includes('Rated'), `${label}: contract game is casual`);
    if (label === 'phone') { await tap('.sq[data-sq="d2"]'); await tap('.sq[data-sq="d4"]'); }
    else { await page.click('.sq[data-sq="d2"]'); await page.click('.sq[data-sq="d4"]'); }
    await page.waitForFunction(() => document.querySelectorAll('#moves .m')[1]?.textContent.trim(), null, { timeout: 30000 });
    page.once('dialog', (d) => d.accept());
    await page.click('#resignBtn');
    await page.waitForSelector('#overContract:not([hidden])');
    const title = await page.textContent('#overTitle'), con = await page.textContent('#overContract');
    ok(title === 'NAGS wins' && /fail|lost/i.test(con), `${label}: contract result separate from game result ("${title}" / "${con.trim().slice(0, 70)}…")`);
    await page.screenshot({ path: `${path.dirname(__filename)}/e2e-${label}-contract.png` });
    // Direct links
    for (const u of ['play.html?bot=max', 'puzzles.html', 'challenges.html', 'admin.html']) {
      const r = await page.goto(B + u); ok(r.status() === 200, `${label}: direct link ${u}`);
    }
    const keys = await page.evaluate(() => Object.keys(localStorage));
    ok(!keys.includes('nags.player'), `${label}: no player created (${keys.join(',')})`);
    ok(errs.length === 0, `${label}: no page errors ${errs.join(' | ')}`);
    await ctx.close();
  }
  out.push(`leaderboard requests blocked: ${apiHits.length} (all GETs/aborted, none reached production)`);
  console.log(out.join('\n'));
  await browser.close(); process.exit();
})();
