// The admin panel, signed in and full of made-up data. Start its own preview first:
//
//   export ADMIN_TOKEN=$(openssl rand -hex 24)
//   SAMPLE=busy PORT=3001 worker/preview.sh
//
// Decisions are taken for real in that throwaway database, so this never runs
// against another machine.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const token = process.env.ADMIN_TOKEN, origin = process.env.ADMIN_ORIGIN ?? 'http://127.0.0.1:3001';
assert.equal(new URL(origin).hostname, '127.0.0.1', 'Local previews only');
assert.ok(token?.length >= 32, 'Set ADMIN_TOKEN to the one the preview was started with');

const VIEWS = ['overview', 'players', 'games', 'visitors', 'fair', 'log'];
const count = (n) => new Intl.NumberFormat('en-GB').format(n);
const all = (t) => t.rated + t.casual + t.rapid;
async function ask(path) {
  const res = await fetch(`${origin}/api/admin/${path}`, { headers: { Authorization: 'Admin ' + token } });
  assert.equal(res.status, 200, path);
  return res.json();
}

(async () => {
  // Playwright hides scrollbars. On most computers they take up room, so show them.
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, ignoreDefaultArgs: ['--hide-scrollbars'] });
  const errors = [];
  // `expected` lists answers a step causes on purpose.
  async function open({ width = 1440, height = 900, signedIn = true, expected = [], setup } = {}) {
    const phone = width < 700;
    const context = await browser.newContext({ viewport: { width, height }, isMobile: phone, hasTouch: phone, reducedMotion: 'reduce' });
    const page = await context.newPage();
    page.setDefaultTimeout(15000);
    page.sent = [];
    page.on('request', (r) => { if (r.url().includes('/api/admin/')) page.sent.push({ path: r.url().split('/api/admin/')[1], auth: r.headers().authorization }); });
    page.on('pageerror', (err) => errors.push(err.message));
    page.on('response', (r) => { if (r.status() >= 400 && !expected.includes(r.status())) errors.push(`${r.status()} ${r.url()}`); });
    page.on('console', (m) => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()); });
    await page.route('**/*', (r) => (r.request().url().startsWith(origin + '/') ? r.continue() : r.abort()));
    await setup?.(page);
    if (signedIn) await page.addInitScript((t) => sessionStorage.setItem('nags.adminToken', t), token);
    await page.goto(origin + '/NAGS/admin.html');
    if (signedIn) await settled(page);
    return page;
  }
  const settled = (page) => page.waitForFunction(() => document.querySelector('#view').firstChild && !document.body.classList.contains('busy'));
  async function visit(page, view) {
    await page.evaluate((hash) => { location.hash = hash; }, view);
    await page.waitForFunction((v) => document.querySelector(`#nav [href="#${v}"]`).ariaCurrent === 'page', view);
    await settled(page);
  }
  // Nothing half-finished on screen: no stray values, no empty charts, nothing off the side.
  async function sound(page, where) {
    const found = await page.evaluate(async () => {
      await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
      return { text: document.body.innerText.match(/NaN|undefined|\bnull\b|Infinity|\[object|1970/)?.[0], blank: [...document.querySelectorAll('.plot')].filter((n) => !n.querySelector('svg > *')).length,
        wide: document.documentElement.scrollWidth - document.documentElement.clientWidth, spill: [...document.querySelectorAll('.data')].filter((n) => !n.closest('.scroll') && (n.offsetWidth > n.parentElement.clientWidth + 1 || [...n.querySelectorAll('th, td')].some((c) => c.scrollWidth > c.clientWidth + 1))).map((n) => n.closest('.card, .sheet').querySelector('h2, h3').innerText), title: document.querySelector('#view h2')?.innerText };
    });
    assert.equal(found.text, undefined, where + ' shows a stray value');
    assert.equal(found.blank, 0, where + ' has an empty chart');
    assert.ok(found.wide <= 0, `${where} is ${found.wide}px too wide`);
    assert.deepEqual(found.spill, [], where + ' has a table that sticks out of its card');
    assert.ok(found.title, where + ' has a headline');
  }
  const tidy = (text) => text.replace(/\s+/g, ' ').trim();

  async function signIn() {
    // Turned away here and not by the server, which would lock the preview after five runs.
    const wrong = 'Admin not-the-token', refuse = (r) => (r.request().headers().authorization === wrong ? r.fulfill({ status: 401, json: { error: 'invalid admin token' } }) : r.fallback());
    const page = await open({ signedIn: false, expected: [401], setup: (p) => p.route('**/api/admin/**', refuse) });
    assert.ok(await page.isHidden('#panel'));
    assert.deepEqual(page.sent, [], 'nothing is asked before a token is entered');
    assert.equal(await page.evaluate(() => document.documentElement.scrollHeight - innerHeight), 0, 'the sign-in page fits the window');
    await page.fill('#token', 'not-the-token');
    await page.click('#signinForm button');
    await page.getByText('That token was rejected.').waitFor();
    assert.equal(page.sent.length, 1, 'a wrong token is only tried once');
    assert.equal(await page.evaluate(() => sessionStorage.getItem('nags.adminToken')), null);
    await page.keyboard.type(token); // the rejected one is selected, so typing replaces it
    await page.keyboard.press('Enter');
    await settled(page);
    assert.ok(await page.isHidden('#signin'));
    assert.equal(await page.inputValue('#token'), '');
    await page.reload(); // stays signed in for this tab
    await settled(page);
    await page.click('#signoutBtn');
    assert.ok(await page.isVisible('#signin') && await page.isHidden('#panel'));
    assert.equal(await page.evaluate(() => sessionStorage.getItem('nags.adminToken')), null);
    assert.equal(await page.locator('#view > *').count(), 0, 'nothing is left on the page after signing out');
    const before = page.sent.length;
    await page.evaluate(() => { location.hash = 'players'; document.dispatchEvent(new Event('visibilitychange')); });
    await page.waitForTimeout(300);
    assert.equal(page.sent.length, before, 'a signed-out page asks for nothing');
    await page.context().close();
  }

  async function everyView(width, height) {
    const page = await open({ width, height });
    for (const view of VIEWS) {
      await visit(page, view);
      await sound(page, `${view} at ${width}px`);
    }
    await visit(page, 'fair');
    await page.locator('#cases tbody tr').first().click();
    await page.waitForSelector('#sheet .replay .pc');
    const box = await page.evaluate(async () => {
      await Promise.all(document.querySelector('#sheet').getAnimations().map((a) => a.finished));
      const room = document.querySelector('.stage').getBoundingClientRect().right, sheet = document.querySelector('#sheet'), at = sheet.getBoundingClientRect(), note = sheet.querySelector('textarea');
      note.value = '';
      return { left: at.left, over: at.right - room, wide: sheet.scrollWidth - sheet.clientWidth, foot: sheet.querySelector('.decide').getBoundingClientRect().bottom - innerHeight, note: note.scrollHeight - note.clientHeight, from: scrollY };
    });
    assert.ok(box.left >= 0 && box.over <= 0 && box.wide <= 0, `an open game fits at ${width}px`);
    assert.ok(box.foot <= 1, `the decision stays on screen at ${width}px`);
    assert.equal(box.note, 0, `an empty note has nothing to scroll at ${width}px`);
    if (box.left > 100) {
      await page.mouse.move(50, height - 200);
      await page.mouse.wheel(0, 600);
      await page.waitForTimeout(200);
      assert.equal(await page.evaluate(() => scrollY), box.from, 'the page behind an open game stays put');
    }
    await page.context().close();
  }

  async function numbers() {
    const page = await open();
    for (const [days, name] of [['7', '7 days'], ['84', '12 weeks'], ['364', '52 weeks'], ['all', 'All time'], ['28', '28 days']]) {
      await page.locator('#range label').filter({ hasText: name }).click();
      await settled(page);
      const { totals: { now }, series, before } = await ask('analytics?days=' + days);
      assert.equal(tidy(await page.locator('#view h2').innerText()), `${count(all(now))} games from ${count(now.active)} players.`, name);
      assert.deepEqual(await page.locator('.figtabs strong').allInnerTexts(), [all(now), now.active, now.back, now.players, now.profiles].map(count), name);
      await sound(page, name);
      // The table behind the chart adds up to the figure above it.
      await page.locator('#figure .swap').click();
      const column = async (n) => (await page.locator(`#figure tbody td:nth-child(${n})`).allInnerTexts()).map((t) => Number(t.replace(/,/g, '')));
      const newestFirst = (s) => s.rated.map((_, i) => s.rated[i] + s.casual[i] + s.rapid[i]).reverse();
      assert.deepEqual(await column(2), newestFirst(series), name);
      assert.equal((await column(2)).reduce((a, b) => a + b, 0), all(now), name);
      assert.deepEqual(await column(3), before ? newestFirst(before) : [], name + ', the period before');
    }
    // Arrow keys move between figures, then read the chart out one bar at a time.
    await page.locator('.figtabs [aria-selected=true]').focus();
    await page.keyboard.press('ArrowRight');
    assert.equal(await page.locator('#figure h3').innerText(), 'Active players per day');
    await page.locator('#figure .plot svg').waitFor();
    await page.locator('#figure .plot').focus();
    await page.keyboard.press('End');
    const { series } = await ask('analytics?days=28');
    assert.match(await page.locator('.tip').innerText(), new RegExp(`${series.active.at(-1)}\\s*players`));
    await page.keyboard.press('ArrowLeft');
    assert.match(await page.locator('[role=status]').innerText(), new RegExp(`players ${series.active.at(-2)}\\b`));
    await page.keyboard.press('Escape');
    assert.ok(await page.locator('.tip').isHidden());
    await page.locator('.w7 .plot').first().hover();
    assert.match(await page.locator('.tip').innerText(), /day \d\d:00/);
    // A pointer can already be on a chart that has joined the page but isn't drawn yet.
    await page.evaluate(async () => {
      const { columns, lines, board } = await import('./admin-charts.js'), slots = [{ name: 'a', values: [1] }], series = [{ name: 'x', color: 'red', values: [1] }];
      for (const chart of [columns({ name: 'x', slots, series }), lines({ name: 'x', slots, series }), board({ name: 'x', values: Array(168).fill(0), unit: () => '' })]) {
        document.body.append(chart);
        chart.dispatchEvent(new PointerEvent('pointermove', { clientX: 5, clientY: 5 }));
        chart.dispatchEvent(new PointerEvent('pointerleave'));
        chart.dispatchEvent(new KeyboardEvent('keydown', { key: 'End' }));
        chart.remove();
      }
    });
    await page.context().close();
  }

  async function people() {
    const page = await open(), rows = page.locator('.card.w12 tbody tr');
    await visit(page, 'players');
    await page.locator('.skip-link').press('Enter');
    await settled(page);
    assert.deepEqual(await page.evaluate(() => [document.activeElement.id, document.querySelector('#where').innerText]), ['view', 'Players'], 'skipping the menu stays on the same view');
    const first = await rows.locator('th button').allInnerTexts();
    await page.getByRole('button', { name: 'Next' }).click();
    await page.getByText('26 to 50 of').waitFor();
    assert.equal(new Set([...first, ...await rows.locator('th button').allInnerTexts()]).size, 50, 'pages do not repeat anyone');
    await page.getByLabel('Sort players').selectOption('rating');
    await page.getByText('1 to 25 of').waitFor();
    const ratings = (await rows.locator('td:nth-child(2)').allInnerTexts()).map(Number);
    assert.deepEqual(ratings, [...ratings].sort((a, b) => b - a));
    const target = (await ask('players?sort=games')).players.find((p) => !p.banned);
    await page.getByLabel('Find a player').fill(target.name.toUpperCase());
    await page.waitForFunction((n) => document.querySelectorAll('.card.w12 tbody tr').length === n, (await ask('players?q=' + encodeURIComponent(target.name))).players.length);
    await rows.filter({ hasText: target.name }).first().click();
    const sheet = page.locator('#sheet');
    await sheet.getByRole('heading', { name: target.name }).waitFor();
    assert.match(tidy(await sheet.locator('.facts').innerText()), new RegExp(`rating ${target.elo} rated games ${target.rated}`));

    const banned = async () => (await ask('players/' + target.id)).banned;
    await sheet.getByRole('button', { name: 'Ban player', exact: true }).click();
    await page.locator('#ask').getByRole('button', { name: 'Cancel' }).click();
    assert.equal(await banned(), 0, 'cancelling a ban changes nothing');
    await sheet.getByRole('button', { name: 'Ban player', exact: true }).click();
    await page.locator('#ask').getByRole('button', { name: 'Ban player', exact: true }).click();
    await sheet.getByRole('button', { name: 'Unban player' }).waitFor();
    assert.equal(await banned(), 1);
    await sheet.getByRole('button', { name: 'Unban player' }).click();
    await page.locator('#ask').getByRole('button', { name: 'Unban player' }).click();
    await sheet.getByRole('button', { name: 'Ban player', exact: true }).waitFor();
    assert.equal(await banned(), 0);
    await page.keyboard.press('Escape');
    assert.ok(await sheet.isHidden());
    await page.context().close();
    return target;
  }

  async function decisions() {
    const page = await open(), sheet = page.locator('#sheet'), badge = page.locator('#waiting');
    await visit(page, 'fair');
    const { to_review, reports } = await ask('live'), { games: [game] } = await ask('games?status=flagged&limit=1');
    assert.ok(to_review && reports >= 2, 'Restart the preview: this sample has nothing left to decide');
    const waiting = (n) => page.waitForFunction((text) => document.querySelector('#waiting').textContent === text, String(n));
    await waiting(to_review + reports);
    await page.locator('#cases tbody button').first().press('Enter');
    await sheet.locator('.replay .pc').first().waitFor();
    assert.match(await sheet.locator('h2').innerText(), new RegExp('^' + game.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));

    // The board, the move list and the chart follow each other.
    const at = () => sheet.locator('.steps p').innerText(), total = Math.ceil(game.plies / 2);
    assert.equal(await at(), `Move ${total} of ${total}`);
    await sheet.getByRole('button', { name: 'First position' }).click();
    assert.equal(await at(), 'Start');
    assert.equal(await sheet.locator('.replay .pc').count(), 32);
    await sheet.getByRole('button', { name: 'Forward one move' }).click();
    assert.equal(await sheet.locator('.moves [aria-current]').count(), 1);
    assert.equal(await sheet.locator('.slot.now').count(), 1);

    const saved = async () => { const g = await ask('games/' + game.id); return [g.verdict, g.review_note]; };
    await sheet.getByLabel('Note').fill('<b>Too fast</b> on every move');
    await sheet.getByRole('button', { name: 'Cheating' }).click();
    await sheet.getByText('You ruled this cheating').waitFor();
    assert.deepEqual(await saved(), ['cheat', '<b>Too fast</b> on every move']);
    assert.equal(await sheet.getByLabel('Note').inputValue(), '<b>Too fast</b> on every move');
    await waiting(to_review + reports - 1);
    await sheet.getByRole('button', { name: 'Clean' }).click();
    await sheet.getByText('You ruled this clean').waitFor();
    await sheet.getByRole('button', { name: 'Clear' }).click();
    await sheet.getByText('Your decision.').waitFor();
    assert.equal((await saved())[0], null);
    await waiting(to_review + reports);
    await sheet.getByRole('button', { name: 'Close' }).click();
    // The button that opened the sheet has been redrawn since, so focus goes to the page.
    await page.waitForFunction(() => document.activeElement.id === 'view');

    const finished = page.locator('.report').filter({ has: page.getByRole('button', { name: 'Replay' }) });
    await finished.first().getByRole('button', { name: 'Replay' }).click();
    await sheet.getByRole('heading', { name: ' against ' }).waitFor();
    await page.keyboard.press('Escape');
    await finished.first().getByRole('button', { name: 'Void result' }).click();
    await page.locator('#ask').getByRole('button', { name: 'Cancel' }).click();
    assert.equal((await ask('rapid')).reports.length, reports, 'cancelling a void changes nothing');
    await finished.first().getByRole('button', { name: 'Void result' }).click();
    await page.locator('#ask').getByRole('button', { name: 'Void result' }).click();
    await waiting(to_review + reports - 1);
    await settled(page);
    page.sent = [];
    await page.locator('.report').getByRole('button', { name: 'Close report' }).first().click();
    await waiting(to_review + reports - 2);
    await settled(page);
    assert.equal(page.sent.filter((r) => r.path.startsWith('analytics')).length, 1, 'one decision reloads the numbers once');
    assert.equal((await ask('rapid')).reports.length, reports - 2);

    await visit(page, 'log');
    const log = tidy(await page.locator('#view').innerText());
    for (const line of [`Ruled a game by ${game.name} as cheating`, `Ruled a game by ${game.name} as clean`, `Cleared the decision on a game by ${game.name}`, 'Voided a human rapid result', 'Closed a human rapid report']) assert.ok(log.includes(line), line);
    assert.ok(await badge.isVisible());
    await page.context().close();
  }

  // The page is published separately, so it can be newer than the server.
  async function olderServer() {
    const page = await open({ expected: [404], setup: (p) => p.route(/\/api\/admin\/(analytics|live|players(\?|$))/, (r) => r.fulfill({ status: 404, json: { error: 'not found' } })) });
    const stats = await ask('stats');
    assert.equal(tidy(await page.locator('#view h2').innerText()), `${count(stats.games)} rated games from ${count(stats.players)} players.`);
    assert.match(await page.locator('#notice').innerText(), /newest server version/);
    for (const view of VIEWS) { await visit(page, view); await sound(page, view + ' on an older server'); }
    await visit(page, 'fair');
    assert.equal(await page.locator('#waiting').innerText(), String((stats.to_review ?? 0) + (await ask('rapid')).reports.length));
    await page.locator('#cases tbody tr').first().click();
    await page.locator('#sheet .replay .pc').first().waitFor();
    assert.ok(page.sent.filter((r) => r.path.startsWith('analytics')).length <= 2, 'an older server is not asked again and again');
    await page.context().close();
  }

  async function failure() {
    let broken = true;
    const page = await open({ expected: [500], setup: (p) => p.route(/\/api\/admin\/analytics/, (r) => (broken ? r.fulfill({ status: 500, json: { error: 'internal error' } }) : r.continue())), signedIn: false });
    await page.fill('#token', token);
    await page.keyboard.press('Enter');
    await page.getByText('internal error').waitFor();
    broken = false;
    await page.getByRole('button', { name: 'Try again' }).click();
    await settled(page);
    assert.ok(await page.isHidden('#notice'));
    await sound(page, 'after a failure');
    await page.context().close();
  }

  try {
    // Reading first, all at once. Then the parts that change things, one after the other.
    await signIn();
    await Promise.all([everyView(1440, 900), everyView(820, 1180), everyView(640, 900), everyView(360, 740), numbers(), olderServer(), failure()]);
    await people();
    await decisions();
    assert.deepEqual(errors, []);
    console.log('Admin panel signed in, matched the API in every range, and took and undid each decision.');
  } finally {
    await browser.close();
  }
})().catch((err) => { console.error(err); process.exitCode = 1; });
