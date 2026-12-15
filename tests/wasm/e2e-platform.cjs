// Run against worker/preview.sh only. Block external requests, including the live API.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const { randomBytes } = require('node:crypto');
const root = 'http://127.0.0.1:3000/NAGS/';

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  const errors = [];
  async function create(width) {
    const page = await browser.newPage({ viewport: { width, height: 860 }, reducedMotion: 'reduce' });
    await page.route('**/*', (route) =>
      route.request().url().startsWith('http://127.0.0.1:3000/') ? route.continue() : route.abort()
    );
    page.setDefaultTimeout(10000);
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('response', (res) => {
      if (res.status() >= 400) errors.push(res.status() + ' ' + new URL(res.url()).pathname);
    });
    page.on('dialog', (d) => d.accept());
    return page;
  }
  async function checkReplay(page) {
    await page.click('#matches button');
    await page.waitForSelector('#replay[open] .sq');
    const layout = await page.evaluate(() => {
      const board = document.querySelector('#replayBoard .board').getBoundingClientRect();
      const controls = document.querySelector('#replay .transport').getBoundingClientRect();
      const squares = [...document.querySelectorAll('#replayBoard .sq')];
      const colours = squares.map((el) => getComputedStyle(el).backgroundColor);
      return {
        count: squares.length,
        colours: new Set(colours).size,
        light: colours.filter((colour) => colour === colours[0]).length,
        fits: squares.every((el) => {
          const box = el.getBoundingClientRect();
          return (
            box.top >= board.top - 1 &&
            box.left >= board.left - 1 &&
            box.right <= board.right + 1 &&
            box.bottom <= board.bottom + 1 &&
            Math.abs(box.width - box.height) < 1
          );
        }),
        controls:
          (controls.top > board.bottom || controls.left > board.right) &&
          board.top >= 0 && board.bottom <= innerHeight &&
          controls.bottom <= innerHeight &&
          controls.left >= 0 &&
          controls.right <= innerWidth,
      };
    });
    assert.deepEqual(
      layout,
      { count: 64, colours: 2, light: 32, fits: true, controls: true },
      'Replay layout at ' + page.viewportSize().width
    );
    await page.click('#back');
    assert.match(await page.textContent('#ply'), /e4/);
    await page.keyboard.press('ArrowLeft');
    assert.ok(await page.isDisabled('#back'));
    await page.click('#forward');
    assert.match(await page.textContent('#ply'), /e4/);
    await page.click('#closeReplay');
    await page.waitForSelector('#replayBoard .sq', { state: 'detached' });
  }
  try {
    const p = await create(1366);
    await p.goto(root + 'challenge.html');
    await p.locator('#choices button').first().click();
    await p.click('#accept');
    await p.waitForSelector('#enginePill.ready');
    for (const sq of ['e2', 'e4']) await p.click('[data-sq=' + sq + ']');
    await p.waitForFunction(() => document.querySelectorAll('#moves .m')[1]?.textContent.trim());
    assert.ok((await p.isDisabled('#undoBtn')) && (await p.isDisabled('#hintBtn')));
    await p.click('#resignBtn');
    const [download] = await Promise.all([p.waitForEvent('download'), p.click('#cardResult')]);
    assert.equal(download.suggestedFilename(), 'NAGS-result.png');
    await p.click('#saveResult');
    await p.waitForSelector('#guestOption');
    assert.ok(await p.isChecked('#bring'));
    assert.ok(!(await p.isChecked('#measure')));
    const name = 'Player' + randomBytes(4).toString('hex');
    await p.fill('#nickname', name);
    await p.click('#register button');
    await p.waitForSelector('#newKey');
    const key = await p.textContent('#newKey');
    assert.equal(key.length, 48);
    await p.click('#saved');
    await checkReplay(p);
    assert.ok(!(await p.evaluate(() => localStorage.getItem('nags.visitor'))));
    await p.goto(root + 'puzzles.html#00Hut');
    await p.waitForFunction(() => document.querySelector('#status').textContent.includes('Your move'));
    const synced = p.waitForResponse(
      (r) => r.url().endsWith('/api/platform/progress') && r.request().method() === 'POST' && r.ok()
    );
    for (const square of ['a5', 'c3']) await p.click('[data-sq=' + square + ']');
    await synced;
    assert.match(await p.textContent('#stats'), /Solved 1\/100/);

    const phone = await create(390);
    await phone.goto(root + 'account.html');
    await phone.click('#loginTab');
    await phone.fill('#loginKey', key);
    await phone.click('#login button');
    await phone.waitForSelector('#matches button');
    assert.equal(await phone.textContent('#name'), name);
    assert.match(await phone.textContent('#matches'), /Pawnstorm/);
    assert.match(await phone.textContent('#awards'), /Puzzle solver · 1\/100/);
    assert.ok(await phone.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await checkReplay(phone);
    for (const [width, height] of [[844, 390], [568, 320], [320, 568]]) {
      await phone.setViewportSize({ width, height });
      await checkReplay(phone);
    }
    await phone.click('#logout');
    await phone.waitForSelector('#loginTab');
    assert.ok(!(await phone.evaluate(() => localStorage.getItem('nags.player'))));
    // No signup POST should be possible while the Worker is unavailable.
    await phone.route(
      '**/api/platform/community',
      (route) =>
        route.fulfill({
          status: 404,
          json: { error: 'not found' },
        }),
      { times: 1 }
    );
    await phone.goto(root + 'account.html');
    await phone.waitForSelector('#unavailable');
    assert.ok(await phone.isHidden('#register'));
    assert.ok(await phone.isHidden('#login'));
    assert.ok(await phone.isHidden('#founders'));
    assert.deepEqual(errors.splice(0), ['404 /api/platform/community']);
    await phone.click('#retry');
    await phone.waitForSelector('#register');
    assert.ok(await phone.isHidden('#providers'));
    await phone.goto(root + 'play.html');
    const nickname = 'Legacy' + randomBytes(4).toString('hex');
    await phone.fill('#joinName', nickname);
    await phone.click('#joinForm button');
    await phone.waitForSelector('#ratedToggle');
    const legacyId = await phone.evaluate(() => JSON.parse(localStorage.getItem('nags.player')).id);
    await phone.click('#profile a');
    await phone.waitForSelector('#register');
    assert.equal(await phone.inputValue('#nickname'), nickname);
    assert.ok(!(await phone.isEditable('#nickname')));
    await phone.click('#register button');
    await phone.click('#saved');
    await phone.waitForSelector('#stats strong');
    assert.equal(await phone.evaluate(() => JSON.parse(localStorage.getItem('nags.player')).id), legacyId);
    assert.deepEqual(errors, []);
    console.log(
      'Guest save, PNG, replay, puzzle sync, mobile sign-in, logout, Worker outage and nickname upgrade passed.'
    );
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
