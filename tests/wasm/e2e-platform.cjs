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
    await p.click('#matches button');
    await p.click('#back');
    assert.match(await p.textContent('#ply'), /e4/);
    await p.click('#closeReplay');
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
    await phone.click('#logout');
    await phone.waitForSelector('#loginTab');
    assert.ok(!(await phone.evaluate(() => localStorage.getItem('nags.player'))));
    assert.deepEqual(errors, []);
    console.log('Guest save, PNG, replay, puzzle sync, mobile sign-in and logout passed.');
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
