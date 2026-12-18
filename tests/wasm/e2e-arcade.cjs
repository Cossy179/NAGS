// Local worker/preview.sh only. Solve the whole route as a guest, through the UI.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const origin = 'http://127.0.0.1:3000';
const home = origin + '/NAGS/';

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  try {
    const page = await browser.newPage({ hasTouch: true, reducedMotion: 'reduce' });
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.setDefaultTimeout(12000);
    await page.route('**/*', route =>
      new URL(route.request().url()).origin === origin ? route.continue() : route.abort()
    );
    const cell = page.locator('.arc-field > button');
    async function play(...indices) {
      for (const i of indices) await cell.nth(i).tap();
    }
    async function room(name, width, height) {
      await page.setViewportSize({ width, height });
      await page.getByRole('dialog', { name }).waitFor();
      assert.ok(await page.locator('#nightArcade').evaluate(d => d.scrollWidth <= d.clientWidth),
        name + ' fits horizontally');
      const box = await cell.first().boundingBox();
      assert.ok(box.width >= 43.9 && box.height >= 43.9, name + ' has usable touch targets');
    }
    async function cleared(count) {
      assert.ok(await page.isVisible('#nightArcade.cleared'));
      assert.equal(await page.textContent('#arcCount'), count + ' / 7 stamps');
      assert.equal(await page.isVisible('#arcTheme'), count === 7);
      if (count < 7) await page.click('#arcNext');
    }
    await page.goto(home);
    await page.waitForSelector('#arcadeCoin');
    assert.equal(await page.locator('#nightArcade').count(), 0);
    await page.keyboard.type('ARCADE');
    await room('Knight shift', 320, 568);
    await page.click('#nightArcade summary');
    assert.equal(await page.locator('#nightArcade nav a').count(), 7);
    await page.click('#nightArcade nav [aria-current]');
    await play(4); // Cannot teleport to the goal.
    assert.equal(await page.textContent('#arcStatus'), '4 jumps left');
    await play(11, 20, 11, 20);
    await page.click('#arcReset');
    await play(11, 2, 13, 4);
    await cleared(1);

    await room('Double agent', 768, 768);
    await page.waitForSelector('#enginePill.ready');
    await page.keyboard.press('Escape');
    await page.focus('#joinName');
    await page.keyboard.type('arcade');
    assert.equal(await page.isVisible('#nightArcade[open]'), false);
    await page.tap('#arcadeCoin');
    await room('Double agent', 768, 768);
    await play(0);
    await cell.nth(7).focus();
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('Enter');
    assert.equal(await page.locator('#moves [data-ply]').count(), 0);
    await cleared(2);

    await room('Royal truce', 375, 667);
    await play(1, 2);
    assert.match(await page.textContent('#arcStatus'), /under attack/);
    await play(7, 8, 14);
    await cleared(3);

    await room('Safecracker', 320, 568);
    await play(0, 0, 0);
    assert.match(await page.textContent('#arcStatus'), /rejected/);
    await page.keyboard.type('539');
    await cleared(4);

    await room('Impostor', 568, 320);
    for (const piece of ['bQ', 'wP', 'bK']) {
      await cell.filter({ has: page.locator('img[src$="' + piece + '.svg"]') }).tap();
    }
    await cleared(5);

    await room('Afterimage', 390, 844);
    const stars = await cell.evaluateAll(tiles => tiles.flatMap((t, i) => t.classList.contains('star') ? [i] : []));
    assert.equal(stars.length, 4);
    await page.tap('#arcAction');
    assert.equal(await page.locator('.arc-field .star').count(), 0);
    await play(...stars);
    await cleared(6);

    await room('Twins', 1366, 768);
    const pairs = {};
    for (let i = 0; i < 8; i++) {
      await play(i);
      const src = await cell.nth(i).locator('img').getAttribute('src');
      const piece = src.match(/([KNRB])\.svg$/)[1];
      (pairs[piece] ??= []).push(i);
    }
    for (const pair of Object.values(pairs)) await play(...pair);
    await cleared(7);
    await page.click('#arcTheme');
    await page.click('#nightArcade summary');
    await page.click('#nightArcade nav a[href="./#arcade"]');
    await room('Knight shift', 1024, 768);
    assert.ok(await page.isVisible('body.aurora'));
    assert.equal(await page.textContent('#arcCount'), '7 / 7 stamps');
    await page.goto(home + 'play.html');
    await page.waitForSelector('body.aurora #enginePill.ready');
    const squareColour = () => page.evaluate(() => getComputedStyle(document.body).getPropertyValue('--sq-light').trim());
    assert.equal(await squareColour(), '#c2f7e5');
    await page.click('[data-t="ocean"]');
    assert.equal(await squareColour(), '#dfe6ee', 'board preferences still work with Aurora on');
    await page.tap('#arcadeCoin');
    await page.click('#arcTheme');
    await page.reload();
    await page.waitForSelector('#arcadeCoin');
    assert.equal(await page.isVisible('body.aurora'), false);
    assert.equal(await page.isVisible('#nightArcade[open]'), false);
    // Storage denial should still allow play and must not claim a permanent stamp.
    await page.addInitScript(() => {
      const setItem = Storage.prototype.setItem;
      Storage.prototype.setItem = function (key, value) {
        if (key.startsWith('nags.arcade.')) throw new Error('Storage denied');
        return setItem.call(this, key, value);
      };
    });
    await page.evaluate(() => localStorage.removeItem('nags.arcade.stamp.index'));
    await page.goto(home + '#arcade');
    await room('Knight shift', 1024, 768);
    await play(11, 2, 13, 4);
    assert.match(await page.textContent('#arcReward'), /Storage unavailable/);
    await page.reload();
    await page.tap('#arcadeCoin');
    await room('Knight shift', 1024, 768);
    assert.equal(await page.textContent('#arcCount'), '6 / 7 stamps');
    assert.deepEqual(errors, []);
    console.log('Night Arcade passed all seven games, map, keyboard, touch and Aurora.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
