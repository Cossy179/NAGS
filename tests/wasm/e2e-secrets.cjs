// Run only against worker/preview.sh. Test a real engine move, not a simulated reply.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const origin = 'http://127.0.0.1:3000';
const sequence = ['ArrowUp', 'ArrowUp', 'ArrowDown', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ArrowLeft', 'ArrowRight', 'b', 'a'];

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  try {
    const page = await browser.newPage({ viewport: { width: 768, height: 768 }, hasTouch: true });
    const errors = [];
    page.setDefaultTimeout(20000);
    page.on('pageerror', error => errors.push(error.message));
    page.on('dialog', dialog => dialog.accept());
    await page.route('**/*', route =>
      new URL(route.request().url()).origin === origin ? route.continue() : route.abort()
    );
    // Observe UCI commands without changing the engine, clock or search results.
    await page.addInitScript(() => {
      window.commands = [];
      const send = Worker.prototype.postMessage;
      Worker.prototype.postMessage = function (...args) {
        window.commands.push(args[0]);
        return send.apply(this, args);
      };
    });
    async function load(query = '') {
      await page.goto(origin + '/NAGS/play.html' + query);
      await page.waitForSelector('#enginePill.ready');
    }
    async function code() {
      for (const key of sequence) await page.keyboard.press(key);
    }
    const open = () => page.isVisible('#summon[open]');
    await load('?bot=max');
    assert.equal(await page.locator('#bots button').count(), 5);
    await page.focus('#joinName');
    await code();
    assert.ok(!(await open()), 'ignore keys in text inputs');
    await page.locator('#joinName').blur();
    await page.keyboard.type('matrix');
    await page.waitForSelector('body[data-secret="matrix"]');
    await page.keyboard.type('midnight');
    await page.waitForSelector('body[data-secret="midnight"]');
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#scenery').count(), 0);

    await code();
    assert.ok(await open());
    await page.keyboard.press('Escape');
    assert.ok(!(await open()));
    await code();
    await page.click('[data-side="w"]');
    await page.waitForSelector('body.abyss #whisper');
    await page.click('[data-sq="e2"]');
    await page.click('[data-sq="e4"]');
    const first = await page.textContent('#whisper');
    assert.ok(first && first !== 'The board has a ninth rank.');
    assert.ok(await page.evaluate(() => window.commands.includes('go movetime 6660')));
    assert.ok(await page.isEnabled('#undoBtn'));
    await page.waitForSelector('#moves [data-ply="2"]', { state: 'attached' });
    const reply = await page.textContent('#whisper');
    assert.ok(reply && reply !== first);
    assert.equal(await page.textContent('#moves [data-ply="1"]'), 'e4');
    await page.uncheck('#glitches');
    await page.click('#crest');
    assert.equal(await page.locator('body.distorted').count(), 0);
    await page.click('#undoBtn');
    assert.equal(await page.locator('#moves [data-ply]').count(), 0);
    await page.click('#banish');
    assert.ok(await page.isVisible('#bots [data-bot="max"].on'));
    await page.click('[data-sq="e2"]');
    await page.click('[data-sq="e4"]');
    assert.ok(await page.evaluate(() => window.commands.includes('go movetime 2500')));
    await code();
    assert.ok(!(await open()), 'cannot interrupt an existing game');

    // Simulate an existing rated preference without creating a user.
    let ratedRequests = 0;
    await page.route(origin + '/api/me', route => route.fulfill({ json: {} }));
    await page.route(origin + '/api/games', route => { ratedRequests++; return route.abort(); });
    await page.evaluate(() => localStorage.setItem('nags.player', JSON.stringify({ name: 'Local', id: 'test', key: 'test' })));
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await load();
    assert.ok(await page.isVisible('#levels'));
    for (let i = 0; i < 6; i++) await page.tap('#crest');
    assert.ok(await open());
    assert.ok(!(await page.isChecked('#summonEffects')));
    await page.click('[data-side="b"]');
    assert.ok(await page.evaluate(() => window.commands.includes('go movetime 6660')));
    assert.equal(await page.locator('body.distorted').count(), 0);
    await page.waitForSelector('#moves [data-ply="1"]', { state: 'attached' });
    for (const [width, height] of [[320, 320], [320, 568], [568, 320], [844, 390], [1024, 768]]) {
      await page.setViewportSize({ width, height });
      const playable = await page.evaluate(async () => {
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        window.scrollTo(0, 0);
        document.getElementById('crest').click();
        const voice = document.getElementById('whisper').getBoundingClientRect();
        const squares = [...document.querySelectorAll('#board .sq')];
        return document.body.scrollWidth <= innerWidth && voice.height > 0 && voice.top >= 0 && voice.bottom <= innerHeight &&
          squares.length === 64 && squares.every(square => {
            const box = square.getBoundingClientRect();
            return square.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2));
          });
      });
      assert.ok(playable, 'Board and speech at ' + width + 'x' + height);
    }
    await page.click('#resignBtn');
    await page.waitForSelector('#over');
    assert.equal(await page.textContent('#overTitle'), 'Abaddon wins');
    assert.equal(ratedRequests, 0);
    await page.click('#reviewBtn');
    await page.click('#banish');
    assert.ok(await page.isVisible('#levels'), 'restore the existing rated preference');
    for (const query of ['?contract=daily', '?challenge=1']) {
      await load(query);
      await code();
      assert.ok(!(await open()), 'blocked in ' + query);
    }
    assert.deepEqual(errors, []);
    console.log('Hidden opponent, speech, time budgets, touch, keyboard, themes and responsive boards passed.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
