// Exercise the actual WASM game and both puzzle views on worker/preview.sh.
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const origin = 'http://127.0.0.1:3000';
const sizes = [
  [768, 768], [1024, 1024], [1280, 1024], [1440, 900], [800, 600],
  [640, 640], [320, 320], [320, 568], [568, 320], [390, 844], [844, 390],
];

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  try {
    const page = await browser.newPage({ reducedMotion: 'reduce', hasTouch: true });
    await page.route('**/*', route =>
      new URL(route.request().url()).origin === origin ? route.continue() : route.abort()
    );
    for (const path of ['play.html', 'puzzles.html', 'index.html']) {
      // Load at a square size, then resize the same game through both orientations.
      await page.setViewportSize({ width: 768, height: 768 });
      await page.goto(origin + '/NAGS/' + path);
      await page.waitForSelector('.board .pc');
      if (path === 'play.html') await page.waitForSelector('#enginePill.ready');
      await page.evaluate(() => document.fonts.ready);

      for (const [width, height] of sizes) {
        await page.setViewportSize({ width, height });
        const result = await page.locator('.board').evaluate(async (board, daily) => {
          const afterPaint = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
          // Viewport units can still reflect the previous size when setViewportSize resolves.
          // Let the new layout paint before choosing the scroll position.
          await afterPaint();
          if (daily) board.scrollIntoView({ block: 'center', behavior: 'instant' });
          else window.scrollTo(0, 0);
          await afterPaint();
          const rect = board.getBoundingClientRect();
          const squares = [...board.querySelectorAll('.sq')];
          const reachable = squares.filter(square => {
            const box = square.getBoundingClientRect();
            return square.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2));
          });
          return {
            width: rect.width, height: rect.height, top: rect.top, bottom: rect.bottom,
            overflow: document.body.scrollWidth - innerWidth,
            reachable: reachable.length, pieces: board.querySelectorAll('.pc').length,
          };
        }, path === 'index.html');
        const message = path + ' ' + width + 'x' + height + ' ' + JSON.stringify(result);
        assert.ok(result.width >= 192 && Math.abs(result.height - result.width) < 1, message);
        assert.ok(result.top >= 0 && result.bottom <= height && result.overflow <= 0, message);
        assert.equal(result.reachable, 64, message);
        if (path === 'play.html') assert.equal(result.pieces, 32, message);
      }
      if (path === 'play.html') {
        await page.tap('[data-sq="e2"]');
        await page.tap('[data-sq="e4"]');
        await page.waitForSelector('#moves [data-ply="2"]', { state: 'attached' });
        await page.setViewportSize({ width: 768, height: 768 });
        assert.equal(await page.textContent('#moves [data-ply="1"]'), 'e4');
      }
      console.log(path + ' passed at ' + sizes.length + ' sizes');
    }
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
