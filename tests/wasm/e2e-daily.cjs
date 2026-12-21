// Play out a real daily in Puzzles, then blunder and finish with help on a stale Home tab.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const root = 'http://127.0.0.1:3000/NAGS/';
(async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH});
  try {
    const context = await browser.newContext({hasTouch:true,reducedMotion:'reduce'});
    context.setDefaultTimeout(10000);
    await context.route('**/*',r => r.request().url().startsWith(new URL(root).origin) ? r.continue() : r.abort());
    const date = new Date(21046 * 86400000); // daily puzzle 001wR
    await context.clock.setFixedTime(date);
    const home = await context.newPage();
    await home.goto(root);
    await home.waitForSelector('#hintBtn:enabled');
    const daily = await context.newPage();
    await daily.goto(root+'puzzles.html#daily');
    async function move(p,uci) {
      for (const sq of [uci.slice(0,2),uci.slice(2)]) await p.tap('[data-sq="'+sq+'"]');
    }
    for (const uci of ['b4a5','c4d6','a5d8']) {
      await daily.locator('#status').filter({hasText:/Your move/}).waitFor();
      await move(daily,uci);
    }
    await daily.waitForSelector('#dailyLink.done');
    const start = await home.getAttribute('[data-sq="b4"]','aria-label');
    await move(home,'b4b3');
    await home.locator('#puzzleStatus').filter({hasText:/Not quite/}).waitFor();
    // Then finish with help on Home: still not a reason to drop the solve or streak.
    await home.waitForSelector(`[data-sq="b4"][aria-label="${start}"]`);
    for (const uci of ['b4a5','c4d6','a5d8']) {
      await move(home,uci);
      await home.locator('#puzzleStatus').filter({hasText:/Your move again|Solved with help/}).waitFor();
    }
    // Wait for queued writes in either tab, then verify the persisted result.
    const progress = await home.evaluate(()=>navigator.locks.request('nags.puzzles.progress',
      ()=>JSON.parse(localStorage.getItem('nags.puzzles.progress'))));
    assert.equal(progress.solved['001wR'],'clean');
    assert.equal(progress.daily[date.toISOString().slice(0,10)],true);
    assert.equal(progress.streak,1);
    await home.reload();
    await home.waitForSelector('#puzzleNext');
    console.log('A wrong move and an assisted finish on Home preserve the daily solve and streak from Puzzles.');
  } finally { await browser.close(); }
})();
