// Run against worker/preview.sh. Use the actual WASM engine for lab replies.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const origin = 'http://127.0.0.1:3000';
const home = origin + '/NAGS/';

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  try {
    const page = await browser.newPage({hasTouch:true,reducedMotion:'reduce',viewport:{width:768,height:768}});
    const errors = [], rated = [];
    page.setDefaultTimeout(22000);
    page.on('pageerror', e => errors.push(e.message));
    await page.route('**/*', route => {
      const u = new URL(route.request().url());
      if (u.pathname === '/api/games') rated.push(u.pathname);
      return u.origin === origin ? route.continue() : route.abort();
    });
    await page.addInitScript(() => {
      window.searches = [];
      const send = Worker.prototype.postMessage;
      Worker.prototype.postMessage = function(...args) {
        if (String(args[0]).startsWith('go ')) window.searches.push(args[0]);
        return send.apply(this,args);
      };
    });
    const code = text => page.keyboard.type(text);
    const square = name => page.tap('[data-sq="'+name+'"]');
    const command = async text => {
      await page.fill('#fileCommand',text);
      await page.press('#fileCommand','Enter');
    };
    const lab = async mode => {
      await page.goto(home+'lab.html?mode='+mode);
      await page.waitForSelector('#launch');
      assert.equal(await page.locator('#labBoard .sq').count(),64);
      assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
      await page.tap('#launch');
    };
    await page.goto(home+'lab.html?mode=nemesis');
    await page.waitForSelector('#fileConsole[open]');
    assert.ok(await page.isHidden('#launch'));
    await page.goto(home);
    await page.waitForSelector('#fileTrigger');
    await code('```');
    await command('roast');
    const first = await page.textContent('#fileConsole pre');
    await page.locator('.file-actions button').first().click();
    assert.notEqual(await page.textContent('#fileConsole pre'),first);
    await command('cat boot.log');
    assert.match(await page.textContent('#fileConsole pre'),/01 \/ R/);
    await command('unlock wrong');
    assert.equal(await page.locator('a[href*="mode=nemesis"]').count(),0);
    await command('unlock rook65');
    await page.click('a[href*="mode=nemesis"]');
    await page.click('#launch');
    await square('e2'); await square('e4');
    await page.waitForFunction(()=>document.getElementById('labStatus').textContent === 'Your move.');
    assert.deepEqual(await page.evaluate(()=>window.searches),['go movetime 10000']);
    await page.click('#abort');
    await page.click('#launch');
    assert.equal(await page.textContent('#record'),'');
    await page.goto(home+'404.html');
    await square('g6'); await square('g7');
    assert.match(await page.textContent('#labStatus'),/03 \/ O/);
    await page.goto(home+'play.html');
    await page.waitForSelector('#enginePill.ready');
    await page.focus('#joinName');
    await code('root');
    assert.equal(await page.locator('#fileStats').count(),0);
    await page.locator('#joinName').blur();
    await code('breach');
    await page.waitForSelector('#fileConsole[open]');
    await page.keyboard.press('Escape');
    await code('reset');
    assert.equal(await page.locator('body[data-file]').count(),0);
    await code('root');
    for (let i=0;i<7;i++) await square('h8');
    assert.ok(await page.isVisible('#fileSquare'));
    await square('h2'); await square('h4');
    assert.match(await page.textContent('#fileNotice'),/car park/);
    await page.waitForFunction(()=>document.getElementById('fileStats').textContent.includes('nodes'));
    await page.setViewportSize({width:320,height:568});
    await page.goto(home+'account.html');
    await page.tap('#fileTrigger');
    await page.tap('#fileQuiet');
    assert.ok(await page.isVisible('body.files-quiet'));
    await page.tap('#fileQuiet');
    await command('bios');
    await page.goto(home+'play.html');
    await page.waitForSelector('body[data-file=bios] #enginePill.ready');
    await code('reset');
    assert.equal(await page.locator('body[data-file]').count(),0);
    for (const mode of ['fog','reverse','ghost','swarm','chaos','rush','cracks','blind','bullet']) {
      await lab(mode);
      if (mode==='fog') assert.equal(await page.locator('.pc[data-p^=b]:visible').count(),0);
      if (mode==='swarm') assert.equal(await page.locator('.pc[data-p=bp]').count(),24);
      if (mode==='blind') {
        await page.waitForSelector('.sq.masked');
        assert.equal(await page.locator('#labBoard .pc:visible').count(),0);
      }
      if (mode==='bullet') {
        await page.waitForSelector('#launch');
        assert.match(await page.textContent('#labStatus'),/Time expired/);
      } else {
        await page.waitForFunction(()=>document.getElementById('labStatus').textContent.startsWith('Your move'));
        if (mode==='chaos') {
          for (const sq of ['b1','g1','e2','b2','g2']) {
            await square(sq);
            if (await page.locator('.sq.tgt').count()) break;
          }
          await page.locator('.sq.tgt').first().tap();
        } else { await square('e2'); await square('e4'); }
        await page.waitForFunction(()=>/Your move|Capture required/.test(document.getElementById('labStatus').textContent));
        if (mode!=='fog') assert.match(await page.textContent('#record'),/1\. \S+ \S+/);
        else assert.equal(await page.locator('.pc[data-p=wp]:visible').count(),8);
      }
      console.log(mode+' passed');
    }
    const time = new Date();
    time.setHours(3,33,15,0);
    await page.clock.setFixedTime(time);
    await page.goto(home);
    await page.waitForSelector('body.file-hour');
    await page.setViewportSize({width:568,height:320});
    await lab('hour');
    await square('e2'); await square('e4');
    assert.deepEqual(await page.evaluate(()=>window.searches),['go movetime 3330']);
    await scriptedEndings(page);
    assert.deepEqual(errors,[]);
    assert.deepEqual(rated,[]);
    console.log('Unrated lab, files, terminal, 404 and Play reactions passed.');
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});


// Repeatable legal mates and evaluation drops test end states without relying
// on beating Max or Nemesis. Only these final navigations use a scripted worker.
async function scriptedEndings(page) {
  await page.addInitScript(() => {
    Math.random = () => .77;
    window.Worker = class {
      postMessage(cmd) {
        if (cmd.startsWith('position ')) this.ply = cmd.split(' moves ')[1].trim().split(' ').filter(Boolean).length;
        if (!cmd.startsWith('go ')) return;
        const best = ['e2e4','e7e5','f1c4','b8c6','d1h5','g8f6'][this.ply];
        this.onmessage({data:'info depth 6 score cp 500 nodes 25 nps 520 pv '+best});
        this.onmessage({data:'bestmove '+best});
      }
      terminate() {}
    };
  });
  const moves = async count => {
    for (const sq of ['e2','e4','f1','c4','d1','h5','h5','f7'].slice(0,count)) {
      await page.click('[data-sq='+sq+']');
    }
  };
  await page.setViewportSize({width:1024,height:805});
  await page.goto(home+'lab.html?mode=rush');
  for (let i=1;i<=6;i++) {
    await page.click('#launch');
    assert.match(await page.textContent('#phase'),new RegExp('Stage '+i));
    await moves(8);
  }
  assert.match(await page.textContent('#labStatus'),/Boss Rush complete/);
  await page.goto(home+'lab.html?mode=nemesis');
  await page.click('#launch');
  await moves(8);
  assert.match(await page.textContent('#labStatus'),/White signal unlocked/);
  await page.goto(home+'lab.html?mode=cracks');
  await page.click('#launch');
  await moves(6);
  assert.match(await page.textContent('#labStatus'),/Three cracks/);
  await page.goto(home+'account.html#fileBadges');
  assert.match(await page.textContent('#fileBadges'),/The Impossible/);
  await page.goto(home+'lab.html?mode=rush');
  await page.click('#launch');
  await moves(8);
  await page.click('#launch');
  await page.click('#abort');
  await page.click('#launch');
  assert.match(await page.textContent('#phase'),/Stage 1/);
}
