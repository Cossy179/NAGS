// Three isolated storage jars, a real preview Worker, and no signed-in accounts.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const { readFile } = require('node:fs/promises');
const { Chess } = require('chess.js');
const origin = 'http://127.0.0.1:3000';
const root = origin + '/NAGS/';

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  const errors = [];
  async function phone(width) {
    const page = await browser.newPage({hasTouch:true,viewport:{width,height:844},
      permissions:['clipboard-read','clipboard-write'],reducedMotion:'reduce'});
    page.on('pageerror', e => {errors.push(e.message); console.error(e);});
    page.setDefaultTimeout(8500);
    await page.route('**/*',r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());
    return page;
  }
  const heading = (p,title) => p.getByRole('heading',{name:title,exact:true}).waitFor();
  const snap = async (p,name) => {
    assert.ok(await p.evaluate(()=>document.body.scrollWidth<=innerWidth),name);
    assert.equal(await p.locator('#liveBoard .sq').count(),64);
    if (process.env.SNAP) await p.screenshot({path:process.env.SNAP+'/'+name+'.png',fullPage:true});
  };
  async function move(p,uci) {
    await heading(p,'Your move');
    for (const sq of [uci.slice(0,2),uci.slice(2)]) await p.tap('[data-sq="'+sq+'"]');
  }
  try {
    const host = await phone(390);
    await host.goto(root);
    await host.tap('a[href="friend.html#new"]');
    await host.waitForSelector('#invite');
    await host.tap('#copy');
    const url = await host.inputValue('#address');
    assert.equal(await host.evaluate(()=>navigator.clipboard.readText()),url);
    await snap(host,'invite');
    const third = await phone(320);
    const bad = url.slice(0,-1) + (url.endsWith('a')?'b':'a');
    await third.goto(bad);
    await third.tap('#launch');
    await heading(third,'Room unavailable');
    assert.match(await third.textContent('#status'),/Invalid invitation/);
    // Sockets that never say hello must not lock the friend out.
    const idle = await phone(320);
    await idle.goto(root);
    await idle.evaluate(room => Promise.all(Array.from({length:12},() => new Promise(done => {
      const ws = new WebSocket(location.origin.replace(/^http/,'ws')+'/api/friends/'+room);
      ws.onopen = ws.onclose = done;
    }))),new URL(url).hash.slice(1).split('.')[0]);

    const guest = await phone(360);
    await guest.clock.setFixedTime(new Date('2028-01-02'));
    await guest.goto(url);
    await heading(guest,'Join your friend');
    await guest.tap('#launch');
    await heading(host,'Your move');
    await heading(guest,'Friend’s move');
    await idle.close();
    await third.goto(url);
    await third.tap('#launch');
    await heading(third,'Room unavailable');
    assert.match(await third.textContent('#status'),/Both seats/);
    await third.close();
    const clock = async p => {
      const [m,s] = (await p.textContent('.seat.active time')).split(':');
      return 60*Number(m)+Number(s);
    };
    await host.waitForTimeout(1200);
    const [a,b] = await Promise.all([clock(host),clock(guest)]);
    assert.ok(Math.abs(a-b)<=1 && a<600 && a>550);
    for (const [width,height] of [[320,320],[568,320],[844,390],[640,640],[768,768],[1280,1024],[390,844]]) {
      await host.setViewportSize({width,height});
      const layout = await host.locator('.board').evaluate(async board => {
        window.scrollTo(0,0);
        await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
        const rect = board.getBoundingClientRect();
        return {width:rect.width,height:rect.height,top:rect.top,bottom:rect.bottom,overflow:document.body.scrollWidth-innerWidth};
      });
      assert.ok(layout.top>=0 && layout.bottom<=height && layout.width>=192 &&
        Math.abs(layout.width-layout.height)<1 && layout.overflow<=0, width+'x'+height+' '+JSON.stringify(layout));
    }
    await move(host,'f2f3');
    await heading(guest,'Your move');
    await host.context().setOffline(true);
    await host.getByText('Reconnecting…',{exact:true}).waitFor();
    await move(guest,'e7e5');
    await heading(guest,'Friend’s move');
    await host.context().setOffline(false);
    await heading(host,'Your move');
    await guest.reload();
    await heading(guest,'Friend’s move');
    assert.equal(await guest.getAttribute('#bottomSeat','data-color'),'b');
    await snap(host,'playing');
    await move(host,'g2g4');
    await move(guest,'d8h4');
    await heading(host,'Your friend won');
    await heading(guest,'You won');
    assert.match(await guest.textContent('#status'),/Checkmate/);
    await snap(guest,'mate');
    await host.reload();
    await heading(host,'Your friend won');
    await host.tap('#first');
    assert.equal(await host.textContent('#ply'),'0 / 4');
    await host.tap('#last');
    assert.equal(await host.textContent('#ply'),'4 / 4');
    const [download] = await Promise.all([host.waitForEvent('download'),host.tap('#pgn')]);
    const game = new Chess();
    game.loadPgn(await readFile(await download.path(),'utf8'));
    assert.ok(game.isCheckmate());
    await host.tap('#contract');
    await host.tap('#rematch');
    await guest.waitForSelector('#accept');
    assert.match(await guest.textContent('#terms'),/Clean Sheet/);
    await guest.tap('#accept');
    await heading(guest,'Your move');
    assert.equal(await guest.getAttribute('#bottomSeat','data-color'),'w');
    await move(guest,'e2e4');
    await heading(host,'Your move');
    await host.tap('#offer');
    await guest.tap('#decline');
    await host.waitForSelector('#offer:enabled');
    await host.setViewportSize({width:1024,height:805});
    await snap(host,'contract');
    await host.tap('#resign');
    await host.tap('#confirmResign');
    await heading(guest,'You won');
    assert.match(await guest.textContent('#verdict'),/You completed/);
    await guest.tap('#rematch');
    await host.tap('#accept');
    await heading(host,'Your move');
    assert.ok(await host.isHidden('#objective'));
    await host.tap('#offer');
    await guest.tap('#agree');
    await heading(host,'Draw');
    await heading(guest,'Draw');
    assert.deepEqual(errors,[]);
    console.log('Private rapid, clocks, reconnect, seat protection, mate, replay, PGN, rematches, resignation and draws passed.');
  } finally {
    await browser.close();
  }
})();
