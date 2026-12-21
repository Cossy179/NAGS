const { chromium }=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {Chess}=require('chess.js');
const root='http://127.0.0.1:3000/NAGS/';
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH});
  const page=await browser.newPage({hasTouch:true,viewport:{width:390,height:844},reducedMotion:'reduce'});
  const errors=[];
  page.on('pageerror',e=>{errors.push(e.message);console.error(e);});
  page.setDefaultTimeout(16000);
  await page.route('**/*',r=>r.request().url().startsWith(new URL(root).origin)?r.continue():r.abort());
  const snap=async name=>{
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
    if(process.env.SNAP) await page.screenshot({path:process.env.SNAP+'/'+name+'.png',fullPage:true});
  };
  try {
    await page.goto(root+'rapid.html');
    await page.waitForSelector('#signin');
    await snap('rapid');
    await page.goto(root+'analysis.html');
    await page.waitForSelector('#board .sq');
    for (const [width,height] of [[320,568],[768,768],[1280,900],[390,844]]) {
      await page.setViewportSize({width,height});
      await page.waitForFunction(()=>document.fonts.status==='loaded');
      const ok=await page.locator('.board').evaluate(board=>{
        const r=board.getBoundingClientRect(), cells=[...board.querySelectorAll('.sq')];
        return cells.length===64 && r.width>200 && Math.abs(r.width-r.height)<1 &&
          cells.every(cell=>cell.getBoundingClientRect().bottom<=r.bottom+1);
      });
      assert.ok(ok,'Squares fit at '+width+'x'+height);
    }
    await snap('studio');
    await page.tap('#importer summary');
    await page.fill('#fen','bad');
    await page.tap('#loadFen');
    await page.locator('#feedback').filter({hasText:'Invalid'}).waitFor();
    await page.fill('#fen','7k/5Q2/6K1/8/8/8/8/8 w - - 0 1');
    await page.tap('#loadFen');
    await page.tap('#analyse');
    await page.locator('#evaluation').filter({hasText:'for White'}).waitFor();
    await page.tap('#puzzle');
    await page.waitForSelector('#reveal');
    await page.tap('[data-sq=f7]');
    await page.tap('[data-sq=f6]');
    await page.locator('#evaluation').filter({hasText:'different line'}).waitFor();
    await page.tap('[data-sq=f7]');
    await page.tap('[data-sq=g7]');
    await page.getByText('Solved',{exact:true}).waitFor();
    await page.tap('#exit');
    await page.tap('#importer summary');
    const pgn='[Event "Final"]\n[White "Orchid"]\n[Black "Flint"]\n[Result "0-1"]\n\n1. f3 e5 2. g4 Qh4# 0-1';
    await page.setInputFiles('#file',{name:'demo.pgn',mimeType:'text/plain',buffer:Buffer.from(pgn)});
    await page.getByText('Orchid vs Flint',{exact:true}).first().waitFor();
    await page.tap('#last');
    assert.equal(await page.textContent('#side'),'Checkmate');
    const [file]=await Promise.all([page.waitForEvent('download'),page.tap('#download')]);
    const game=new Chess();
    game.loadPgn(await fs.readFile(await file.path(),'utf8'));
    assert.ok(game.isCheckmate());
    await page.tap('#prev');
    await page.tap('[data-sq=b8]');
    await page.tap('[data-sq=c6]');
    assert.match(await page.textContent('#line'),/Nc6/);
    await page.reload();
    await page.fill('#search','Orchid');
    await page.waitForFunction(()=>document.querySelectorAll('.entry').length===1);
    await page.click('.entry button:first-child');
    await page.tap('#last');
    assert.equal(await page.textContent('#side'),'Checkmate');
    await page.fill('#search','');
    await page.selectOption('#type','puzzles');
    await page.waitForSelector('.entry');
    await page.click('.entry button:first-child');
    await page.waitForSelector('#reveal');
    await page.setViewportSize({width:1280,height:860});
    await snap('practice');
    // A member still gets local analysis when the public game check can't be reached.
    const response=await page.request.post(new URL(root).origin+'/api/platform/register',
      {data:{name:'Lab'+Math.random().toString(16).slice(2,8)}});
    const {player}=await response.json();
    assert.ok(player?.member);
    await page.evaluate(p=>localStorage.setItem('nags.player',JSON.stringify(p)),player);
    await page.route('**/api/platform/rapid',r=>r.abort('internetdisconnected'));
    await page.reload();
    await page.waitForSelector('#board .sq');
    await page.tap('#analyse');
    await page.locator('#evaluation').filter({hasText:'for White'}).waitFor();
    assert.deepEqual(errors,[]);
    console.log('Custom FEN, WASM analysis, practice, import, PGN round trip, variations, library search and offline member analysis passed.');
  } finally { await browser.close(); }
})();
