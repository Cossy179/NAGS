import './platform.js';
import { Chess } from './vendor/chess-1.0.0/chess.js';
import { createBoard } from './board-view.js';
import { BOTS } from './bots.js';
import { ABADDON } from './secrets.js';
import { games, resultBadges } from './casebook.js';
import { winPercent } from './review.js';
import { find, get, put, award, openConsole } from './vault.js';
import { Giveaway, swarm, nextRule, localMove, outcome } from './lab-rules.js';
import { labEngine } from './lab-engine.js';

const $ = id => document.getElementById(id);
const mode = new URLSearchParams(location.search).get('mode');
const locked = !Object.hasOwn(games,mode) || (mode === 'nemesis' && !get('found.key')) ||
  (mode === 'hour' && !get('badge.insomnia'));
$('choose').onclick = () => openConsole('lab');
if (locked) {
  $('labStatus').textContent = 'No open channel. Choose an unlocked simulation in the terminal.';
  $('launch').hidden = true;
  openConsole('lab');
} else {
  const [name, rules] = games[mode];
  document.title = name + ' · NAGS lab';
  document.body.classList.add('lab-' + mode);
  $('labName').textContent = name;
  $('labRules').textContent = rules;
  const ladder = [...BOTS,ABADDON];
  let stage = 0;
  function loadBoard() {
    const Rules = mode === 'reverse' ? Giveaway : Chess;
    const game = new Rules(mode === 'swarm' ? swarm : undefined);
    const moves = [];
    const habits = get('habits',{});
    const bot = mode === 'rush' ? ladder[stage] : null;
    const ms = mode === 'nemesis' ? 10000 : mode === 'hour' ? 3330 : 450;
    const local = ['reverse','swarm','ghost','bullet'].includes(mode);
    let active = false, blind = false, allowed = null, visible = null, rule, engine;
    let deadline, timer, blindTimer, cracks = 0, baseline;
    const status = text => { $('labStatus').textContent = text; };
    function speak(text) {
      $('transmission').hidden = !text;
      $('transmission').textContent = text;
    }
    function phase() {
      if (mode !== 'nemesis') return;
      const step = moves.length < 10 ? 1 : moves.length < 30 ? 2 : 3;
      document.body.dataset.phase = step;
      $('phase').textContent = ['','I / Recognition','II / Pursuit','III / Overwrite'][step];
    }
    function reveal() {
      visible = null;
      if (mode !== 'fog' || !active) return;
      visible = new Set(game.board().flat().filter(p=>p?.color==='w').map(p=>p.square));
      if (game.turn() === 'w') for (const m of game.moves({verbose:true})) visible.add(m.to);
    }
    const board = createBoard($('labBoard'), {
      Chess:Rules, fen:game.fen(), label:name+' board',
      mask:sq => blind || (visible && !visible.has(sq)),
      allow:m => !allowed || allowed.has(m.lan),
      onMove:(from,to,promotion) => play({from,to,promotion}),
    });
    $('opponent').textContent = bot?.name || (local || ['nemesis','hour'].includes(mode) ? name : 'NAGS');
    $('phase').textContent = bot ? 'Stage ' + (stage+1) + ' / 6' : 'Unrated';
    phase();
    document.body.dataset.cracks = '0';
    $('clock').textContent = '';
    $('record').textContent = '';
    $('launch').hidden = false;
    $('launch').textContent = 'Start game →';
    $('abort').hidden = true;
    status('Ready · Tap, drag or use the arrow keys and Enter.');
    const mate = get('lastMate');
    speak(mode === 'ghost' ? (habits.quiet || habits.take ? 'Echo loaded from your finished games.' : 'No moves recorded yet. This echo starts with random legal moves.') :
      mode === 'nemesis' ? (mate ? 'Abaddon left me a copy of ' + mate + '. Try it again.' : 'I wrote the voice you call Abaddon. You brought me its key.') :
      bot === ABADDON ? 'Five doors behind you. Only I remain.' : '');

    function stop() {
      active = false;
      engine?.stop();
      clearInterval(timer);
      clearTimeout(blindTimer);
      $('clock').textContent = '';
      document.body.classList.remove('urgent','engaged');
    }
    function finish(result, reason) {
      if (!active) return;
      stop();
      blind = false;
      visible = null;
      board.setMovable(null);
      board.setPosition(game.fen());
      $('abort').hidden = true;
      $('launch').hidden = false;
      $('record').textContent = moves.map(m => m.san).join('  ');
      const won = result === 'win';
      const verdict = {win:'You won.',loss:'You lost.',draw:'Draw.',error:'Engine offline.'}[result];
      status(verdict + ' ' + reason);
      let next = 0;
      if (mode === 'rush' && won && stage < ladder.length-1) {
        next = stage+1;
        status('Stage cleared. Next up · ' + ladder[next].name);
      }
      if (mode === 'rush' && won && bot === ABADDON) {
        award('rush');
        award('slayer');
        put('lastMate', moves.at(-1).san);
        status('Boss Rush complete. All six opponents defeated.');
      }
      if (mode === 'nemesis' && won) {
        award('impossible');
        speak('ABADDON was the part of me that learned to lose. Every defeat was a message to you. This one is mine. The loop is closed.');
        status('White signal unlocked. Find your animated set in Skins and ending.log in Files.');
      }
      if (won && bot?.id === 'max') award('david');
      if (won && mode !== 'reverse') for (const id of resultBadges(moves,true,false,mode)) award(id);
      $('launch').textContent = next ? 'Next opponent →' : mode === 'rush' ? 'Restart ladder →' : 'Play again →';
      $('launch').onclick = () => {
        board.destroy();
        stage = next;
        loadBoard();
        $('launch').click();
      };
    }
    function tick() {
      const remaining = Math.max(0,deadline-performance.now());
      $('clock').textContent = (remaining/1000).toFixed(1)+' s';
      document.body.classList.toggle('urgent',remaining<1100);
      if (!remaining) finish('loss','Time expired.');
    }
    function turn() {
      if (!active) return;
      let note = game.inCheck() ? 'Check. Your move.' : 'Your move.';
      if (mode === 'chaos') {
        const legal = game.moves({verbose:true});
        if (moves.length%10 === 0) rule = nextRule(rule,legal);
        const subset = legal.filter(rule[1]);
        allowed = subset.length ? new Set(subset.map(m=>m.lan)) : null;
        note += ' ' + (allowed ? rule[0] : 'Free move') + ' · ' + (5-moves.length/2%5) + ' left';
      }
      if (mode === 'reverse' && game.moves({verbose:true}).some(m=>m.captured)) note = 'Capture required.';
      if (mode === 'cracks') note += ' Fractures ' + cracks + ' / 3.';
      status(note);
      board.setMovable('w');
      if (mode === 'bullet') {
        deadline = performance.now()+3000;
        timer = setInterval(tick,50);
        tick();
      }
    }
    function commit(move) {
      const m = game.move(move);
      moves.push(m);
      reveal();
      if (mode === 'fog') board.setPosition(game.fen());
      else board.playMove(move);
      phase();
      const record = $('record');
      if (mode !== 'fog') {
        record.textContent += (m.color === 'w' ? ' ' + Math.ceil(moves.length/2)+'. ' : ' ') + m.san;
        record.scrollTop = record.scrollHeight;
      }
      if (mode === 'nemesis') {
        const lines = m.color === 'w' ?
          ['I know that line.','That square belongs to my shadow.','Your hands are faster than the archive.'] :
          ['There was always a second process.','I found you on ' + m.to + '.','The original does not forget.'];
        speak(lines[Math.floor(moves.length/2)%lines.length]);
      }
      if (bot === ABADDON) speak(m.color === 'w' ? 'I buried a name on '+m.to+'.' : 'One more thread cut.');
      const result = outcome(game,mode === 'reverse');
      if (result) finish(result, result === 'draw' ? 'The board is still.' : mode === 'reverse' ? 'No moves left.' : 'Checkmate.');
    }
    function failed() { if (active) finish('error','The search could not finish. Try again.'); }
    async function play(move) {
      if (!active || game.turn() !== 'w') return;
      if (mode === 'bullet' && performance.now() >= deadline) { tick(); return; }
      clearInterval(timer);
      $('clock').textContent = '';
      document.body.classList.remove('urgent');
      board.setMovable(null);
      commit(move);
      if (!active) return;
      status('Thinking…');
      try {
        if (mode === 'cracks') {
          const after = await engine.evaluate(game);
          if (!active) return;
          const drop = winPercent(baseline)-winPercent(after);
          if (drop >= 25) {
            document.body.dataset.cracks = ++cracks;
            speak('Glass fractured · ' + Math.round(drop) + ' points lost.');
            if (cracks === 3) { finish('loss','Three cracks.'); return; }
          }
        }
        let reply;
        if (local) {
          await new Promise(done => setTimeout(done,380));
          if (!active) return;
          reply = localMove(mode,game,habits,(moves.length-1)/2);
        } else reply = await engine.reply(game,bot,ms);
        if (!active) return;
        if (!reply) { failed(); return; }
        commit(reply);
        if (!active) return;
        if (mode === 'cracks') baseline = await engine.evaluate(game);
        turn();
      } catch (error) { if (active) { console.error(error); failed(); } }
    }
    $('abort').onclick = () => finish('loss','You resigned.');
    $('launch').onclick = async () => {
      active = true;
      document.body.classList.add('engaged');
      find('game.'+mode);
      if (bot === ABADDON) award('deal');
      $('launch').hidden = true;
      $('abort').hidden = false;
      reveal();
      if (mode === 'blind') blindTimer = setTimeout(() => {
        blind = true;
        board.setHint([]);
        speak('The lights are out. Follow the notation.');
      },10000);
      try {
        if (!local) engine = labEngine();
        if (mode === 'cracks') {
          status('Calibrating the glass…');
          baseline = await engine.evaluate(game);
        }
        if (!active) return;
        turn();
        if (matchMedia('(max-width: 700px)').matches) $('labBoard').scrollIntoView({block:'center'});
        board.focus();
      } catch { failed(); }
    };
  }
  loadBoard();
}
