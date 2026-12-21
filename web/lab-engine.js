// One outstanding search per private lab board. Termination cancels both
// evaluation and move searches, including when leaving during a long reply.
import { searchPlan, pickMove } from './bots.js';
import { telemetry } from './vault.js';

export function labEngine() {
  const worker = new Worker('engine-worker.js');
  let pending, alarm, stopped = false;
  function stop() {
    stopped = true;
    worker.terminate();
    clearTimeout(alarm);
    pending?.reject(new Error('Engine stopped'));
    pending = null;
  }
  worker.onerror = worker.onmessageerror = stop;
  worker.onmessage = ({data}) => {
    if (data?.type === 'engine-error') return stop();
    if (!pending || typeof data !== 'string') return;
    if (data.startsWith('bestmove ')) {
      clearTimeout(alarm);
      pending.resolve({eval:pending.eval, lines:pending.lines, move:data.split(' ')[1]});
      pending = null;
    } else if (data.startsWith('info depth')) {
      const match = data.match(/score (cp|mate) (-?\d+).*? pv (\S+)/);
      if (!match) return;
      const rank = Number(data.match(/ multipv (\d+)/)?.[1] || 1);
      const [,kind,score,move] = match;
      pending.lines[rank-1] = {rank,move,[kind]:Number(score)};
      if (rank === 1) {
        pending.eval = {[kind]:Number(score)*pending.sign};
        telemetry(data.split(' pv ')[0].replace('info ',''));
      }
    }
  };
  const send = cmd => worker.postMessage(cmd);
  send('uci');
  send('setoption name Hash value 32');
  function search(game, bot, ms, position=false) {
    if (stopped || pending) return Promise.reject(new Error('Unavailable'));
    return new Promise((resolve,reject) => {
      pending = {sign: game.turn() === 'w' ? 1 : -1, lines:[],resolve,reject};
      alarm = setTimeout(stop,45000);
      const plan = bot && searchPlan(bot);
      (plan?.setoptions || ['setoption name MultiPV value 1']).forEach(send);
      send(position ? 'position fen '+game.fen() : 'position startpos moves ' + game.history({verbose:true}).map(m=>m.lan).join(' '));
      send(plan?.go || 'go movetime ' + ms);
    });
  }
  return {
    stop,
    analyse: game => search(game,null,800,true),
    async evaluate(game) {
      const result = await search(game,null,270);
      if (!result.eval) throw new Error('No evaluation');
      return result.eval;
    },
    async reply(game,bot,ms) {
      const {move,lines} = await search(game,bot,ms);
      const legal = game.moves({verbose:true});
      if (!bot?.select.temperature) return legal.find(m => m.lan === move);
      for (const line of lines.filter(Boolean)) line.capture = !!legal.find(m=>m.lan===line.move)?.captured;
      const picked = pickMove(bot,lines,legal.map(m=>m.lan));
      return legal.find(m=>m.lan===(picked || move));
    },
  };
}
