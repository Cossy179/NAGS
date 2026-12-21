// Authoritative rules for a single unrated round. Times are Worker milliseconds.
// The first seat plays White in odd rounds. Rematches always swap colours.
import { Chess } from 'chess.js';
import { fail } from './util.js';

export const RAPID = 600_000;
export const other = color => color === 'w' ? 'b' : 'w';
export const colorFor = (round, seat) => round % 2 === seat ? 'b' : 'w';
const position = fen => fen.split(' ').slice(0,4).join(' ');

export function fresh(round = 1, contract = false) {
  const fen = new Chess().fen();
  return {
    round, contract, fen, moves:[], turn:'w', clocks:{w:RAPID,b:RAPID}, since:null,
    serial:0, draw:null, result:null, rematch:null, queenLost:{w:false,b:false},
    positions:{[position(fen)]:1},
  };
}

export function deadline(g) {
  return g.since === null ? null : g.since + g.clocks[g.turn];
}
function finish(g, winner, reason, now) {
  if (g.since !== null) g.clocks[g.turn] = Math.max(0, deadline(g) - now);
  g.since = null;
  g.draw = null;
  g.result = { winner, reason, at:now };
  if (g.contract) g.result.contractWinner = winner && !g.queenLost[winner] ? winner : null;
}

export function expire(g, now) {
  if (g.since === null || now < deadline(g)) return false;
  const winner = other(g.turn);
  const material = new Chess(g.fen).board().flat().filter(p => p?.color === winner && p.type !== 'k');
  // A lone king cannot deliver mate, even with the opponent's help.
  if (!material.length) finish(g,null,'Time · insufficient material',now);
  else finish(g,winner,'Time expired',now);
  return true;
}

function move(g, uci, now) {
  if (typeof uci !== 'string' || !/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(uci)) fail(400,'Invalid move');
  const board = new Chess(g.fen);
  let m;
  try { m = board.move({from:uci.slice(0,2),to:uci.slice(2,4),promotion:uci[4]}); }
  catch { fail(400,'Illegal move'); }
  if (m.lan !== uci) fail(400,'Invalid promotion');
  g.clocks[g.turn] = Math.min(g.clocks[g.turn], deadline(g) - now);
  g.since = now;
  g.turn = board.turn();
  g.fen = board.fen();
  g.moves.push(uci);
  if (m.captured === 'q') g.queenLost[g.turn] = true;
  if (g.draw === other(m.color)) g.draw = null;
  // Positions before a pawn move or a capture cannot recur.
  if (m.piece === 'p' || m.captured) g.positions = {};
  const key = position(g.fen);
  g.positions[key] = (g.positions[key] || 0) + 1;
  if (board.isCheckmate()) finish(g,m.color,'Checkmate',now);
  else if (board.isStalemate()) finish(g,null,'Stalemate',now);
  else if (board.isInsufficientMaterial()) finish(g,null,'Insufficient material',now);
  else if (g.positions[key] >= 3) finish(g,null,'Threefold repetition',now);
  else if (board.isDrawByFiftyMoves()) finish(g,null,'Fifty-move rule',now);
}

// Reject stale actions across reconnects, duplicate tabs and previous rounds.
// An offer and its acceptance are bound to a unique proposal number.
export function act(g, color, msg, now) {
  if (expire(g,now)) return g;
  if (msg.round !== g.round || msg.ply !== g.moves.length) fail(409,'The position has changed.');
  if (g.result) {
    if (msg.type === 'rematch' && !g.rematch && typeof msg.contract === 'boolean') {
      g.rematch = {from:color,contract:msg.contract,id:++g.serial};
    } else if (msg.type === 'cancel' && g.rematch && msg.offer === g.rematch.id) {
      g.rematch = null;
    } else if (msg.type === 'accept' && g.rematch?.from === other(color) &&
               msg.offer === g.rematch.id && msg.contract === g.rematch.contract) {
      return fresh(g.round+1,msg.contract);
    } else fail(409,'No matching rematch offer.');
    return g;
  }
  if (g.since === null) fail(409,'Waiting for both players.');
  switch (msg.type) {
    case 'move':
      if (color !== g.turn) fail(409,'It is your friend’s move.');
      move(g,msg.uci,now);
      break;
    case 'resign':
      finish(g,other(color),'Resignation',now);
      break;
    case 'offer':
      if (g.draw) fail(409,'A draw is already on offer.');
      g.draw = color;
      g.serial++;
      break;
    case 'agree':
    case 'decline':
      if (g.draw !== other(color) || msg.offer !== g.serial) fail(409,'That draw offer has expired.');
      if (msg.type === 'agree') finish(g,null,'Draw agreed',now);
      else g.draw = null;
      break;
    default: fail(400,'Unknown action');
  }
  return g;
}
