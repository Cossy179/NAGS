import { Chess } from './vendor/chess-1.0.0/chess.js';
import { imitate } from './casebook.js';

export const swarm = '4k3/pppppppp/pppppppp/pppppppp/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1';

// Isolate the pinned chess.js 1.0 pseudo-legal move API here. The king in
// giveaway is ordinary material. Never send these positions to the engine.
export class Giveaway extends Chess {
  load(fen) {
    super.load(fen.replace(/ ([wb]) \S+ /, ' $1 - '), {skipValidation:true});
  }
  _isKingAttacked() { return false; }
  _moves({square,piece} = {}) {
    const all = super._moves({legal:false});
    const captures = all.filter(m => m.captured);
    const forced = captures.length ? captures : all;
    if (!square && !piece) return forced;
    // Apply the global capture rule before selecting a piece.
    const local = super._moves({legal:false,square,piece});
    return captures.length ? local.filter(m => m.captured) : local;
  }
  isGameOver() { return !this._moves().length || this.isThreefoldRepetition() || this.isDrawByFiftyMoves(); }
}

export const modifiers = [
  ['Only pawns', m => m.piece === 'p'],
  ['No pawns', m => m.piece !== 'p'],
  ['Quiet moves only', m => !m.captured && !/[+#]/.test(m.san)],
  ['Land on the kingside', m => 'efgh'.includes(m.to[0])],
  ['Land on the queenside', m => 'abcd'.includes(m.to[0])],
  ['Knights and bishops', m => 'nb'.includes(m.piece)],
];
export function nextRule(previous, legal) {
  const choices = modifiers.filter(r => r !== previous && legal.some(r[1]) && !legal.every(r[1]));
  return choices[Math.floor(Math.random()*choices.length)] || ['Free move', () => true];
}
export function localMove(mode, game, habits, turn) {
  const legal = game.moves({verbose:true});
  if (mode === 'ghost') return imitate(habits,legal,turn);
  const values = {q:9,r:5,n:3,b:3,p:1,k:0};
  let best, high = -Infinity;
  for (const m of legal) {
    let score = Math.random();
    if (mode === 'reverse') {
      game.move(m);
      const replies = game.moves({verbose:true});
      score += replies.length === 0 ? -100 : replies.some(r => r.captured) ? 5 : 0;
      game.undo();
    } else {
      score += (values[m.captured] || 0) + (values[m.promotion] || 0);
      if (m.san.endsWith('#')) score += 100;
      if (m.piece === 'p') score += (8-Number(m.to[1]))/8;
    }
    if (score > high) { high = score; best = m; }
  }
  return best;
}
export function outcome(game, reverse) {
  if (!game.isGameOver()) return null;
  if (reverse && !game.moves().length) return game.turn() === 'w' ? 'win' : 'loss';
  if (!reverse && game.isCheckmate()) return game.turn() === 'b' ? 'win' : 'loss';
  return 'draw';
}
