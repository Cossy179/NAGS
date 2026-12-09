// Post-game review: turns per-position engine evaluations into move
// classifications, accuracy scores and coach comments. Pure functions only, so
// the logic can be tested without a browser or an engine.

// Evaluations are { cp } or { mate } from White's point of view.

// Expected score (0-100) for White, using the logistic curve popularised by
// Lichess' accuracy model. Mates are certain wins or losses.
export function winPercent(e) {
  if ('mate' in e) return e.mate > 0 ? 100 : e.mate < 0 ? 0 : 50;
  const cp = Math.max(-1000, Math.min(1000, e.cp));
  return 50 + 50 * (2 / (1 + Math.exp(-0.00368208 * cp)) - 1);
}

// Accuracy (0-100) of one move from the win-percentage it gave away.
export function moveAccuracy(loss) {
  const a = 103.1668 * Math.exp(-0.04354 * Math.max(0, loss)) - 3.1669;
  return Math.max(0, Math.min(100, a));
}

export const CLASSES = [
  { key: 'best', label: 'Best', sym: '★', color: '#81b64c' },
  { key: 'excellent', label: 'Excellent', sym: '!', color: '#96bc4b' },
  { key: 'good', label: 'Good', sym: '✓', color: '#77915f' },
  { key: 'forced', label: 'Forced', sym: '→', color: '#97a1a6' },
  { key: 'inaccuracy', label: 'Inaccuracy', sym: '?!', color: '#f7c631' },
  { key: 'mistake', label: 'Mistake', sym: '?', color: '#ffa459' },
  { key: 'miss', label: 'Miss', sym: '✕', color: '#ff7769' },
  { key: 'blunder', label: 'Blunder', sym: '??', color: '#fa412d' },
];
export const CLASS = Object.fromEntries(CLASSES.map((c) => [c.key, c]));

// Classifies one move.
//   before: eval of the position the move was played in (White POV)
//   after:  eval of the position after the move (White POV)
//   color:  'w' or 'b', the side that moved
//   played, best: UCI strings; legal: number of legal moves available
export function classify({ before, after, color, played, best, legal }) {
  const sign = color === 'w' ? 1 : -1;
  const wpBefore = color === 'w' ? winPercent(before) : 100 - winPercent(before);
  const wpAfter = color === 'w' ? winPercent(after) : 100 - winPercent(after);
  const loss = Math.max(0, wpBefore - wpAfter);
  let key;
  if (legal === 1) key = 'forced';
  else if (played === best || loss < 0.5) key = 'best';
  else if (loss < 2) key = 'excellent';
  else if (loss < 5) key = 'good';
  else if (loss < 10) key = 'inaccuracy';
  else if (loss < 20) key = 'mistake';
  else key = 'blunder';
  // A missed forced mate (or missed big win) that still leaves you fine is a
  // "miss", not a blunder.
  const hadMate = 'mate' in before && before.mate * sign > 0;
  const stillWinning = wpAfter >= 70;
  if ((key === 'mistake' || key === 'blunder') && (hadMate || wpBefore >= 85) && stillWinning) key = 'miss';
  return { key, loss, accuracy: key === 'forced' ? 100 : moveAccuracy(loss) };
}

// Harmonic-ish blend used for the headline accuracy: the plain mean, pulled
// down towards the worst moves so one blunder is not hidden by easy moves.
export function gameAccuracy(accs) {
  if (!accs.length) return null;
  const mean = accs.reduce((s, a) => s + a, 0) / accs.length;
  const harmonic = accs.length / accs.reduce((s, a) => s + 1 / Math.max(a, 1), 0);
  return (mean + harmonic) / 2;
}

export const fmtEval = (e) => (e.over ? ('mate' in e ? (e.mate > 0 ? '1-0' : '0-1') : '½-½') : 'mate' in e
  ? (e.mate === 0 ? '#' : `${e.mate > 0 ? '+' : '−'}M${Math.abs(e.mate)}`)
  : `${e.cp >= 0 ? '+' : '−'}${(Math.abs(e.cp) / 100).toFixed(2)}`);

// One-line coach comment for a reviewed move.
//   move: { san, color, cls, bestSan, after, bestLine }
export function comment(m) {
  const who = m.color === 'w' ? 'White' : 'Black';
  const sign = m.color === 'w' ? 1 : -1;
  const allowsMate = 'mate' in m.after && m.after.mate * sign < 0;
  const best = m.bestSan ? ` The best move was ${m.bestSan}.` : '';
  switch (m.cls) {
    case 'best': return `${m.san} is the best move.`;
    case 'excellent': return `${m.san} is excellent — almost as good as the engine's choice.${best}`;
    case 'good': return `${m.san} is a good move.${best}`;
    case 'forced': return `${m.san} was the only legal move.`;
    case 'inaccuracy': return `${m.san} is an inaccuracy.${best}`;
    case 'mistake': return `${m.san} is a mistake${allowsMate ? ` — it allows mate in ${Math.abs(m.after.mate)}` : ''}.${best}`;
    case 'miss': return `${m.san} misses a stronger continuation, though ${who} is still winning.${best}`;
    case 'blunder': return `${m.san} is a blunder${allowsMate ? ` — it allows mate in ${Math.abs(m.after.mate)}` : ''}.${best}`;
    default: return m.san;
  }
}
