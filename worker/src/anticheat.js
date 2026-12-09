// Server-side cheat heuristics, run on every finished rated game.
//
// The engine runs in the player's browser, so a determined cheater controls
// everything the server sees. These checks can't prove cheating; they flag
// games for a human to review in the admin panel (web/admin.html) and for the
// deeper engine analysis in tools/anticheat.py. Each flag carries a weight;
// the weights add up (capped at 100) to the game's suspicion score.

export const FLAGS = {
  no_timing: { weight: 30, label: 'No per-move timing sent (modified client?)' },
  engine_too_fast: { weight: 45, label: 'Engine moves faster than its level allows (engine tampered?)' },
  clock_mismatch: { weight: 35, label: 'Move times do not add up to the real game length' },
  robotic_timing: { weight: 25, label: 'Player move times unnaturally even (bot-like)' },
  focus_loss: { weight: 25, label: 'Player often left the tab on their own turn' },
  short_strong_win: { weight: 30, label: 'Very short win against a strong level' },
  hot_streak: { weight: 20, label: 'Several Expert/Master wins in the last 24 hours' },
};

const STRONG = new Set(['expert', 'master']);

// game: {level, color, started_at}; moves: [uci]; times: [ms per ply] | undefined;
// blurs: number; result: win|loss|draw; ctx: {now, levelMs, recentStrongWins}
export function assess({ game, moves, times, blurs, result, now, levelMs, recentStrongWins }) {
  const flags = [];
  const humanFirst = game.color === 'w';
  const isHuman = (ply) => (ply % 2 === 0) === humanFirst;

  if (!Array.isArray(times) || times.length !== moves.length ||
      !times.every((t) => Number.isFinite(t) && t >= 0 && t < 86400000)) {
    if (moves.length > 1) flags.push('no_timing');
  } else if (moves.length) {
    const engine = times.filter((_, i) => !isHuman(i));
    const human = times.filter((_, i) => isHuman(i));
    // The engine searches for its full movetime; allow some slack for timer jitter.
    const quick = engine.filter((t) => t < levelMs * 0.5).length;
    if (engine.length >= 2 && quick / engine.length > 0.25) flags.push('engine_too_fast');

    const wall = (now - game.started_at) * 1000;
    const sum = times.reduce((a, b) => a + b, 0);
    if (sum > wall + 5000 || (wall > 60000 && sum < wall * 0.4)) flags.push('clock_mismatch');

    if (human.length >= 10) {
      const mean = human.reduce((a, b) => a + b, 0) / human.length;
      const sd = Math.sqrt(human.reduce((a, b) => a + (b - mean) ** 2, 0) / human.length);
      if (mean > 1000 && sd / mean < 0.2) flags.push('robotic_timing');
    }
    const humanMoves = human.length;
    if (Number.isFinite(blurs) && blurs >= 3 && blurs >= humanMoves * 0.3) flags.push('focus_loss');
  }

  if (result === 'win' && STRONG.has(game.level) && moves.length < 50) flags.push('short_strong_win');
  if (result === 'win' && STRONG.has(game.level) && recentStrongWins >= 3) flags.push('hot_streak');

  const suspicion = Math.min(100, flags.reduce((s, f) => s + FLAGS[f].weight, 0));
  return { flags, suspicion };
}
