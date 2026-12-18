// Shared catalogue and pure game events. No browser or engine dependencies.
export const games = {
  fog: ['Fog of War', 'See your army and the squares it can legally reach. Normal checkmate rules.'],
  blind: ['Blindfold', 'After ten seconds the pieces vanish. Follow the spoken move list or remember the position.'],
  chaos: ['Chaos', 'A new restriction for White every five turns. If no move fits, the restriction lifts.'],
  bullet: ['Bullet Hell', 'Three seconds for each white move. The engine has its own clock.'],
  swarm: ['The Swarm', 'Twenty-four pawns. One king. Stop the flood before it promotes.'],
  reverse: ['Reverse Chess', 'Give away every piece. Captures are compulsory. Kings can be taken. No castling. No moves also wins.'],
  ghost: ['Ghost of Yourself', 'An echo of your own openings and habits, mirrored across the board. Play regular games to teach it.'],
  rush: ['Boss Rush', 'Win six straight games. A loss or draw sends you back to Pawnstorm.'],
  cracks: ['One Last Chance', 'Each move costing 25 points of expected score cracks the glass. Three cracks end the game.'],
  hour: ['The Watchmaker', '03:33 local time. You found the one who stopped the clock. It thinks for up to 3.33 seconds.'],
  nemesis: ['Project Nemesis', 'The original engine. No weakening. Up to ten seconds per reply. Defeat it to recover the final file.'],
};
export const skins = {
  synthwave:'Synthwave', ghost:'Ghost', blackice:'Black Ice', inferno:'Inferno', vapor:'Vapor',
  terminator:'Machine vision', gold:'Gold', blueprint:'Blueprint', cosmos:'Cosmos', bios:'BIOS',
  breach:'Corruption', cow:'Pasture', rider:'Knight Rider', nemesis:'White signal',
};
export const badges = {
  david:['David and Goliath','Defeat NAGS Max'], deal:['Deal With the Devil','Summon Abaddon'],
  slayer:['God Slayer','Defeat Abaddon'], impossible:['The Impossible','Defeat Nemesis'],
  insomnia:['Insomnia','Visit at 03:33 local time'], pacifist:['Pacifist','Win without capturing'],
  under:['Underachiever','Mate by underpromotion'], architect:['Architect','Castle with mate'],
  uninstall:['Uninstall','Lose in two moves'], rush:['End of the Line','Clear Boss Rush'],
  all:['I Know Too Much','Complete the discovery register'],
};
export const finds = {
  roast:'Performance review', terminal:'Command line', watcher:'The Watcher', insomnia:'03:33', spiral:'Five losses',
  square:'The 65th square', void:'The Void', root:'Developer mode', lost:'404 protocol',
  source:'Source of truth', deal:'Summon Abaddon', memory:'Abaddon remembers', key:'Sealed files',
  matrix:'Matrix', midnight:'Midnight', arcade:'Night Arcade', undo:'Rage quit',
  dance:'Royal disco', google:'Google en passant', cow:'The Cow', rider:'Knight rider',
  queen:'Emotional damage', offer:'Chess rejection', ticket:'En passant police', bong:'Bongcloud',
  ...Object.fromEntries(Object.entries(games).map(([k,v])=>['game.'+k,v[0]])),
  ...Object.fromEntries(Object.entries(skins).map(([k,v])=>['skin.'+k,v])),
};

// Only the human's own moves contribute to the echo. Normalise to White.
export function mirror(square) { return square[0] + (9 - Number(square[1])); }
export function habit(move) {
  const side = sq => move.color === 'w' ? sq : mirror(sq);
  return side(move.from) + side(move.to) + (move.promotion || '');
}
export function learn(profile, moves) {
  for (const [i,m] of moves.entries()) {
    const key = habit(m);
    const tags = [m.piece, key, m.captured ? 'take' : 'quiet'];
    if (i < 8) tags.push(i + '/' + key);
    for (const tag of tags) profile[tag] = (profile[tag] || 0) + 1;
  }
  return profile;
}
export function imitate(profile, legal, turn, random = Math.random) {
  let best, high = -1;
  for (const m of legal) {
    const key = habit(m);
    const weight = 1 + 50*(profile[turn+'/'+key] || 0) + 4*(profile[key] || 0)
      + Math.sqrt(profile[m.piece] || 0) + Math.sqrt(profile[m.captured ? 'take' : 'quiet'] || 0);
    const score = Math.pow(random(), 1/weight);
    if (score > high) { high = score; best = m; }
  }
  return best;
}

export function resultBadges(moves, won, lost, bot) {
  const last = moves.at(-1);
  const keys = [];
  if (lost && last?.san.endsWith('#') && moves.length === 4) keys.push('uninstall');
  if (!won || !last) return keys;
  if (bot === 'max') keys.push('david');
  if (bot === 'abaddon') keys.push('slayer');
  if (bot === 'nemesis') keys.push('impossible');
  if (!moves.some(m => m.color === last.color && m.captured)) keys.push('pacifist');
  if (last.promotion && last.promotion !== 'q') keys.push('under');
  if (last.san.startsWith('O-O')) keys.push('architect');
  return keys;
}

// Return just one line for a move. No advice or live analysis.
export function reaction(history, human, missedEp = false) {
  const m = history.at(-1), prev = history.at(-2);
  if (!m) return;
  if (m.color !== human) {
    if (m.captured === 'q') {
      if (prev?.piece === 'q' && prev.to === m.to && !prev.captured)
        return ['offer', 'Nice try. I’ve read the bit where the queen is worth nine.'];
      if (prev?.captured !== 'q') return ['queen', 'I calculated fourteen million positions. That wasn’t one of them.'];
    }
    return;
  }
  const mine = history.filter(p => p.color === human);
  const destinations = mine.map(p => habit(p).slice(2,4));
  const last = mine.at(-2);
  if (missedEp) return ['ticket','EN PASSANT POLICE · Citation 1.e.p. You let a perfectly good ghost get away.'];
  if (m.flags.includes('e')) return ['passport','Border control confirms that pawn was only passing through.'];
  if (mine.length === 2 && habit(mine[0]) === 'e2e4' && habit(m) === 'e1e2')
    return ['bong','Finally. A worthy opponent.'];
  if (mine.length === 6 && ['d3','e3','d2','e2','b3','g3'].every(d => destinations.includes(d)) &&
      mine.filter(p => p.piece === 'n').length === 4) return ['cow','Moo. Pasture unlocked. The bishops have been put out to graze.'];
  const run = mine.slice(-10);
  if (run.length === 10 && run.every((p,i) => p.piece === 'n' && (!i || run[i-1].to === p.from)))
    return ['rider','The other fifteen pieces have filed a grievance. Knight Rider unlocked.'];
  if (m.promotion && m.promotion !== 'q') return ['intern','HR approved the promotion. Nobody checked the job title.'];
  if (m.promotion === 'q' && m.before.split(' ')[0].includes(human === 'w' ? 'Q' : 'q'))
    return ['sequel','Queen II. Same powers, much higher production budget.'];
  if (m.san.startsWith('O-O') && mine.length >= 15) return ['late','Your king has finally enabled two-factor authentication.'];
  if (m.san.startsWith('O-O-O')) return ['long','Queenside castle. Three bedrooms, two baths, no moat.'];
  if (m.piece === 'n' && ['b1','g1'].includes(habit(m).slice(2,4))) return ['keys','Back already? Forgot your keys?'];
  if (m.captured === 'q' && m.piece === 'p') return ['union','The pawn has requested a pay review.'];
  if (m.captured === 'r' && m.piece === 'n') return ['parking','A horse has been found in the castle car park.'];
  if (m.piece === 'k' && m.captured) return ['manager','Management has decided to get involved.'];
  if (m.san.endsWith('+') && mine.slice(-3).filter(p => p.san.endsWith('+')).length === 3)
    return ['spam','Three checks in a row. You’ve been marked as spam.'];
  if (last && last.from === m.to && last.to === m.from) return ['receipt','Return accepted. Unfortunately, we can’t refund the tempo.'];
  if (mine.length === 1 && ['a2a4','h2h4'].includes(habit(m))) return ['edge','Excellent. We’ve secured the car park.'];
  if (mine.length === 1 && habit(m) === 'f2f3') return ['wifi','Your king is now connected to public Wi-Fi.'];
  if (m.piece === 'p' && habit(m)[3] === '7') return ['queue','One square away from a LinkedIn announcement.'];
}
