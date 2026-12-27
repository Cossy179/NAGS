// Made-up data for the local preview and the admin tests. It never talks to a
// database: it only builds rows, or prints SQL to load into a local D1.
//
//   node test/sample.mjs [busy|quiet] > sample.sql
//   npx wrangler d1 execute nags-leaderboard --local --persist-to <dir> --file sample.sql
//
// Same seed and clock, same rows. "quiet" is a site in its first fortnight.
import { pathToFileURL } from 'node:url';
import { Chess } from 'chess.js';
import { eloDelta } from '../src/index.js';
import { FLAGS } from '../src/anticheat.js';
import { LEVELS } from '../src/util.js';

const DAY = 86400;

// What tools/anticheat.py writes back after replaying a game with the engine.
const checked = (plies, cheat, suspicion) => ({ engine_moves_checked: plies >> 1, engine_moves_implausible: cheat ? 0 : 1,
  engine_implausible_rate: cheat ? 0 : Math.round(1000 / Math.max(1, plies >> 1)) / 1000,
  worst_engine_moves: cheat ? [] : [{ ply: 2, move: 'e7e5', loss_cp: 162 }],
  player_moves_scored: plies >> 1, player_top1_rate: cheat ? 0.94 : 0.41, player_acpl: cheat ? 6.2 : 48.7,
  suspicion, reasons: cheat ? ['player matched the top engine move almost every time'] : [], strong_engine: 'nags_enhanced' });

// Famous games that end on the board, so there is something real to replay.
const SCORES = [
  ['w', 'e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5 Nxb5 cxb5 Bxb5+ Nbd7 O-O-O Rd8 Rxd7 Rxd7 Rd1 Qe6 Bxd7+ Nxd7 Qb8+ Nxb8 Rd8#'],
  ['w', 'e4 e5 f4 exf4 Bc4 Qh4+ Kf1 b5 Bxb5 Nf6 Nf3 Qh6 d3 Nh5 Nh4 Qg5 Nf5 c6 g4 Nf6 Rg1 cxb5 h4 Qg6 h5 Qg5 Qf3 Ng8 Bxf4 Qf6 Nc3 Bc5 Nd5 Qxb2 Bd6 Bxg1 e5 Qxa1+ Ke2 Na6 Nxg7+ Kd8 Qf6+ Nxf6 Be7#'],
  ['w', 'e4 e5 Nf3 Nc6 Bc4 Bc5 b4 Bxb4 c3 Ba5 d4 exd4 O-O d3 Qb3 Qf6 e5 Qg6 Re1 Nge7 Ba3 b5 Qxb5 Rb8 Qa4 Bb6 Nbd2 Bb7 Ne4 Qf5 Bxd3 Qh5 Nf6+ gxf6 exf6 Rg8 Rad1 Qxf3 Rxe7+ Nxe7 Qxd7+ Kxd7 Bf5+ Ke8 Bd7+ Kf8 Bxe7#'],
  ['w', 'e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d4 exd4 cxd4 Bb4+ Nc3 d5 exd5 Nxd5 O-O Be6 Bg5 Be7 Bxd5 Bxd5 Nxd5 Qxd5 Bxe7 Nxe7 Re1 f6 Qe2 Qd7 Rac1 c6 d5 cxd5 Nd4 Kf7 Ne6 Rhc8 Qg4 g6 Ng5+ Ke8 Rxe7+ Kf8 Rf7+ Kg8 Rg7+ Kh8 Rxh7+ Kg8 Rg7+ Kh8 Qh4+ Kxg7 Qh7+ Kf8 Qh8+ Ke7 Qg7+ Ke8 Qg8+ Ke7 Qf7+ Kd8 Qf8+ Qe8 Nf7+ Kd7 Qd6#'],
  ['w', 'd4 e6 Nf3 f5 Nc3 Nf6 Bg5 Be7 Bxf6 Bxf6 e4 fxe4 Nxe4 b6 Ne5 O-O Bd3 Bb7 Qh5 Qe7 Qxh7+ Kxh7 Nxf6+ Kh6 Neg4+ Kg5 h4+ Kf4 g3+ Kf3 Be2+ Kg2 Rh2+ Kg1 O-O-O#'],
  ['w', 'e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nf6 Qd3 e5 dxe5 Qa5+ Bd2 Qxe5 O-O-O Nxe4 Qd8+ Kxd8 Bg5+ Kc7 Bd8#'],
  ['w', 'e4 e5 Nf3 d6 Bc4 Bg4 Nc3 g6 Nxe5 Bxd1 Bxf7+ Ke7 Nd5#'],
  ['b', 'Nf3 Nf6 c4 g6 Nc3 Bg7 d4 O-O Bf4 d5 Qb3 dxc4 Qxc4 c6 e4 Nbd7 Rd1 Nb6 Qc5 Bg4 Bg5 Na4 Qa3 Nxc3 bxc3 Nxe4 Bxe7 Qb6 Bc4 Nxc3 Bc5 Rfe8+ Kf1 Be6 Bxb6 Bxc4+ Kg1 Ne2+ Kf1 Nxd4+ Kg1 Ne2+ Kf1 Nc3+ Kg1 axb6 Qb4 Ra4 Qxb6 Nxd1 h3 Rxa2 Kh2 Nxf2 Re1 Rxe1 Qd8+ Bf8 Nxe1 Bd5 Nf3 Ne4 Qb8 b5 h4 h5 Ne5 Kg7 Kg1 Bc5+ Kf1 Ng3+ Ke1 Bb4+ Kd1 Bb3+ Kc1 Ne2+ Kb1 Nc3+ Kc1 Rc2#'],
  ['b', 'e4 e5 Nf3 d6 c3 f5 Bc4 Nf6 d4 fxe4 dxe5 exf3 exf6 Qxf6 gxf3 Nc6 f4 Bd7 Be3 O-O-O Nd2 Re8 Qf3 Bf5 O-O-O d5 Bxd5 Qxc3+ bxc3 Ba3#'],
  ['b', 'e4 e5 Nf3 Nc6 Bc4 Nd4 Nxe5 Qg5 Nxf7 Qxg2 Rf1 Qxe4+ Be2 Nf3#'],
  ['repetition', 'e4 e5 Nc3 Bc5 Na4 Bxf2+ Kxf2 Qh4+ Ke3 Qf4+ Kd3 d5 Kc3 Qxe4 Kb3 Na6 a3 Qxa4+ Kxa4 Nc5+ Kb4 a5+ Kxc5 Ne7 Bb5+ Kd8 Bc6 b6+ Kb5 Nxc6 Kxc6 Bb7+ Kb5 Ba6+ Kc6 Bb7+ Kb5 Ba6+ Kc6 Bb7+'],
  ['stalemate', 'e3 a5 Qh5 Ra6 Qxa5 h5 h4 Rah6 Qxc7 f6 Qxd7+ Kf7 Qxb7 Qd3 Qxb8 Qh7 Qxc8 Kg6 Qe6'],
].map(([end, san]) => {
  const chess = new Chess();
  for (const move of san.split(' ')) chess.move(move);
  const ended = chess.isStalemate() ? 'stalemate' : chess.isThreefoldRepetition() ? 'repetition' : chess.isCheckmate() ? (chess.turn() === 'w' ? 'b' : 'w') : null;
  if (ended !== end) throw new Error('This game does not end as listed: ' + san);
  return { end, winner: 'wb'.includes(end) ? end : null, moves: chess.history({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? '')) };
});

const NAMES = ['QuietRook', 'pawnbroker', 'Zugzwang', 'Nf3andTea', 'bishop_please', 'EndgameEmma', 'castled_late',
  'Fianchetto', 'tactical.tim', 'BackRankBen', 'Scandi_Sam', 'fork_you_not', 'The Long Think', 'KnightShift', 'rookie42',
  'PassedPawn', 'Tempo_Tantrum', 'CaroKannot', 'Sixty_Four', 'blunderbuss', 'Queenside', 'LateNightLu', 'skewer.salad',
  'Pin and Win', 'en_passant_ok', 'GambitGrace', 'Oberon', 'mate_in_one', 'Slow Bullet', 'Petra_K', 'drawish', 'Luft'];
const BOTS = ['Pawnstorm', 'Rookie Rook', 'Clubhouse Knight', 'Tournament Bishop', 'NAGS Max'];
const CONTRACTS = ['promotion', 'bishop-pair', 'long-castle', 'knight-finish', 'clean-sheet', 'under-30'];
const REPORTS = ['Outside assistance', 'Stalling', 'Rating manipulation', 'Inappropriate name'];
// Evening-heavy hours, UTC.
const HOURS = [2, 1, 1, 0, 0, 0, 1, 2, 3, 4, 4, 5, 7, 6, 5, 5, 6, 9, 13, 16, 18, 17, 11, 5];

export function sample({ now, days = 200, people = 170, seed = 11 }) {
  let state = seed >>> 0;
  const rnd = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const chance = (p) => rnd() < p;
  const int = (a, b) => a + Math.floor(rnd() * (b - a + 1));
  const one = (list) => list[Math.floor(rnd() * list.length)];
  const hex = (n) => Array.from({ length: n }, () => '0123456789abcdef'[Math.floor(rnd() * 16)]).join('');
  const weighted = (weights) => {
    let x = rnd() * weights.reduce((a, b) => a + b, 0);
    return weights.findIndex((w) => (x -= w) < 0);
  };
  const today = Math.floor(now / DAY);
  const at = (day) => Math.min(day * DAY + weighted(HOURS) * 3600 + int(0, 3599), now - int(120, 5000));
  // Longer games come up more often. Someone who resigns stops a few moves before the mate.
  const line = (end, resigned) => {
    const choice = SCORES.filter((s) => !end || s.end === end);
    if (!choice.length) return null;
    const { winner, moves } = choice[weighted(choice.map((s) => s.moves.length))];
    return { winner, moves: resigned && winner ? moves.slice(0, -int(1, 4)) : moves };
  };
  const spread = (n, mean) => Array.from({ length: n }, () => Math.round(mean * Math.exp((rnd() + rnd() + rnd() - 1.5) * 1.5)));

  const data = { players: [], accounts: [], sessions: [], games: [], practice: [], activity: [],
    rapid_matches: [], rapid_reports: [], rapid_queue: [], admin_log: [], admin_failures: [] };

  const cast = Array.from({ length: people }, (_, i) => {
    // More people join later on: the square root packs arrivals towards today.
    const joined = Math.min(today, today - days + Math.floor(days * Math.sqrt(rnd())));
    return { id: i + 1, joined, skill: 850 + Math.round((rnd() + rnd()) * 720), keen: 0.12 + rnd() * rnd() * 0.75,
      life: 5 + rnd() * rnd() * 160, cheat: i % 41 === 17, elo: 1200, rated: 0 };
  }).sort((a, b) => a.joined - b.joined).map((p, i) => ({ ...p, id: i + 1,
    name: i < NAMES.length ? NAMES[i] : one(NAMES).slice(0, 11).replace(/[ ._]$/, '') + '_' + (i + 1) }));

  let member = 0;
  for (const p of cast) {
    p.created = at(p.joined);
    if (chance(0.42)) {
      p.member = ++member;
      const inviter = member > 4 && chance(0.28) ? one(cast.filter((x) => x.member && x.member < p.member)) : null;
      const solved = Object.fromEntries(Array.from({ length: chance(0.7) ? int(1, 40) : 0 }, () => ['p' + int(1, 100), chance(0.8) ? 'clean' : 'assisted']));
      const done = Object.fromEntries(CONTRACTS.filter(() => chance(0.35)).map((id) => [id, { count: int(1, 5), first: '2026-01-01', last: '2026-01-02' }]));
      p.account = { member: p.member, player_id: p.id, login_hash: hex(64), identity_hash: null, provider: null,
        joined: Math.min(now - 60, p.created + int(60, DAY * 2)), invite: hex(16), referred_by: inviter?.id ?? null, avatar: one(['N', 'K', 'Q', 'B', 'P', 'R']),
        vote: p.member <= 100 && chance(0.55) ? one(['Openings', 'Openings', 'Endgames', 'Tournaments']) : null,
        progress: JSON.stringify({ puzzles: { solved }, contracts: { contracts: done } }), revision: 1, rapid_elo: 1200, rapid_games: 0 };
    }
  }

  for (let day = today - days; day <= today; day++) {
    const weekend = [0, 6].includes(new Date(day * DAY * 1000).getUTCDay());
    for (const p of cast) {
      const age = day - p.joined;
      if (age < 0 || !(age === 0 || chance(p.keen * Math.exp(-age / p.life) * (weekend ? 1.5 : 1)))) continue;
      for (let n = int(1, chance(0.25) ? 5 : 2); n--;) {
        const finished = Math.max(p.created + 60, at(day));
        if (p.account && finished > p.account.joined && chance(0.45)) {
          const mode = ['practice', 'challenge', 'contract'][weighted([7, 1, 2])];
          const game = line();
          const color = chance(0.5) ? 'w' : 'b';
          data.practice.push({ player_id: p.id, id: hex(32), finished_at: finished, color, opponent: one(BOTS), mode,
            result: game.winner ? (game.winner === color ? 'win' : 'loss') : 'draw', moves: game.moves.join(' '),
            accuracy: chance(0.6) ? int(520, 960) / 10 : null });
          continue;
        }
        const level = Object.keys(LEVELS)[weighted(p.skill < 1300 ? [8, 3, 1, 0.4] : p.skill < 1700 ? [3, 6, 2, 0.8] : [1, 3, 5, 3])];
        const win = p.cheat && chance(0.75) ? 1 : 1 / (1 + 10 ** ((LEVELS[level].elo - p.skill) / 400));
        const roll = rnd();
        const result = roll < win * 0.92 ? 'win' : roll < win * 0.92 + 0.07 ? 'draw' : 'loss';
        const reason = result === 'win' ? 'checkmate' : result === 'draw' ? one(['stalemate', 'repetition', 'repetition', 'material', 'fifty'])
          : ['checkmate', 'resign', 'abandon'][weighted([6, 3, 1.4])];
        const color = chance(0.55) ? 'w' : 'b';
        const winner = result === 'draw' ? null : result === 'win' ? color : color === 'w' ? 'b' : 'w';
        // Older games predate move recording, as in the real table.
        const game = reason !== 'abandon' && (day > today - 45 || p.cheat) ? line(winner ?? reason, reason === 'resign') : null;
        const plies = game ? game.moves.length : reason === 'abandon' ? null : int(9, 58) * 2 + int(0, 1);
        const mine = (i) => (i % 2 === 0) === (color === 'w');
        const human = game ? spread(game.moves.length, 15000) : [];
        const times = game && game.moves.map((_, i) => mine(i) ? (p.cheat ? 2400 + int(-90, 90) : human[i]) : LEVELS[level].ms + int(2, 40));
        // The same rules as anticheat.js: a short win only counts against Expert and Master.
        const strong = ['expert', 'master'].includes(level), sharp = result === 'win' && strong && plies < 50;
        const minor = Object.keys(FLAGS).filter((f) => strong && result === 'win' ? f !== 'short_strong_win' || sharp : !['short_strong_win', 'hot_streak'].includes(f));
        const flags = result === 'loss' ? [] : p.cheat ? ['robotic_timing', ...(sharp ? ['short_strong_win'] : []), ...(chance(0.5) ? ['focus_loss'] : [])]
          : chance(0.05) ? [one(minor)] : [];
        const suspicion = Math.min(100, flags.reduce((sum, f) => sum + FLAGS[f].weight, 0));
        const delta = eloDelta(p.elo, p.rated++, level, result);
        p.elo = Math.round((p.elo + delta) * 10) / 10;
        const old = suspicion >= 40 && day < today - 6;
        const secs = times ? Math.round(times.reduce((sum, t) => sum + t, 0) / 1000) + int(5, 40) : int(180, 2400);
        data.games.push({ id: hex(24), player_id: p.id, level, color, started_at: Math.max(p.created, finished - secs), finished_at: finished,
          result, reason, plies, moves: game?.moves.join(' ') ?? null, times: times ? JSON.stringify(times) : null,
          blurs: flags.includes('focus_loss') ? int(4, 14) : 0, flags: JSON.stringify(flags), suspicion,
          analysis: old && game ? JSON.stringify(checked(plies, p.cheat, suspicion)) : null,
          verdict: old ? (p.cheat ? 'cheat' : 'clean') : null, review_note: null, reviewed_at: old ? finished + 7200 : null, elo_delta: delta, accuracy: chance(0.5) ? int(480, 970) / 10 : null });
      }
    }
  }
  data.games.sort((a, b) => a.finished_at - b.finished_at);

  const members = cast.filter((p) => p.account);
  // Two boards in play now, and a few that nobody came back to.
  for (const [i, ago] of [240, 900, 3 * DAY, 9 * DAY, 20 * DAY].entries()) {
    data.games.push({ id: hex(24), player_id: cast[(i * 7) % cast.length].id, level: one(Object.keys(LEVELS)), color: 'w', started_at: now - ago, finished_at: null,
      result: null, reason: null, plies: null, moves: null, times: null, blurs: null, flags: null, suspicion: 0, analysis: null,
      verdict: null, review_note: null, reviewed_at: null, elo_delta: null, accuracy: null });
  }

  for (let i = 0; i < Math.floor(members.length * 1.6) && members.length > 3; i++) {
    const [a, b] = [one(members), one(members)];
    if (a === b) continue;
    const met = Math.max(a.account.joined, b.account.joined) + 300;
    if (met > now - 3600) continue;
    const created = Math.max(met, at(today - Math.floor(rnd() * rnd() * 40)));
    const reason = one(['Checkmate', 'Checkmate', 'Resignation', 'Time expired']), game = line(null, reason !== 'Checkmate');
    const lost = i % 17 === 9; // the board vanished before a result was posted
    data.rapid_matches.push({ id: hex(32), white: a.id, black: b.id, rated: 0, created, started: created + int(3, 40), finished: lost ? null : created + int(200, 1300),
      winner: lost ? null : game.winner, reason: lost ? null : game.winner ? reason : game.moves.length > 30 ? 'Threefold repetition' : 'Stalemate',
      moves: lost ? null : game.moves.join(' '), times: lost ? null : JSON.stringify(spread(game.moves.length, 5200)), delta: lost ? null : 0, voided: 0 });
  }
  data.rapid_matches.filter((m) => m.created < now - 3 * 3600).slice(-14).forEach((m, i) => {
    if (i % 4) return;
    data.rapid_reports.push({ match: m.id, reporter: m.white, target: m.black, category: REPORTS[(i / 4) % 4], created: m.created + 1500, reviewed: i === 8 ? now - DAY : null });
  });
  const gone = data.rapid_matches.find((m) => !m.finished);
  if (gone) data.rapid_reports.push({ match: gone.id, reporter: gone.black, target: gone.white, category: 'Stalling', created: gone.created + 900, reviewed: null });

  // Opted-in browsers only, and only the last 30 UTC days are ever kept.
  for (let v = 0; v < people * 4; v++) {
    const first = today - Math.floor(30 * rnd());
    const visitor = hex(32), source = ['direct', 'search', 'social', 'referral', 'other'][weighted([9, 5, 6, 3, 1])];
    const loyal = rnd() * rnd();
    const add = (day, event, hits) => data.activity.push({ day, visitor, source, event, hits });
    for (let day = first; day <= today; day++) {
      if (day !== first && !chance(loyal * 0.55)) continue;
      add(day, 'visit', int(1, 6));
      if (!chance(0.55)) continue;
      const plays = int(1, 4);
      add(day, 'play', plays);
      if (chance(0.7)) add(day, 'finish', int(1, plays));
      if (chance(0.3)) add(day, 'puzzle', int(1, 5));
      if (chance(0.06)) add(day, 'share', 1);
      if (day === first && chance(0.12)) add(day, 'signup', 1);
    }
  }

  for (const p of cast) {
    data.players.push({ id: p.id, name: p.name, name_key: p.name.toLowerCase(), key_hash: hex(64), ip_hash: hex(64), created_at: p.created,
      banned: p.cheat && p.joined < today - 30 ? 1 : 0, elo: p.elo, rated_games: p.rated });
    if (!p.account) continue;
    data.accounts.push(p.account);
    if (chance(0.6)) data.sessions.push({ digest: hex(64), player_id: p.id, expires: now + int(1, 29) * DAY });
  }
  const reviewer = hex(64);
  for (const g of data.games.filter((x) => x.verdict)) data.admin_log.push({ at: g.reviewed_at, ip_hash: reviewer, action: 'review', detail: g.id + ' -> ' + g.verdict });
  for (const p of data.players.filter((x) => x.banned)) data.admin_log.push({ at: now - 5 * DAY, ip_hash: reviewer, action: 'ban', detail: String(p.id) });
  data.admin_log.push({ at: now - 7200, ip_hash: hex(64), action: 'failed sign-in', detail: null });
  data.admin_log.sort((a, b) => a.at - b.at);
  return data;
}

const literal = (v) => (v == null ? 'NULL' : typeof v === 'number' ? String(v) : "'" + String(v).replaceAll("'", "''") + "'");
export function toSql(data) {
  const out = [];
  for (const [table, rows] of Object.entries(data)) {
    for (let i = 0; i < rows.length; i += 50) {
      const keys = Object.keys(rows[i]);
      out.push(`INSERT INTO ${table}(${keys.join(',')}) VALUES\n` + rows.slice(i, i + 50).map((r) => '(' + keys.map((k) => literal(r[k])).join(',') + ')').join(',\n') + ';');
    }
  }
  return out.join('\n');
}

export const SIZES = { busy: {}, quiet: { days: 13, people: 6, seed: 5 } };

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const size = SIZES[process.argv[2] ?? 'busy'];
  if (!size) throw new Error('Choose busy or quiet');
  console.log(toSql(sample({ now: Math.floor(Date.now() / 1000), ...size })));
}
