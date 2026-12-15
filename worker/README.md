# NAGS leaderboard API

Cloudflare Worker + D1 database behind the leaderboard on the play page
(`web/leaderboard.js`, enabled by `API_URL` in `web/config.js`).

Deployed at https://nags-leaderboard.nags-chess.workers.dev.

For account setup, private keys, optional Google and email sign-in, local preview and rollout order, see the [player launch guide](../docs/player-launch.md).

## Deploy

Needs a Cloudflare API token with Workers Scripts: Edit and D1: Edit.
Apply the admin/anti-cheat migration (0002) before the Elo migration (0003), followed by player accounts (0004).
Deploy the updated Worker before publishing the matching Pages frontend.
Pages waits for the public API checks to pass. The manual Web (WASM) workflow can migrate D1 and deploy the Worker from the default branch using the Actions secrets described in the launch guide.

```bash
cd worker && npm ci
export CLOUDFLARE_API_TOKEN=...
npx wrangler d1 time-travel info nags-leaderboard
npm run db:migrate
npm run deploy
node check-release.mjs
```

## Test locally

Local account and leaderboard regressions use `npm run test:local` from `worker/` after `npm ci` (Node 24).

```bash
echo 'SIGNUPS_PER_IP_PER_DAY = "1000"' > .dev.vars
npx wrangler d1 migrations apply nags-leaderboard --local
npx wrangler dev --local --port 8787 &
API=http://localhost:8787 node test/api.test.mjs
```

Point the page at it by setting `API_URL` in `web/config.js` to `http://localhost:8787`
and serving `web/` (with `nags.js`/`nags.wasm`) on port 8765, which the Worker allows.

## Admin panel and anti-cheat

`web/admin.html` (published with the site at `/admin.html`) lists every rated game
with its moves, per-move times and anti-cheat flags. From it you can rule a game
as cheating, which removes it from the leaderboard, and ban a player, which hides
them and stops them starting rated games.

**Enable it** with a long random token, stored as a Worker secret (never in git):

```bash
openssl rand -hex 32                      # copy the output; this is your admin password
npx wrangler secret put ADMIN_TOKEN       # paste it when asked
npx wrangler d1 time-travel info nags-leaderboard
npm run db:migrate
npm run deploy
node check-release.mjs
```

With no `ADMIN_TOKEN` (or one shorter than 32 characters), every admin route returns 404.

How the admin side is protected:

- The token is 256 bits of randomness, compared in constant time; there are no
  usernames or passwords to guess, and no cookies, so requests can't be forged cross-site.
- 5 wrong tokens lock that network out for 15 minutes; 30 failures in an hour lock
  admin sign-in for everyone. Every failed sign-in and admin action goes in an audit log.
- The page loads no third-party code (strict CSP), shows server data only as text,
  refuses to run inside a frame, and keeps the token only for the open tab.
- For a second layer, put `/api/admin/*` behind Cloudflare Access (Zero Trust →
  Access → Applications), so only your login can even reach it.

If the token might have leaked, run `npx wrangler secret put ADMIN_TOKEN` with a new one.

**Anti-cheat.** The engine runs in the player's browser, so nothing it reports can
be fully trusted; the checks flag games for a person to review rather than judge them.

- Live, on every rated win/draw (`src/anticheat.js`): engine moves faster than the
  level allows (tampered engine), per-move times that don't match the real game
  length or are missing, bot-like even move timing, leaving the tab on your own
  turn (looking up moves), very short wins against Expert/Master, and win streaks
  at strong levels. Flags add up to a 0–100 suspicion score; 40+ shows as "flagged".
- Offline, with real engines (`tools/anticheat.py`): re-checks that the engine's
  moves are ones NAGS would actually play, and measures how often the player's moves
  match a strong engine's choice and their average centipawn loss:

  ```bash
  pip install chess
  NAGS_ADMIN_TOKEN=... python tools/anticheat.py --nags build/nags_enhanced --strong stockfish
  ```
