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

## Play a Friend

The Worker owns unrated 10+0 games in a SQLite-backed Durable Object per room. After merge, run **Web (WASM)** on `main` with `deploy_worker` checked. Wrangler registers the `FRIENDS` binding and the `friends-v1` migration. Pages waits for the private rapid capability check. The D1 quota limits room creation to 60 requests per network per hour. Private results never enter the bot rating or leaderboard tables.

A guest opens `friend.html` with the room ID and invitation in the fragment. The first guest to press Join claims Black. Each browser keeps its own random seat key in local storage. Reopen the same link in the same browser to reconnect. The server stores hashes of the invitation and keys. Clearing site data loses the seat. A waiting room expires after 24 hours. Finished games remain available for replay and PGN download until a rematch replaces the round or 24 hours pass.

Both players must be connected to start the clock. Thereafter disconnects do not pause it. Each move must match the current seat, round, ply and legal position. Server alarms enforce flag fall even if both sockets disconnect. Rematch offers specify the Contract and require the other seat to accept the same terms.

For local checks, run `worker/preview.sh` from the repository root with the WASM build available. Run `node tests/wasm/e2e-friends.cjs` and `node tests/wasm/e2e-daily.cjs` with Playwright and chess.js installed as in the web workflow. Run `npm run test:local` from `worker/` for rules and clock coverage.

## Public rapid and fair play

The same release applies `0005_rapid.sql`. Public play needs a NAGS account. The queue uses a transactional D1 batch to match two distinct, unblocked profiles and one room per pairing. The browser polls every three seconds. Stale searches drop out after 15 seconds, and an unstarted pairing expires after one minute. Once both players connect, the Worker uses the same board and clock rules as private games. Public games end after one round.

The single queue defaults to **unrated**. Before switching to ranked, configure a long random `ADMIN_TOKEN` as described below, confirm that a moderator can review reports, and check that players are regularly finding games. Set `RAPID_RANKED` to `"true"` in the Worker configuration and redeploy to switch the queue. With no valid admin secret it stays unrated. Set it back to `"false"` and redeploy to stop new ranked pairings. Existing games retain their terms.

- Rapid Elo starts at 1200 with K=32. Only the Worker can finish a game. A database trigger applies both players' changes once. Bot ratings remain independent. Ranked games exclude same-network pairings and opponents who finished a ranked game together in the previous 24 hours.
- **Report & block** records the complaint for the current opponent and prevents future pairings. In `admin.html`, open **Fair play**. **Replay** shows the server's moves and the time spent on each one. Close the report, void the result to reverse its original rating changes, or ban a player. A report alone never changes a result. The site restricts its analysis engine during a public game. These measures cannot detect all outside assistance.
- Account history in the library combines bot and public games. Private replays, guest games, imported studies and one-move practice puzzles stay in local browser storage, scoped to the current profile or guest. Export PGN to keep a copy before clearing site data. PGN import reads one game at a time and uses its main line.

The local browser checks also include `tests/wasm/e2e-rapid.cjs` and `tests/wasm/e2e-analysis.cjs`. The Worker tests exercise both queue settings against the SQL migrations, including a full ranked game and rating reversal.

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

`web/admin.html` (published with the site at `/admin.html`) shows how the site is
doing and what needs a decision:

- **Overview**, **Players** and **Games** chart the last 7 days, 28 days, 12 weeks,
  52 weeks or all time, next to the period before. These come from the server's own
  records. Guests' casual games stay on their own device, so they aren't counted.
- **Visitors** covers the last 30 days, and only browsers that agreed to analytics.
- **Fair play** lists the games and reports waiting for you. Replay a rated game with
  its move times and anti-cheat flags, then rule it clean or cheating. Cheating removes
  it from the leaderboard. A ban hides a player and stops them starting rated games.
- **Log** lists every decision and every failed sign-in.

Days are UTC. Each chart reads out its values on hover, touch or with the arrow keys,
and most can be switched to a table. The numbers are read-only counts
(`src/analytics.js`), need no migration and never include keys, networks or browser IDs.
The page and the Worker are published separately, in either order: until the Worker has
the numbers, the page shows lifetime totals and all of Fair play and Log still work.

To see it full of made-up data on your own machine:

```bash
export ADMIN_TOKEN=$(openssl rand -hex 24)     # a throwaway one, never the live token
SAMPLE=busy PORT=3001 worker/preview.sh        # or SAMPLE=quiet; from the repository root
echo "$ADMIN_TOKEN"                            # sign in at http://127.0.0.1:3001/NAGS/admin.html
node tests/wasm/e2e-admin.cjs                  # with the same ADMIN_TOKEN, in another terminal
```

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
