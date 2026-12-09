# NAGS leaderboard API

Cloudflare Worker + D1 database behind the leaderboard on the play page
(`web/leaderboard.js`, enabled by `API_URL` in `web/config.js`).

Deployed at https://nags-leaderboard.nags-chess.workers.dev.

## Deploy

Needs a Cloudflare API token with Workers Scripts: Edit and D1: Edit.

```bash
cd worker && npm ci
export CLOUDFLARE_API_TOKEN=...
npx wrangler d1 migrations apply nags-leaderboard --remote   # after adding a migration  (0002 adds Elo ratings)
npx wrangler deploy
```

## Test locally

```bash
echo 'SIGNUPS_PER_IP_PER_DAY = "1000"' > .dev.vars
npx wrangler d1 migrations apply nags-leaderboard --local
npx wrangler dev --local --port 8787 &
API=http://localhost:8787 node test/api.test.mjs
```

Point the page at it by setting `API_URL` in `web/config.js` to `http://localhost:8787`
and serving `web/` (with `nags.js`/`nags.wasm`) on port 8765, which the Worker allows.
