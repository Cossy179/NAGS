# NAGS player accounts

## Try the complete site locally

Use Node 24, Emscripten 4.0.10 and the existing browser build. From the repository root run

```bash
emcmake cmake -S . -B build-wasm
cmake --build build-wasm -j
(cd worker && npm ci && npm run test:local)
worker/preview.sh
```

Visit http://127.0.0.1:3000/NAGS/account.html or start from /NAGS/challenge.html.
The preview copies the built engine and static assets into worker/.wrangler/preview, uses a separate local D1 there and disables Google and mail. Local profiles persist between preview runs. Never use production keys or real user data in a preview.

For a browser check, install Playwright in a temporary directory. While the preview is running, run the following from the root in another terminal.

```bash
dependencies=$(mktemp -d)
npm install --prefix "$dependencies" playwright
"$dependencies/node_modules/.bin/playwright" install chromium
NODE_PATH="$dependencies/node_modules" node tests/wasm/e2e-platform.cjs
```

The test blocks external requests. It plays a guest challenge, saves the result, downloads a PNG, replays moves, solves a puzzle and signs in on a second device. An existing Chromium executable can be specified with CHROMIUM_PATH. The Worker tests cover real SQL transactions, old nickname upgrades, invalid and expired credentials, account isolation, rating integrity, progress conflicts, provider callbacks with mocked responses, founder limits and aggregate analytics.

## Production rollout

The **Web (WASM)** workflow tests the account flows with local D1 and Chromium on pull requests. It checks board colours, square dimensions, control placement on desktop and phones in portrait and landscape, nickname upgrades and retrying after an outage. Pull requests have no deployment step.

After a merge to the default branch, the workflow checks the public API before publishing Pages. It checks the community response, browser preflight for registration, rejection of unauthenticated profiles and leaderboard compatibility. These checks never register a player or use a founder slot. If they fail, the workflow prints a warning and skips Pages. **The existing website remains live.** This applies to subsequent web releases too.

### Release using GitHub Actions

1. Confirm that the D1 binding in worker/wrangler.toml and the Worker URL in web/config.js point to the intended production account. In repository Settings → Secrets and variables → Actions, configure `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`. Scope the token to the NAGS account with Workers Scripts Edit and D1 Edit.
2. After merge, choose Actions → Web (WASM) → Run workflow on `main`. Select **Apply production D1 migrations and deploy the Worker before Pages**. Leave it unchecked for a Pages-only release against an already deployed API.
3. The manual release records a D1 Time Travel bookmark in the job log, applies pending migrations through 0004 and deploys the Worker. If deployment or verification fails, Pages stays unchanged. Review the job log and retry after correcting the issue. The deployment credentials are scoped to the manual migration and deployment step.
4. Verify the live account page, sign in with a registered profile on a second device, replay a game and check a rated result. Test each enabled provider separately. Registrations on production count toward the first 100. Existing nicknames retain their identity until upgraded.

### Release using Wrangler

An authenticated operator can also release the backend from the reviewed checkout before merging. The old Pages client is compatible with the new Worker. Run these from the repository root.

```bash
cd worker
npm ci
npx wrangler whoami
npx wrangler d1 time-travel info nags-leaderboard
npm run db:migrate
npm run deploy
node check-release.mjs
```

If the web changes have already merged, rerun **Web (WASM)** on `main` with the deployment checkbox off. If a rollback becomes necessary, restore the previous static site first. Keep the session-aware Worker and additive schema available to upgraded players. The old Worker cannot authenticate upgraded credentials.

## Optional sign-in providers

Google needs a Web Application OAuth client. Set its authorised redirect URI exactly to ACCOUNT_URL in wrangler.toml, currently https://cossy179.github.io/NAGS/account.html. The server exchanges the authorisation code using PKCE and requests only the OpenID subject. For email, verify a sending domain with Resend, set MAIL_FROM to a verified sending address and disable link tracking. Enter values in Wrangler's interactive prompts, never in client configuration or source files.

```bash
npx wrangler secret put GOOGLE_CLIENT_ID
npx wrangler secret put GOOGLE_CLIENT_SECRET
npx wrangler secret put RESEND_API_KEY
npx wrangler secret put MAIL_FROM
```

Each pair enables its own button. Test in the same browser within ten minutes. A link or OAuth state can only be redeemed once. A verified identity can be linked to a single player and each account can link one provider. A nickname alone never proves ownership. If moving to another origin, update the redirect URI, CORS, frontend API URL and content security policies together. Browser storage does not transfer between origins. Let legacy players upgrade on their original origin first.

## Data and operating limits

- The private 48-character key is displayed once. The service stores its digest, a digest of any linked identity, and separate session digests. The browser stores a 30-day bearer credential in local storage. Anyone with the private key can sign in. Replace a lost or exposed key from an active session or through a linked provider. Without either, recovery is unavailable. A session can sign out other devices by rotating the key.
- GitHub Pages shares an origin with other projects under this GitHub account. Only host trusted scripts on that origin. For stronger isolation, plan a dedicated origin and a same-site API with HttpOnly cookies before introducing billing. Shared devices retain local training caches and unsent games after logout. Clearing site data removes them.
- Guests can bring their latest completed casual game and training progress into a profile. A successful import clears the guest copy. Finished practice games are replayed for legality but are self-reported. Their results and review scores never affect public Elo. Rated games retain the existing moderation and anti-cheat path. Old records without a move list have no replay.
- The first 100 registered profiles receive founder benefits, including private-key registrations. A registration is not proof of a unique human. Current limits allow five registration attempts per network per UTC day and three emails per address per hour, with a default global cap of 80 emails per day. Consider a human check before a large campaign.
- Browser analytics are off by default. The admin panel needs the existing ADMIN_TOKEN. Its player, game and profile figures count the server's own records. Only its **Visitors** view depends on browser analytics: it covers opted-in browsers over the last 30 days and may be biased by consent at registration. Its return chart counts another visit on exactly that many UTC days after the first one seen in the window. A scheduled Worker prunes expired sessions, sign-in challenges, rate limits and events older than the 30-day window.
- Review the privacy notice, account deletion process and provider data handling before public promotion. There is no self-service account deletion or paid service in this version.

## First month

| Period | Experiment | Measure |
| --- | --- | --- |
| Days 1–7 | Invite a small group to play Pawnstorm as guests. Watch where they stop between the result screen and saving a game. | Starts, finishes and saved profiles |
| Days 8–14 | Share one real game clip with the prompt “Can you beat Clubhouse Knight without a hint?” Link to challenge.html?bot=b1000. | Shares and registrations from invitations |
| Days 15–21 | Show a tactic from an actual game and the move that would have prevented it. Link to training.html and the daily puzzle. | Puzzle solves and day-seven return |
| Days 22–30 | Ask founders to vote on their next training feature. Compare their votes with where they spend time and interview volunteers. | Votes and returning players |

Use actual results in clips. Publish only with permission from anyone identifiable. Keep free play and review available while validating demand for any paid coaching.
