#!/usr/bin/env bash
# Serve Pages and an isolated local D1 on a single origin.
#
# To fill the admin panel with made-up data, choose a sample (busy or quiet) and a
# throwaway token. It gets a fresh database of its own every time:
#   ADMIN_TOKEN=$(openssl rand -hex 24) SAMPLE=busy PORT=3001 worker/preview.sh
set -euo pipefail
cd "$(dirname "$0")"
build="${1:-../build-wasm}"
scratch=".wrangler/preview${SAMPLE:+-$SAMPLE}"
port="${PORT:-3000}"
mkdir -p "$scratch/site/NAGS"
cp -R ../web/* "$build/nags.js" "$build/nags.wasm" "$scratch/site/NAGS/"
echo 'export const API_URL = location.origin;' > "$scratch/site/NAGS/config.js"
if [ -n "${SAMPLE:-}" ]; then rm -rf "$scratch/state"; fi
npx wrangler d1 migrations apply nags-leaderboard --local --persist-to "$scratch/state" </dev/null
if [ -n "${SAMPLE:-}" ]; then
  node test/sample.mjs "$SAMPLE" > "$scratch/sample.sql"
  npx wrangler d1 execute nags-leaderboard --local --persist-to "$scratch/state" --file "$scratch/sample.sql" </dev/null
fi
npx wrangler dev --local --port "$port" --ip 127.0.0.1 --inspector-port "$((port + 6000))" --persist-to "$scratch/state" \
  --assets "$scratch/site" --var SIGNUPS_PER_IP_PER_DAY:500 \
  --var ACCOUNT_URL:http://127.0.0.1:$port/NAGS/account.html \
  --var RESEND_API_KEY: --var GOOGLE_CLIENT_SECRET: ${ADMIN_TOKEN:+--var "ADMIN_TOKEN:$ADMIN_TOKEN"}
