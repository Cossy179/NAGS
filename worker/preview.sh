#!/usr/bin/env bash
# Serve Pages and an isolated local D1 on a single origin.
set -euo pipefail
cd "$(dirname "$0")"
build="${1:-../build-wasm}"
scratch=.wrangler/preview
port="${PORT:-3000}"
mkdir -p "$scratch/site/NAGS"
cp -R ../web/* "$build/nags.js" "$build/nags.wasm" "$scratch/site/NAGS/"
echo 'export const API_URL = location.origin;' > "$scratch/site/NAGS/config.js"
npx wrangler d1 migrations apply nags-leaderboard --local --persist-to "$scratch/state" </dev/null
npx wrangler dev --local --port "$port" --ip 127.0.0.1 --persist-to "$scratch/state" \
  --assets "$scratch/site" --var SIGNUPS_PER_IP_PER_DAY:500 \
  --var ACCOUNT_URL:http://127.0.0.1:$port/NAGS/account.html \
  --var RESEND_API_KEY: --var GOOGLE_CLIENT_SECRET:
