// Homepage static checks: node tests/wasm/home.mjs (no dependencies).
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'web');
const html = readFileSync(join(root, 'index.html'), 'utf8');
let failed = 0;
const check = (ok, msg) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${msg}`); if (!ok) failed++; };

const attrs = [...html.matchAll(/\s(href|src)\s*=\s*["']([^"']*)["']/gi)].map(m => m[2]);
const hrefs = [...html.matchAll(/\shref\s*=\s*["']([^"']*)["']/gi)].map(m => m[1]);
const scripts = [...html.matchAll(/<script\b[^>]*\bsrc\s*=\s*["']([^"']*)["']/gi)].map(m => m[1]);

for (const bad of ['nags.js', 'engine-worker', 'app.js', 'leaderboard.js', 'chess.js'])
  check(!html.includes(bad), `no reference to ${bad}`);
check(scripts.length === 0 || scripts.every(s => /^home\.js$/.test(s)), `only home.js may be an external script (${scripts.join(', ') || 'none'})`);
const absolute = attrs.filter(u => u.startsWith('/'));
check(absolute.length === 0, `all href/src relative${absolute.length ? ': ' + absolute.join(', ') : ''}`);
for (const need of ['./', 'play.html', 'puzzles.html', 'puzzles.html#daily', 'challenges.html', 'play.html?contract=daily', 'account.html', 'challenge.html'])
  check(hrefs.includes(need), `link to ${need}`);
check(hrefs.some(h => h.startsWith('https://github.com/')), 'GitHub link');

const nav = html.match(/<nav\b[^>]*class=["'][^"']*\bsite-nav\b[^>]*>([\s\S]*?)<\/nav>/i);
check(!!nav && /aria-label=["']Main["']/.test(nav[0]), 'shared nav present with aria-label="Main"');
if (nav) {
  for (const h of ['./', 'play.html', 'puzzles.html', 'challenges.html']) check(nav[1].includes(`href="${h}"`), `nav links to ${h}`);
  check(/<a href="\.\/"[^>]*aria-current="page"/.test(nav[1]), 'Home marked aria-current="page"');
}
check(/class=["']skip-link["']/.test(html), 'skip link present');
check(/<h1\b/.test(html), 'has h1');
check(/location\.replace\(\s*'play\.html'\s*\+\s*location\.search\s*\+\s*location\.hash/.test(html), 'legacy query/hash forwarding');
check(/<a\b[^>]*href="play\.html"[^>]*>\s*Play now/.test(html), 'Play now opens the casual game at play.html');
for (const banned of [/multiplayer/i, /call your shot/i])
  check(!banned.test(html), `does not advertise ${banned}`);

if (failed) { console.error(`${failed} check(s) failed`); process.exit(1); }
console.log('home: all checks passed');
