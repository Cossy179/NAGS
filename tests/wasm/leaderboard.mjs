// Regression: node tests/wasm/leaderboard.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const nodes = new Map();
const element = () => ({ dataset: {}, value: '', textContent: '', disabled: false });
const get = (id) => {
  if (!nodes.has(id)) nodes.set(id, element());
  return nodes.get(id);
};
const card = get('profile');
const document = {
  activeElement: null,
  getElementById: get,
  createElement: element,
  body: { append() {} },
};
card.querySelector = (selector) => nodes.get(selector.slice(1)) ?? null;
Object.defineProperty(card, 'innerHTML', { set(html) {
  if (document.activeElement === nodes.get('joinName')) document.activeElement = null;
  // innerHTML replaces the elements rather than resetting them in place.
  for (const id of ['joinForm', 'joinName', 'joinErr', 'ratedToggle']) {
    nodes.delete(id);
    if (html.includes('id="' + id + '"')) get(id);
  }
} });

let nicknameTaken = true;
const response = (status, data) => ({ ok: status < 400, status, json: async () => data });
const fetch = async (url) => {
  if (url.endsWith('/api/leaderboard')) {
    return response(200, { winners: [], losers: [], recent: [], totals: {}, updated: 0 });
  }
  if (url.endsWith('/api/players')) {
    return nicknameTaken
      ? response(409, { error: 'Nickname taken' })
      : response(201, { name: 'Knight', id: 'test', key: 'test' });
  }
  throw new Error('Unexpected request: ' + url);
};
const src = readFileSync(new URL('../../web/leaderboard.js', import.meta.url), 'utf8')
  .replace(/^import .*$/m, "const API_URL = 'https://example.invalid';")
  .replace(/^export /gm, '');
const { renderProfile, poll } = runInNewContext(src + '\n({ renderProfile, poll })', {
  document, fetch, setTimeout: () => 1, clearTimeout() {},
  localStorage: { getItem: () => null, setItem() {} },
});

renderProfile();
const input = get('joinName');
input.value = 'Knight';
document.activeElement = input;
await poll();
assert.equal(get('joinName'), input, 'a poll must keep the nickname input mounted');
assert.equal(input.value, 'Knight');
assert.equal(document.activeElement, input);

const submit = () => get('joinForm').onsubmit({ preventDefault() {}, submitter: element() });
await submit();
assert.equal(get('joinErr').textContent, 'Nickname taken');
await poll();
assert.equal(get('joinErr').textContent, 'Nickname taken', 'a poll must keep the sign-up error visible');
nicknameTaken = false;
await submit();
assert.ok(!nodes.has('joinForm') && nodes.has('ratedToggle'), 'successful sign-up renders the rated profile');
console.log('Leaderboard sign-up regression passed.');
