import { CONTRACTS, dailyContract, dayKey, loadCompletions } from './contracts.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const done = loadCompletions();
const today = dayKey();
const daily = dailyContract();

function card(c, href, label, extra = '') {
  const n = done.contracts[c.id]?.count || 0;
  return `<article class="contract-card${extra}">
    <div class="contract-head"><span class="contract-kicker">${esc(c.short)}</span>
      ${n ? `<span class="ch-done">Completed ${n}×</span>` : ''}</div>
    <h3 class="contract-title">${esc(c.title)}</h3>
    <p class="contract-brief">${esc(c.brief)}</p>
    <ul class="contract-rules">${c.rules.map((r) => `<li>${esc(r)}</li>`).join('')}</ul>
    <a class="ch-play" href="${href}" aria-label="${esc(label)}">Play</a></article>`;
}

const dailyDone = done.daily[today] ? '<p class="ch-done">Done today. A new contract starts at 00:00 UTC.</p>' : '';
document.getElementById('daily').innerHTML =
  card(daily, 'play.html?contract=daily', `Play today's contract: ${daily.title}`, ' ch-daily') + dailyDone;
document.getElementById('list').innerHTML = CONTRACTS.map((c) =>
  `<li>${card(c, `play.html?contract=${encodeURIComponent(c.id)}`, `Play ${c.title}`)}</li>`).join('');
