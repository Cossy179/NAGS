import { restoreProgress } from './platform.js';
import { CONTRACTS, dailyContract, dayKey, loadCompletions } from './contracts.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const done = loadCompletions(await restoreProgress());
const today = dayKey();
const daily = dailyContract();
const count = (c) => Number(done.contracts[c.id]?.count) || 0;
const times = (n) => (n === 1 ? 'once' : `${n} times`);
const rules = (c) => `<ol class="ch-rules">${c.rules.map((r) => `<li>${esc(r)}</li>`).join('')}</ol>`;

const dn = count(daily);
document.getElementById('daily').innerHTML = `<article class="dark-plate ch-daily" aria-labelledby="dailyTitle">
  <div>
    <h2 class="ch-daily-title print" id="dailyTitle">${esc(daily.title)}</h2>
    <p class="ch-daily-brief">${esc(daily.brief)}</p>
  </div>
  <div>
    ${rules(daily)}
    <a class="tile tile--mat" href="play.html?contract=daily" aria-label="Play today's contract: ${esc(daily.title)}">Play today's contract <span class="arrow" aria-hidden="true"></span></a>
    <p class="ch-meta">${done.daily[today] ? 'Done today. ' : ''}Today's contract changes at 00:00 UTC${dn ? `. You've completed it ${times(dn)}` : ''}.</p>
  </div>
</article>`;

document.getElementById('list').innerHTML = CONTRACTS.map((c) => {
  const n = count(c);
  return `<li class="ch-row">
    <div>
      <h3 class="ch-name print">${esc(c.title)}</h3>
      <p class="ch-short">${esc(c.short)}</p>
      ${c.id === daily.id ? '<span class="ch-today">Today\'s contract</span>' : ''}
    </div>
    <div><p class="ch-brief">${esc(c.brief)}</p>${rules(c)}</div>
    <div class="ch-act">
      <a class="tile tile--line" href="play.html?contract=${encodeURIComponent(c.id)}" aria-label="Play ${esc(c.title)}">Play <span class="arrow" aria-hidden="true"></span></a>
      ${n ? `<span class="ch-done">Completed ${times(n)}</span>` : ''}
    </div>
  </li>`;
}).join('');
