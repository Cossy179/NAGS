// Contract briefing card + live progress + game-over verdict. Imported by app.js
// only when ?contract= is present. Casual only: no engine, no rating code, no rated storage keys.
import { evaluate, recordCompletion, dayKey } from './contracts.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const LABEL = { open: 'In progress', met: 'On track', failed: 'Failed', success: 'Completed' };

// opts.daily: this is today's daily contract. opts.storage: override for tests.
export function mountContract(rootEl, contract, opts = {}) {
  const doc = rootEl.ownerDocument || document;
  const card = doc.createElement('section');
  card.className = 'contract-card';
  card.setAttribute('aria-labelledby', 'contractTitle');
  card.innerHTML = `
    <div class="contract-head">
      <span class="contract-kicker">${opts.daily ? 'Daily contract' : 'Contract'}</span>
      <span class="contract-state" data-state="open">${LABEL.open}</span>
    </div>
    <h2 class="contract-title" id="contractTitle">${esc(contract.title)}</h2>
    <p class="contract-brief">${esc(contract.brief)}</p>
    <ul class="contract-rules">${contract.rules.map((r) => `<li>${esc(r)}</li>`).join('')}</ul>
    <p class="contract-note">You can win the game and still fail the contract. Contract games are casual.</p>
    <p class="contract-progress" aria-live="polite"></p>`;
  rootEl.appendChild(card);
  const stateEl = card.querySelector('.contract-state');
  const progEl = card.querySelector('.contract-progress');
  let recorded = null; // signature of the game already recorded

  function update(game) {
    const v = evaluate(contract, game);
    stateEl.dataset.state = v.state;
    stateEl.textContent = LABEL[v.state];
    progEl.textContent = v.state === 'failed' ? v.reason : v.progress;
    card.dataset.state = v.state;
    return v;
  }

  function showResult(game) {
    const v = update(game);
    const ok = v.state === 'success';
    if (ok) {
      const sig = (game.moves || []).map((m) => m.san).join(' ');
      if (recorded !== sig) {
        recorded = sig;
        recordCompletion(contract.id, dayKey(), opts.storage, { daily: !!opts.daily });
      }
    }
    const html = `<div class="contract-result" data-state="${v.state}">
      <div class="contract-result-head"><span class="contract-kicker">Contract</span>
        <strong>${esc(contract.title)}: ${ok ? 'Completed' : 'Failed'}</strong></div>
      <p>${esc(v.reason)}</p></div>`;
    return { html, verdict: v };
  }

  return { update, showResult, destroy() { card.remove(); }, el: card };
}
