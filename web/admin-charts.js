// Charts for the admin panel: plain SVG and HTML, no library and no build step.
//
// Bars are cut into countable blocks: with few games each block is one game, and
// the block's worth grows with the numbers. Every chart reads out its values on
// hover, touch and arrow keys. Server text is only ever inserted as text.

const NS = 'http://www.w3.org/2000/svg';
const flat = (kids) => kids.flat(Infinity).filter((k) => k != null && k !== false).map((k) => (k instanceof Node ? k : String(k)));

function dress(node, props, kids) {
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === 'vars') for (const [name, value] of Object.entries(v)) node.style.setProperty(name, value);
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : v);
  }
  node.append(...flat(kids));
  return node;
}
export const el = (tag, props = {}, ...kids) => dress(document.createElement(tag), props, kids);
export const svg = (tag, props = {}, ...kids) => dress(document.createElementNS(NS, tag), props, kids);
export const icon = (name) => svg('svg', { class: 'icon', viewBox: '0 0 24 24', 'aria-hidden': 'true' }, svg('use', { href: '#i-' + name }));

const whole = new Intl.NumberFormat('en-GB');
export const num = (n) => whole.format(Math.round(n ?? 0));
export const share = (part, all) => {
  if (!all) return '0%';
  const p = (100 * part) / all;
  return p > 0 && p < 1 ? '<1%' : p < 100 && p > 99 ? '99%' : Math.round(p) + '%';
};
export const sum = (list) => list.reduce((a, b) => a + b, 0);

// ------------------------------------------------------------- the readout
const tip = el('div', { class: 'tip', 'aria-hidden': 'true' });
const voice = el('p', { class: 'sr', role: 'status' });
document.body.append(tip, voice);
tip.hidden = true;
const hideTip = () => { tip.hidden = true; };
document.addEventListener('scroll', hideTip, { capture: true, passive: true });

function showTip(host, x, y, { title, rows = [], note }) {
  // An open dialog sits above the page, so the readout has to move into it.
  const home = host.closest('dialog') ?? document.body;
  if (tip.parentNode !== home) home.append(tip);
  tip.replaceChildren(el('b', {}, title), ...rows.map(([name, value, color]) =>
    el('p', {}, el('i', { vars: { '--c': color ?? 'transparent' } }), el('strong', {}, value), el('span', {}, name))), ...(note ? [el('small', {}, note)] : []));
  tip.hidden = false;
  const { offsetWidth: w, offsetHeight: h } = tip, gap = 16;
  tip.style.left = Math.max(8, x + gap + w > innerWidth - 8 ? x - gap - w : x + gap) + 'px';
  tip.style.top = Math.min(innerHeight - h - 8, Math.max(8, y - h / 2)) + 'px';
}
const spoken = ({ title, rows = [], note }) => [title, ...rows.map(([name, value]) => name + ' ' + value), note].filter(Boolean).join(', ');

// Connects a plot to the readout. `find` turns a point into an index, `where`
// does the reverse for the keyboard, `mark` lights up what is being read.
function readout(host, { count, find, where, mark, text, pick, across = 1 }) {
  let at = null;
  const set = (i, x, y, aloud) => {
    if (i == null) { at = null; if (drawn()) mark(null); hideTip(); return; }
    if (i !== at) mark(i);
    at = i;
    const detail = text(i);
    if (aloud) voice.textContent = spoken(detail);
    if (x == null) {
      const box = host.getBoundingClientRect(), [px, py] = where(i);
      x = box.left + px;
      y = box.top + py;
    }
    showTip(host, x, y, detail);
  };
  // A plot is drawn a moment after it joins the page. A pointer may already be on it.
  const drawn = () => host.childElementCount > 0;
  const point = (ev) => {
    if (!drawn()) return;
    const box = host.getBoundingClientRect();
    set(find(ev.clientX - box.left, ev.clientY - box.top), ev.clientX, ev.clientY);
  };
  host.addEventListener('pointermove', point);
  host.addEventListener('pointerdown', point);
  host.addEventListener('pointerleave', () => set(null));
  host.addEventListener('blur', () => set(null));
  host.addEventListener('focus', () => { if (drawn() && host.matches(':focus-visible')) set(at ?? count - 1, null, null, true); });
  if (pick) host.addEventListener('click', () => { if (at != null) pick(at); });
  const moves = { ArrowLeft: (i) => i - 1, ArrowRight: (i) => i + 1, Home: () => 0, End: () => count - 1 };
  if (across > 1) Object.assign(moves, { ArrowUp: (i) => i - across, ArrowDown: (i) => i + across });
  host.addEventListener('keydown', (ev) => {
    if (!drawn()) return;
    if (ev.key === 'Escape' && at != null) set(null);
    else if ((ev.key === 'Enter' || ev.key === ' ') && pick && at != null) pick(at);
    else if (Object.hasOwn(moves, ev.key)) {
      const next = moves[ev.key](at ?? count - 1);
      if (next >= 0 && next < count) set(next, null, null, true);
    } else return;
    // The readout has used this key. Don't also scroll the page or close a dialog.
    ev.preventDefault();
    ev.stopPropagation();
  });
}

// A focusable box that redraws itself when its width changes.
function plot(label, height, draw, props = {}) {
  const host = el('div', { class: 'plot', tabindex: 0, role: 'img', 'aria-label': label + '. Use the arrow keys to read each value.', ...props });
  if (height) host.style.height = height + 'px';
  let width = 0;
  new ResizeObserver(([entry]) => {
    const next = Math.floor(entry.contentRect.width);
    if (!next || next === width) return;
    const fresh = !width;
    width = next;
    host.replaceChildren(draw(next, fresh));
  }).observe(host);
  return host;
}

// -------------------------------------------------------------- scales
export function scale(max, wanted = 4) {
  const rough = Math.max(1, max / wanted), power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= rough - 1e-9);
  return { step, top: Math.max(step, Math.ceil(max / step - 1e-9) * step) };
}
// The smallest round number whose block is still tall enough to count.
function blockOf(top, height) {
  for (let power = 1; ; power *= 10) for (const m of [1, 2, 5]) if ((m * power * height) / top >= 9) return m * power;
}
// One bar from `low` to `high`, cut at every multiple of `block`.
function blocks(x, w, low, high, y, block, last) {
  let d = '';
  for (let a = low; a < high - 1e-9;) {
    const b = block === Infinity ? high : Math.min(high, (Math.floor(a / block + 1e-9) + 1) * block), end = b >= high - 1e-9;
    const bottom = y(a) - (a > 0 ? 1 : 0), roof = Math.min(bottom - 1, y(b) + (end && last ? 0 : 1));
    const r = end && last ? Math.min(3, w / 2, bottom - roof) : 0;
    d += `M${x} ${bottom}V${roof + r}q0 ${-r} ${r} ${-r}h${w - 2 * r}q${r} 0 ${r} ${r}V${bottom}z`;
    a = b;
  }
  return d;
}
const label = (x, y, text, anchor = 'middle', cls = 'tick') => svg('text', { x, y, class: cls, 'text-anchor': anchor }, text);
function frame(w, height, { left, top, step, y, axis }) {
  const g = svg('svg', { width: w, height, viewBox: `0 0 ${w} ${height}` });
  for (let v = 0; v <= top + 1e-9; v += step) {
    g.append(svg('path', { class: v ? 'rule' : 'rule base', d: `M${left} ${Math.round(y(v)) + 0.5}H${w}` }), label(left - 8, y(v) + 4, axis(v), 'end'));
  }
  return g;
}
// As many names as fit without touching, counted back from the newest.
function names(g, slots, left, slotW, w, y) {
  const widest = Math.max(...slots.map((s) => s.name.length)) * 6.8 + 14, every = Math.max(1, Math.ceil(widest / slotW));
  slots.forEach((slot, i) => {
    if ((slots.length - 1 - i) % every) return;
    const half = slot.name.length * 3.4, cx = left + (i + 0.5) * slotW;
    g.append(cx + half > w ? label(w, y, slot.name, 'end') : cx - half < 0 ? label(0, y, slot.name, 'start') : label(cx, y, slot.name));
  });
}

// -------------------------------------------------------------- columns
// slots:  [{ name, full, values: [one per series], before?, partial?, note? }]
// series: [{ name, color }]
export function columns({ name, slots, series, before, height = 270, least = 4, format = num, axis = format, across, marks = [], figures = true, pick }) {
  const high = (s) => sum(s.values), max = Math.max(least, ...slots.map((s) => Math.max(high(s), s.before ?? 0)));
  const { step, top } = scale(max), nodes = [];
  let geo, current = null;
  const light = (cls, i) => nodes.forEach((n, j) => n.classList.toggle(cls, j === i));
  const peak = slots.reduce((best, s, i) => (high(s) >= high(slots[best]) ? i : best), 0);
  const host = plot(name, height, (w, fresh) => {
    const left = 14 + 7 * axis(top).length, head = marks.length ? 40 : 22, foot = across ? 50 : 28;
    const slotW = (w - left) / slots.length, deep = height - head - foot, y = (v) => head + deep * (1 - v / top);
    const bar = Math.max(1.5, Math.min(24, slotW * (slotW > 9 ? 0.62 : 0.8))), unit = blockOf(top, deep);
    // Stacked bars are only cut when a block is a single game. Otherwise the cuts and the joins would blur together.
    const block = series.length > 1 && unit > 1 ? Infinity : unit;
    const wide = Math.min(slotW - 1, bar + 10);
    const g = frame(w, height, { left, top, step, y, axis });
    geo = { left, slotW, y };
    g.classList.toggle('enter', fresh);
    nodes.length = 0;
    slots.forEach((slot, i) => {
      const x = left + i * slotW, cx = x + slotW / 2, tall = high(slot);
      const node = svg('g', { class: slot.partial ? 'slot partial' : 'slot', vars: { '--foot': y(0) + 'px', '--wait': Math.round((i / slots.length) * 260) + 'ms' } });
      node.append(svg('rect', { class: 'band', x, y: head, width: slotW, height: deep }));
      // The earlier period stands behind as a wider bar, with a gap around the new one.
      if (slot.before) node.append(svg('path', { class: 'was', d: blocks(cx - wide / 2, wide, 0, slot.before, y, Infinity, true) }));
      if (slot.before && tall) node.append(svg('rect', { class: 'moat', x: cx - bar / 2 - 2, y: y(tall) - 2, width: bar + 4, height: y(0) - y(tall) + 2 }));
      let low = 0;
      const final = slot.values.findLastIndex((v) => v > 0);
      slot.values.forEach((v, s) => {
        if (v > 0) node.append(svg('path', { class: 'bar', d: blocks(cx - bar / 2, bar, low, low + v, y, block, s === final),
          vars: { fill: slot.color ?? series[s].color } }));
        low += v;
      });
      if (tall && figures && (slots.length <= 8 || i === peak)) node.append(label(cx, y(Math.max(tall, slot.before ?? 0)) - 7, format(tall), 'middle', 'tick loud'));
      nodes.push(node);
      g.append(node);
    });
    for (const mark of marks) {
      const x = left + mark.at * slotW;
      if (x < left || x > w) continue;
      g.append(svg('path', { class: 'mark', d: `M${x} ${head - 20}V${y(0)}` }), label(Math.min(x, w - mark.name.length * 3.4), head - 26, mark.name, 'middle', 'tick strong'));
    }
    names(g, slots, left, slotW, w, height - foot + 20);
    if (across) g.append(label(left + (w - left) / 2, height - 6, across, 'middle', 'tick strong'));
    if (current != null) light('now', current);
    return g;
  }, pick ? { 'data-pick': '' } : {});
  readout(host, {
    count: slots.length, pick, mark: (i) => light('on', i),
    find: (x) => (x < geo.left ? null : Math.min(slots.length - 1, Math.floor((x - geo.left) / geo.slotW))),
    where: (i) => [geo.left + (i + 0.5) * geo.slotW, geo.y(Math.min(top, high(slots[i])))],
    text: (i) => {
      const slot = slots[i], rows = slot.values.map((v, s) => [series[s].name, format(v), slot.color ?? series[s].color]).filter((r, s) => !slot.sparse || slot.values[s]);
      if (series.length > 1 && !slot.sparse) rows.unshift(['in all', format(high(slot))]);
      if (before && slot.before != null) rows.push([before, format(slot.before), 'var(--ghost)']);
      return { title: slot.full ?? slot.name, rows, note: slot.note };
    },
  });
  host.current = (i) => { current = i; light('now', i); };
  return host;
}

// ---------------------------------------------------------------- lines
// series: [{ name, color, values, area? }]; marks: [{ value, name }]
export function lines({ name, slots, series, height = 270, most, low = 0, format = num, across, marks = [], pick }) {
  const every = series.flatMap((s) => s.values).filter((v) => v != null);
  const span = scale((most ?? Math.max(4, ...every)) - low), top = low + (most ? most - low : span.top), step = most ? (most - low) / 4 : span.step;
  let geo, cursor;
  const host = plot(name, height, (w, fresh) => {
    const left = 14 + 7 * format(top).length, right = 46, head = 14, foot = across ? 50 : 28, deep = height - head - foot;
    const slotW = (w - left - right) / Math.max(1, slots.length - 1), x = (i) => left + i * slotW, y = (v) => head + deep * (1 - (v - low) / (top - low));
    const g = svg('svg', { width: w, height, viewBox: `0 0 ${w} ${height}` });
    g.classList.toggle('enter', fresh);
    for (let v = low; v <= top + 1e-9; v += step) g.append(svg('path', { class: v > low ? 'rule' : 'rule base', d: `M${left} ${Math.round(y(v)) + 0.5}H${w - right}` }), label(left - 8, y(v) + 4, format(v), 'end'));
    for (const mark of marks) if (mark.value > low && mark.value < top) g.append(svg('path', { class: 'mark', d: `M${left} ${y(mark.value)}H${w - right}` }), label(left + 6, y(mark.value) - 6, mark.name, 'start', 'tick strong'));
    const placed = [];
    for (const s of series) {
      const points = s.values.map((v, i) => (v == null ? null : [x(i), y(v)])).filter(Boolean);
      if (!points.length) continue;
      const d = 'M' + points.map((p) => p.map((n) => Math.round(n * 10) / 10).join(' ')).join('L');
      if (s.area) g.append(svg('path', { class: 'area', d: `${d}L${points.at(-1)[0]} ${y(low)}L${points[0][0]} ${y(low)}z`, vars: { fill: s.color } }));
      const [ex, ey] = points.at(-1);
      g.append(svg('path', { class: 'trace', d, pathLength: 1, vars: { stroke: s.color } }), svg('circle', { class: 'dot', cx: ex, cy: ey, r: 4, vars: { fill: s.color } }));
      if (placed.every((p) => Math.abs(p - ey) > 15)) { g.append(label(ex + 11, ey + 4, format(s.values.findLast((v) => v != null)), 'start', 'tick loud')); placed.push(ey); }
    }
    names(g, slots, left - slotW / 2, slotW, w, height - foot + 20);
    if (across) g.append(label((left + w - right) / 2, height - 6, across, 'middle', 'tick strong'));
    cursor = svg('g', { class: 'cursor' });
    g.append(cursor);
    geo = { left, slotW, x, y, base: y(low), head };
    return g;
  }, pick ? { 'data-pick': '' } : {});
  readout(host, {
    count: slots.length, pick,
    find: (px) => Math.max(0, Math.min(slots.length - 1, Math.round((px - geo.left) / (geo.slotW || 1)))),
    where: (i) => [geo.x(i), geo.y(series[0].values[i] ?? low)],
    mark: (i) => cursor.replaceChildren(...(i == null ? [] : [svg('path', { class: 'hair', d: `M${geo.x(i)} ${geo.head}V${geo.base}` }),
      ...series.filter((s) => s.values[i] != null).map((s) => svg('circle', { class: 'dot', cx: geo.x(i), cy: geo.y(s.values[i]), r: 4.5, vars: { fill: s.color } }))])),
    text: (i) => ({ title: slots[i].full ?? slots[i].name, rows: series.filter((s) => s.values[i] != null).map((s) => [s.name, format(s.values[i]), s.color]), note: slots[i].note }),
  });
  return host;
}

// ----------------------------------------------------------------- board
// A week of hours drawn as chessboard squares: an empty week is an empty board.
const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
export const hourName = (i) => `${DAYS[Math.floor(i / 24)]} ${String(i % 24).padStart(2, '0')}:00–${String((i % 24) + 1).padStart(2, '0')}:00`;
export function board({ name, values, unit }) {
  const max = Math.max(1, ...values), nodes = [];
  let geo;
  const host = plot(name, 0, (w) => {
    const left = 38, size = Math.min(36, (w - left) / 24), height = Math.ceil(size * 7 + 24);
    geo = { left, size };
    host.style.height = height + 'px';
    const g = svg('svg', { width: w, height, viewBox: `0 0 ${w} ${height}` });
    nodes.length = 0;
    values.forEach((v, i) => {
      const [row, col] = [Math.floor(i / 24), i % 24];
      const node = svg('rect', { class: 'square ' + (v ? 'q' + Math.ceil((v / max) * 5) : (row + col) % 2 ? 'dark' : 'light'), x: left + col * size + 1, y: row * size + 1, width: size - 2, height: size - 2, rx: Math.min(3, size / 6) });
      nodes.push(node);
      g.append(node);
    });
    DAYS.forEach((day, i) => g.append(label(left - 10, (i + 0.5) * size + 4, day.slice(0, 3), 'end')));
    for (let h = 0; h < 24; h += size < 18 ? 6 : 3) g.append(label(left + (h + 0.5) * size, size * 7 + 18, String(h).padStart(2, '0')));
    return g;
  });
  readout(host, {
    count: 168, across: 24, mark: (i) => nodes.forEach((n, j) => n.classList.toggle('on', i === j)),
    find: (x, y) => { const [c, r] = [Math.floor((x - geo.left) / geo.size), Math.floor(y / geo.size)]; return c < 0 || c > 23 || r < 0 || r > 6 ? null : r * 24 + c; },
    where: (i) => [geo.left + ((i % 24) + 0.5) * geo.size, (Math.floor(i / 24) + 0.5) * geo.size],
    text: (i) => ({ title: hourName(i), rows: [[unit(values[i]), num(values[i])]] }),
  });
  return host;
}

// ------------------------------------------------- bars that are also lists
// Ranked rows on one baseline. The figures are printed, so they are the table.
export function ranked(items, { total, color = 'var(--lime)', format = num } = {}) {
  const most = Math.max(1, ...items.map((i) => i.value));
  return el('ul', { class: 'ranked' }, items.map((i) => el('li', {},
    i.pick ? el('button', { type: 'button', class: 'name plain', onclick: i.pick }, i.name) : el('span', { class: 'name' }, i.name),
    el('span', { class: 'track', 'aria-hidden': 'true' }, i.value > 0 && el('i', { vars: { width: (100 * i.value) / (i.of ?? most) + '%', background: i.color ?? color } })),
    el('b', {}, format(i.value)), total || i.of ? el('span', { class: 'of' }, share(i.value, i.of ?? total)) : null,
    i.note ? el('small', {}, i.note) : null)));
}

// Won, drawn and lost for each row, as shares of the row. Small samples show
// counts: "50%" of two games says less than "1".
export const OUTCOMES = [{ name: 'Won', color: 'var(--win)' }, { name: 'Drawn', color: 'var(--draw)' }, { name: 'Lost', color: 'var(--loss)', light: true }];
export function splits(items, parts = OUTCOMES) {
  const watch = new ResizeObserver((entries) => {
    for (const { target } of entries) for (const seg of target.children) seg.classList.toggle('tight', seg.clientWidth < seg.textContent.length * 8.5 + 17);
  });
  return el('div', { class: 'splits' }, items.map(({ name, sub, values, pick, heard }) => {
    const all = sum(values), text = (v) => (all >= 20 ? share(v, all) : num(v));
    const bar = el('div', { class: 'bar', role: 'img', 'aria-label': `${name || heard}: ${parts.map((p, i) => `${num(values[i])} ${p.name.toLowerCase()}`).join(', ')}` },
      values.map((v, i) => (v ? el('span', { class: parts[i].light ? 'light' : null, vars: { 'flex-grow': v, background: parts[i].color } }, text(v)) : null)));
    if (all) {
      watch.observe(bar);
      bar.addEventListener('pointermove', (ev) => showTip(bar, ev.clientX, ev.clientY, { title: name || heard, rows: parts.map((p, i) => [p.name.toLowerCase() + ' · ' + share(values[i], all), num(values[i]), p.color]) }));
      bar.addEventListener('pointerleave', hideTip);
    }
    return el('div', { class: 'split' + (all ? '' : ' none') + (name ? '' : ' bare') }, !name ? null : pick ? el('button', { type: 'button', class: 'name plain', onclick: pick }, name, sub ? el('small', {}, sub) : null)
      : el('span', { class: 'name' }, name, sub ? el('small', {}, sub) : null), bar, el('b', {}, num(all)));
  }));
}

// Light to bright, for the board above.
export const ramp = (from, to) => el('p', { class: 'ramp' }, from, el('span', { 'aria-hidden': 'true' }, ['none', 'q1', 'q2', 'q3', 'q4', 'q5'].map((q) => el('i', { class: q }))), to);
export const legend = (items) => el('ul', { class: 'legend' }, items.map((i) => el('li', {}, el('i', { class: i.dash ? 'key dash' : 'key', vars: { background: i.color } }), i.name)));

export function spark(values) {
  const w = 120, h = 30, max = Math.max(1, ...values), at = (v, i) => `${((i / Math.max(1, values.length - 1)) * (w - 4) + 2).toFixed(1)} ${(h - 3 - (v / max) * (h - 6)).toFixed(1)}`;
  return svg('svg', { class: 'spark', viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: 'none', 'aria-hidden': 'true' }, svg('path', { d: 'M' + values.map(at).join('L') }));
}

export function table(head, rows, cls = 'data') {
  return el('table', { class: cls }, el('thead', {}, el('tr', {}, head.map((h) => el('th', { scope: 'col' }, h)))),
    el('tbody', {}, rows.map((r) => el('tr', {}, r.map((c, i) => (i ? el('td', {}, c) : el('th', { scope: 'row' }, c)))))));
}
