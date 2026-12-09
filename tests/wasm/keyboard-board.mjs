// Focus and activation regression for the browser chessboard.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const src = readFileSync(new URL('../../web/app.js', import.meta.url), 'utf8');
const chunk = (start, end) => src.slice(src.indexOf(start), src.indexOf(end));
const doc = { createElement: () => element(), body: {} };
function element() {
  const el = {
    children: [], dataset: {}, events: {}, hidden: true,
    insertAdjacentHTML() {}, focus() { doc.activeElement = el; },
    setAttribute(key, value) { el[key] = value; },
    addEventListener(name, handler) { el.events[name] = handler; },
    append(child) { el.children.push(child); },
    contains(child) { return el.children.includes(child); },
    closest() { return el; },
    set innerHTML(_) { el.children = []; },
    get firstElementChild() { return el.children[0]; },
    get lastElementChild() { return el.children.at(-1); },
  };
  return el;
}
const squaresEl = element(), dialog = element(), row = element();
const plays = [];
const vm = runInNewContext(`
  const FILES = 'abcdefgh', PIECE_NAMES = { q:'queen', r:'rook', b:'bishop', n:'knight' };
  let flipped = false, human = 'w', selected = null, drag = null, keyboardSquare = null;
  const squareEls = new Map();
  const select = (sq) => { selected = sq; };
  ${chunk('function sqToXY', 'function place')}
  ${chunk('function buildSquares', 'function makePiece')}
  ${chunk('const KEY_DIRECTIONS', "boardEl.addEventListener('pointerdown'")}
  ${chunk('function askPromotion', 'function afterMove')}
  ({buildSquares, askPromotion, selection: () => selected, flip: () => { flipped = true; buildSquares(); }});
`, {
  document: doc, squaresEl, $: (id) => id === 'promo' ? dialog : row,
  game: {get: (sq) => sq === 'e2' ? {color: 'w',type: 'p'} : undefined},
  unlockAudio(){}, canMove: () => true, isTarget: (a,b) => a === 'e2' && b === 'e4',
  tryMove: (from,to) => plays.push([from,to]), pieceImg: () => '',
});
const square = (name) => squaresEl.children.find((el) => el.dataset.sq === name);
const key = (key, opts = {}) => {
  const ev = {key, target: doc.activeElement, preventDefault(){ this.prevented = true; }, ...opts};
  squaresEl.events.keydown(ev);
  return ev;
};
const click = (detail, pointerType) => squaresEl.events.click({detail, pointerType, target: doc.activeElement});
vm.buildSquares();
assert.deepEqual(squaresEl.children.filter((el) => el.tabIndex === 0).map((el) => el.dataset.sq), ['e2']);
square('e2').focus();
click(0, 'touch'); // A synthesized touch click must not also select/deselect.
assert.equal(vm.selection(), null);
click(0);
click(0, 'touch');
assert.equal(vm.selection(), 'e2');
key('ArrowUp'); key('ArrowUp');
assert.equal(doc.activeElement.dataset.sq, 'e4');
click(1); // The pointer path owns pointer clicks.
assert.deepEqual(plays, []);
click(0);
assert.deepEqual(plays, [['e2','e4']]);
assert.ok(!key('Tab').prevented);
vm.flip();
assert.equal(doc.activeElement, square('e4'));
key('ArrowUp');
assert.equal(doc.activeElement.dataset.sq, 'e3', 'up follows the displayed orientation');
const promotion = vm.askPromotion();
assert.equal(doc.activeElement['aria-label'], 'Promote to queen');
dialog.onkeydown({key:'Tab',shiftKey:true,preventDefault(){}});
assert.equal(doc.activeElement['aria-label'], 'Promote to knight');
doc.activeElement.onclick();
assert.equal(await promotion, 'n');
assert.equal(doc.activeElement, square('e3'));
const cancel = vm.askPromotion();
dialog.onkeydown({key:'Escape',preventDefault(){}});
assert.equal(await cancel, null);
assert.equal(doc.activeElement, square('e3'));
console.log('Keyboard board regressions passed.');
