// A single recogniser for the public pages. Remember only a prefix of a
// supported code, never the contents of a text field or arbitrary keystrokes.
const arrows = { ArrowUp:'↑', ArrowDown:'↓', ArrowLeft:'←', ArrowRight:'→' };
const aliases = new Map([
  ['↑↑↓↓←→←→ba','konami'], ['abaddon','konami'], ['conami','konami'],
  ['⌫⌫⌫','terminal'], ['```','terminal'],
]);

export function closeSecret(dialog) {
  dialog.close();
  // Chromium can leave the hidden button focused until the next paint. It
  // would receive the first character of a shortcut typed immediately after.
  if (dialog.contains(document.activeElement)) document.activeElement.blur();
}

export function listenForSecrets(words, run) {
  const codes = [...words, ...aliases.keys()];
  let prefix = '';
  const reset = () => { prefix = ''; };
  window.addEventListener('blur', reset);
  document.addEventListener('focusin', event => {
    if (!event.target.closest?.('[data-sq]')) reset();
  });
  window.addEventListener('keydown', event => {
    if (event.key === 'Shift') return;
    const arrow = arrows[event.key];
    // The accessible board already prevents default scrolling on arrow keys.
    if ((event.defaultPrevented && !arrow) || event.altKey || event.ctrlKey || event.metaKey ||
        event.isComposing || event.target.isContentEditable ||
        event.target.closest?.('input,textarea,select,[role=textbox],[role=combobox],dialog[open]') ||
        document.querySelector('dialog[open], .modal:not([hidden]), .bv-promo:not([hidden])')) {
      reset();
      return;
    }
    // Keep Backspace from navigating and a dead backtick from starting
    // composition outside a text field on international keyboard layouts.
    if (event.key === 'Backspace' || event.code === 'Backquote') event.preventDefault();
    if (event.repeat) return;
    if (event.key === 'Escape') { reset(); run('escape'); return; }
    const key = arrow || (event.key === 'Backspace' ? '⌫' :
      event.code === 'Backquote' ? '`' : event.key.toLowerCase());
    prefix += key;
    while (prefix && !codes.some(code => code.startsWith(prefix))) prefix = prefix.slice(1);
    if (arrow && prefix.length > 1) event.preventDefault();
    if (!codes.includes(prefix)) return;
    const cmd = aliases.get(prefix) || prefix;
    reset();
    run(cmd);
  });
}
