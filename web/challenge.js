import { BOTS, DEFAULT_BOT, botById } from './bots.js';
import { viewer, track } from './platform.js';

const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);
let bot = botById(query.get('bot')) || botById(DEFAULT_BOT);
function select(b) {
  bot = b;
  for (const button of $('choices').children) button.setAttribute('aria-pressed', button.value === b.id);
  $('opponent').textContent = b.name;
  $('estimate').textContent = b.label;
  $('blurb').textContent = b.blurb;
  $('accept').href = 'play.html?challenge=1&bot=' + b.id;
  $('send').textContent = 'Copy bot challenge link';
}
BOTS.forEach((b, i) => {
  const button = document.createElement('button');
  button.value = b.id;
  button.setAttribute('aria-label', b.name);
  const piece = new Image(36, 36);
  piece.src = 'pieces/w' + 'PRNBQ'[i] + '.svg';
  piece.alt = '';
  button.append(piece);
  button.onclick = () => select(b);
  $('choices').append(button);
});
select(bot);
$('send').onclick = async () => {
  const url = new URL('challenge.html', location.href);
  url.searchParams.set('bot', bot.id);
  if (viewer()?.invite) url.searchParams.set('ref', viewer().invite);
  try {
    await navigator.clipboard.writeText(url.href);
    track('share');
    $('send').textContent = 'Copied';
  } catch {
    prompt('Copy challenge link', url.href);
  }
};
