import { storeItem } from './library.js';
import { viewer, save, request, flushGames, track, randomId } from './platform.js';

const $ = (id) => document.getElementById(id);
let latest;
function link(game) {
  const url = new URL(game.bot === 'abaddon' ? 'play.html' : 'challenge.html', location.href);
  if (game.bot && game.bot !== 'abaddon') url.searchParams.set('bot', game.bot);
  if (viewer()?.invite) url.searchParams.set('ref', viewer().invite);
  return url.href;
}
const outcome = { win: 'Victory', loss: 'Defeat', draw: 'Draw' };
const moves = (game) => Math.ceil(game.moves.length / 2);
const moveLabel = (game) => moves(game) + (moves(game) === 1 ? ' move' : ' moves');
async function share(game) {
  const url = link(game);
  const question = game.bot === 'abaddon' ? 'Can you summon Abaddon?' : 'Can you beat NAGS?';
  const text = outcome[game.result] + ' against ' + game.opponent + ' in ' + moveLabel(game) + '. ' + question;
  try {
    if (navigator.share) await navigator.share({ title: 'NAGS Chess', text, url });
    else {
      await navigator.clipboard.writeText(text + ' ' + url);
      $('shareStatus').textContent = 'Challenge link copied';
    }
    track('share');
  } catch (e) {
    if (e.name !== 'AbortError') prompt('Copy your challenge link', url);
  }
}

async function card(game) {
  const canvas = document.createElement('canvas');
  canvas.width = 1200;
  canvas.height = 630;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#080a09';
  ctx.fillRect(0, 0, 1200, 630);
  const image = new Image();
  image.src = 'knight.webp';
  await image.decode();
  ctx.globalCompositeOperation = 'screen';
  ctx.drawImage(image, 605, 22, 590, 590);
  ctx.globalCompositeOperation = 'source-over';
  ctx.font = '800 36px Archivo, sans-serif';
  ctx.fillStyle = '#bbff38';
  ctx.fillText('NAGS   /   CHESS', 60, 86);
  ctx.font = '800 112px Archivo, sans-serif';
  ctx.fillText(outcome[game.result], 55, 245);
  ctx.fillStyle = 'white';
  ctx.font = '600 44px Archivo, sans-serif';
  ctx.fillText('vs ' + game.opponent, 60, 332, 530);
  ctx.font = '28px monospace';
  ctx.fillText(moveLabel(game) + '   /   ' + game.mode.toUpperCase(), 60, 405);
  ctx.font = '600 33px Archivo, sans-serif';
  ctx.fillText(game.bot === 'abaddon' ? 'Can you summon Abaddon?' : 'Can you beat the machine?', 60, 548);
  ctx.fillStyle = '#bbff38';
  ctx.font = '24px monospace';
  ctx.fillText(location.host + new URL(link(game)).pathname, 60, 586, 550);
  const a = document.createElement('a');
  a.href = canvas.toDataURL();
  a.download = 'NAGS-result.png';
  a.click();
}

function storePractice(record) {
  if (!record.player?.member) {
    save('guestGame', record.data);
    return;
  }
  const data = record.data;
  save('outbox.' + record.player.id + '.' + data.id, data);
  flushGames(record.player).catch(() => {
    if (record === latest) $('shareStatus').textContent = 'Game pending. Visit your profile to retry.';
  });
}

export function recap(data, ratedResult) {
  track('finish');
  const record = { data: { ...data, id: randomId() }, player: viewer(), ratedResult };
  latest = record;
  if (!record.player?.member) storeItem({...record.data,finished_at:Math.floor(Date.now()/1000)});
  if (!ratedResult) storePractice(record);
  $('shareStatus').textContent = '';
  $('saveResult').textContent = record.player?.member
    ? 'View your dashboard →'
    : 'Save your game and track progress →';
  $('shareResult').onclick = () => share(data);
  $('cardResult').onclick = () =>
    card(data).catch(() => {
      $('shareStatus').textContent = 'Unable to save card';
    });
}

export async function saveAccuracy(accuracy) {
  const record = latest;
  if (!record || !Number.isFinite(accuracy) || record.data.accuracy != null) return;
  record.data.accuracy = accuracy;
  if (!record.ratedResult) storePractice(record);
  else if (record.player?.member) {
    const result = await record.ratedResult;
    if (result?.gameId) await request('accuracy', { id: result.gameId, accuracy }, record.player);
  }
}
