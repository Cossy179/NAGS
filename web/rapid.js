import { request, viewer } from './platform.js';

const $=id=>document.getElementById(id);
const tell=text=>{ $('message').textContent=text; };
let ranked, match, poll, generation=0;
function idle() {
  $('pair').classList.remove('seeking');
  $('rules').hidden=!!match;
  $('join').hidden=false;
  $('join').disabled=!match && !$('pledge').checked;
  $('join').textContent=match?'Return to game':'Find a game';
  $('cancel').hidden=true;
}
async function load() {
  const member=viewer()?.member;
  if (!member) {
    $('signin').hidden=false;
    tell('Public games need a profile. Private links still work without one.');
  }
  try {
    const info=await request('rapid',null,member?viewer():null);
    ({ranked,match}=info);
    $('format').textContent=(ranked?'Ranked':'Unrated')+' / Rapid / 10 + 0';
    $('rapidStats').hidden=!member;
    $('rapidStats').textContent=info.rating+' Elo  ·  '+info.games+' ranked games';
    $('leaders').replaceChildren();
    for (const player of info.leaders) {
      const row=document.createElement('li'), score=document.createElement('b');
      score.textContent=player.rating;
      row.append(player.name,score);
      $('leaders').append(row);
    }
    if (!member) return;
    tell(match?'You have an active game.':ranked?'Your human rating is at stake.':'This queue is currently unrated.');
    idle();
  } catch (error) {
    tell(error.message);
    $('signin').hidden=false;
  }
}
async function queue(action) {
  const version=++generation;
  clearTimeout(poll);
  $('join').hidden=$('rules').hidden=true;
  $('cancel').hidden=action!=='poll';
  $('pair').classList.add('seeking');
  tell(action==='cancel'?'Leaving queue…':'Looking for an opponent…');
  try {
    const result=await request('rapid',{action,ranked});
    if (version!==generation) return;
    if (result.match) {
      location.assign('friend.html?rapid='+result.match);
      return;
    }
    if (result.waiting) {
      $('cancel').hidden=false;
      poll=setTimeout(()=>queue('poll'),3000);
    } else {
      match=null;
      idle();
      tell(action==='cancel'?'You left the queue.':'Search expired. Try again.');
    }
  } catch (error) {
    if (version!==generation) return;
    idle();
    tell(error.message+' Reopen Rapid to check for an active game.');
  }
}
$('pledge').onchange=idle;
$('join').onclick=()=>queue(match?'resume':'join');
$('cancel').onclick=()=>queue('cancel');
addEventListener('pagehide',()=>{ generation++; clearTimeout(poll); });
addEventListener('pageshow',e=>{ if(e.persisted) load(); });
load();
