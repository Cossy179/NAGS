import assert from 'node:assert/strict';
import { fresh, act, expire, deadline, colorFor, RAPID } from '../src/friend-game.js';

let g = fresh();
function send(color, type, extra = {}, now = 2000) {
  g = act(g,color,{round:g.round,ply:g.moves.length,type,...extra},now);
}
function play(line) {
  for (const uci of line.split(' ')) send(g.turn,'move',{uci});
}
assert.equal(RAPID,600000);
assert.equal(deadline(g),null);
assert.throws(()=>play('e2e4'),/Waiting/);
g.since=1000;
assert.throws(()=>send('b','move',{uci:'e7e5'}),/friend/);
assert.throws(()=>play('e2e5'),/Illegal/);
assert.throws(()=>play('e2e4q'),/promotion/);
assert.equal(g.moves.length,0);
send('w','offer');
assert.equal(deadline(g),601000);
assert.throws(()=>send('w','agree',{offer:g.serial}),/expired/);
send('b','decline',{offer:g.serial});
send('w','offer');
assert.throws(()=>send('b','agree',{offer:1}),/expired/);
send('w','move',{uci:'e2e4',since:0,clocks:{w:99999999},turn:'w'},3500);
assert.equal(g.clocks.w,597500);
assert.equal(deadline(g),603500);
assert.throws(()=>send('b','move',{ply:0,uci:'e7e5'}),/changed/);
send('b','move',{uci:'e7e5'},4000);
assert.equal(g.draw,null);
assert.equal(expire(g,deadline(g)-1),false);
send('w','move',{uci:'d2d4'},deadline(g));
assert.equal(g.moves.length,2);
assert.equal(g.clocks.w,0);
assert.equal(g.result.winner,'b');
assert.equal(g.result.reason,'Time expired');
assert.equal(deadline(g),null);

send('b','rematch',{contract:true});
const offer=g.rematch.id;
assert.throws(()=>send('b','accept',{offer,contract:true}),/matching/);
assert.throws(()=>send('w','accept',{offer,contract:false}),/matching/);
send('w','accept',{offer,contract:true});
assert.equal(g.contract,true);
assert.equal(colorFor(g.round,1),'w');
assert.equal(colorFor(g.round,0),'b');
assert.equal(g.clocks.w,RAPID);
g.since=1000;
assert.throws(()=>send('b','resign',{round:1}),/changed/);
play('e2e4 d7d5 d1g4 c8g4');
send('b','resign');
assert.equal(g.result.winner,'w');
assert.equal(g.result.contractWinner,null);
g=fresh(3,true);
g.since=1000;
play('f2f3 e7e5 g2g4 d8h4');
assert.equal(g.result.reason,'Checkmate');
assert.equal(g.result.contractWinner,'b');
g=fresh();
g.since=1000;
play('g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8');
assert.equal(g.result.reason,'Threefold repetition');
g=fresh();
g.since=1000;
play('e2e4 a7a6 e4e5 d7d5 e5d6');
assert.match(g.fen,/p2P4\/8/);
g={...fresh(),since:1000,fen:'7k/P7/8/8/8/8/8/K7 w - - 0 1'};
assert.throws(()=>play('a7a8'),/Illegal/);
play('a7a8r');
assert.match(g.fen,/^R6k/);
g={...fresh(),since:1000,fen:'7k/P7/8/8/8/8/8/K7 w - - 0 1'};
assert.ok(expire(g,deadline(g)));
assert.equal(g.result.winner,null);
console.log('Friend game authority, flags, offers, Contracts and chess rules passed.');

// A new instance must be able to adjudicate a persisted game with no clients.
const { FriendRoom } = await import('../src/friends.js');
let saved = {game:{...fresh(),since:Date.now()-RAPID-100},expires:Date.now()+86400000};
let alarm;
const context = {
  getWebSockets:()=>[],
  storage:{
    get:async key=>{ assert.equal(key,'room'); return structuredClone(saved); },
    put:async (key,val)=>{ assert.equal(key,'room'); saved=structuredClone(val); },
    setAlarm:async time=>{ alarm=time; },
    deleteAll:async ()=>{ saved=null; },
  },
};
await new FriendRoom(context).alarm();
assert.equal(saved.game.result.winner,'b');
assert.equal(saved.game.clocks.w,0);
assert.equal(alarm,saved.game.result.at+86400000);
saved.expires=Date.now()-1;
await new FriendRoom(context).alarm();
assert.equal(saved,null);
console.log('Disconnected game timeout and room cleanup passed.');

// Sockets that never say hello can't fill a room. Quiet ones close after the
// hello window, only the newest few are kept, and seated players are untouched.
const mock = (data) => ({readyState:1,data,deserializeAttachment(){return this.data;},
  send(){},close(code){this.readyState=3;this.code=code;}});
const now = Date.now();
const seated = mock({seat:0,at:now-60000});
const quiet = mock({at:now-11000});
const strangers = Array.from({length:12},(_,i)=>mock({at:now-5000+i}));
const newcomer = mock({at:now});
const sockets = [seated,quiet,...strangers,newcomer];
new FriendRoom({getWebSockets:()=>sockets}).admit(newcomer);
assert.equal(quiet.code,4008);
assert.deepEqual(strangers.map(s=>s.readyState===1),strangers.map((_,i)=>i>=9));
assert.ok([seated,newcomer].every(s=>s.readyState===1));
console.log('Idle connections cannot lock a player out of a room.');
