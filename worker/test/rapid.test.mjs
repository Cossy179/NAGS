import assert from 'node:assert/strict';
import { db, DB } from './fixture.mjs';
import worker from '../src/index.js';
import { randomHex } from '../src/util.js';
import { settle } from '../src/rapid.js';

const env = {DB,ADMIN_TOKEN:randomHex(32),RAPID_RANKED:'true',
  FRIENDS:{idFromName:n=>n,get:()=>({fetch:()=>new Response()})}};
async function call(player,data,status=200,path='platform/rapid',ip=player?.id) {
  const headers={'CF-Connecting-IP':String(ip)};
  if (player) headers.Authorization=player==='admin'?'Admin '+env.ADMIN_TOKEN:'Bearer '+player.id+'.'+player.key;
  const res=await worker.fetch(new Request('https://test/api/'+path,{
    method:data?'POST':'GET',headers,body:JSON.stringify(data)
  }),env);
  const value=await res.json();
  assert.equal(res.status,status,path+' '+JSON.stringify(value));
  return value;
}
const user=async name=>(await call(null,{name},200,'platform/register')).player;
const a=await user('Alpha'),b=await user('Bravo'),c=await user('Charlie');
const join={action:'join',ranked:true};
await call(null,join,401);
await call(a,{...join,ranked:false},409);
assert.ok((await call(a,join)).waiting);
assert.ok((await call(a,join)).waiting);
assert.ok((await call(b,join,200,undefined,a.id)).waiting);
await call(b,{action:'cancel'});
assert.equal((await call(b,{...join,action:'poll'})).waiting,false);
const {match}=await call(b,join);
assert.ok(match);
assert.equal((await call(a,join)).match,match);
assert.ok((await call(c,join)).waiting);
await call(c,{action:'cancel'});
const rapid=db.prepare('UPDATE rapid_matches SET started=1 WHERE id=? RETURNING *').get(match);
const report={action:'report',id:match,category:'Stalling'};
await call(c,report,409);
await call(a,report);
await call(a,report,409);
const room={rapid,times:[1100],game:{moves:['e2e4'],result:{winner:'w',reason:'Resignation',at:Date.now()}}};
await settle(DB,room);
await settle(DB,room);
assert.deepEqual((await call(a)).leaders.map(r=>r.rating),[1216,1184]);
assert.equal((await call(a)).games,1);
assert.equal(db.prepare('SELECT count(*) n FROM games').get().n,0);
assert.equal(db.prepare('SELECT SUM(rated_games) n FROM players').get().n,0);
await call(c,undefined,401,'admin/rapid');
const {reports}=await call('admin',undefined,200,'admin/rapid');
assert.equal(reports[0].target,b.id);
assert.equal(reports[0].moves,'e2e4');
await call('admin',{match,reporter:a.id,voidGame:true},200,'admin/rapid');
assert.equal((await call(a)).games,0);
assert.equal((await call(b)).rating,1200);
assert.equal((await call(a)).leaders.length,0);
env.ADMIN_TOKEN='';
assert.equal((await call(a)).ranked,false);
assert.ok((await call(a,{...join,ranked:false})).waiting);
assert.ok((await call(b,{...join,ranked:false})).waiting);
db.prepare('UPDATE players SET banned=1 WHERE id=?').run(b.id);
await call(b,{...join,ranked:false},403);
console.log('Rapid queue, account isolation, gates, Elo settlement, blocking, reports and refunds passed.');

// Exercise a full ranked room against the real account sessions and migrations.
const {FriendRoom}=await import('../src/friends.js');
env.ADMIN_TOKEN=randomHex(32);
const d=await user('Delta'), e=await user('Echo');
await call(d,join);
const ticket=await call(e,join);
const matchInfo=db.prepare('SELECT * FROM rapid_matches WHERE id=?').get(ticket.match);
assert.equal(matchInfo.rated,1);
const seats=d.id===matchInfo.white?[d,e]:[e,d];
const sockets=[];
let saved;
const ctx={
  getWebSockets:()=>sockets,
  blockConcurrencyWhile:fn=>fn(),
  storage:{
    get:async()=>structuredClone(saved),
    put:async(k,v)=>{saved=structuredClone(v);},
    setAlarm:async()=>{},
  },
};
const board=new FriendRoom(ctx,env);
await board.fetch(new Request('https://room/rapid',{method:'POST',body:JSON.stringify(matchInfo)}));
function send(socket,packet) {
  return board.webSocketMessage(socket,JSON.stringify(packet));
}
async function connect(user,...early) {
  const socket={
    readyState:1,
    serializeAttachment(data){this.data=data;},
    deserializeAttachment(){return this.data;},
    send(data){this.last=JSON.parse(data);},
    close(){this.readyState=3;},
  };
  sockets.push(socket);
  // Packets sent right behind the hello arrive while the session is checked.
  await Promise.all([{type:'hello',rapid:true,key:user.key},...early].map(packet=>send(socket,packet)));
  return socket;
}
assert.equal((await connect(c)).last.type,'fatal');
const white=await connect(seats[0],{type:'ping',nonce:1},{type:'sync'});
assert.equal(white.readyState,1);
assert.equal(white.last.type,'state');
assert.equal(saved.game.since,null);
const black=await connect(seats[1]);
assert.equal(black.last.you,'b');
assert.ok(saved.game.since);
await send(white,{type:'move',round:1,ply:0,uci:'e2e4'});
await send(black,{type:'resign',round:1,ply:1});
await board.alarm();
assert.equal((await call(seats[0])).rating,1216);
assert.equal((await call(seats[1])).rating,1184);
await send(white,{type:'rematch',round:1,ply:1,contract:false});
assert.equal(saved.game.rematch,null);
assert.ok((await call(d,join)).waiting);
assert.ok((await call(e,join)).waiting);
// A seat keeps a few tabs. The oldest is told to stop rather than reconnect.
const tabs=[];
for (let i=0;i<3;i++) tabs.push(await connect(seats[0]));
assert.equal(white.readyState,1);
tabs.push(await connect(seats[0]));
assert.equal(white.last.error,'This game is open in another tab.');
assert.equal(white.readyState,3);
assert.ok(tabs.every(t=>t.readyState===1 && t.last.type==='state'));
assert.equal(black.readyState,1);
const library=(await call(seats[0],undefined,200,'platform/library')).games;
assert.equal(library[0].moves,'e2e4');
assert.equal(library[0].result,'win');
assert.equal((await call(c,undefined,200,'platform/library')).games.length,0);
console.log('Ranked seat enforcement, moves, settlement, rematch guard and private history passed.');

// A room refuses a started match it never saw. When a room is lost, its match
// keeps both players only while the game could still be running or posting.
env.FRIENDS={idFromName:n=>n,get:()=>({fetch:async(url,init)=>
  new Response(null,{status:JSON.parse(init.body).started?409:201})})};
db.prepare('DELETE FROM rapid_queue').run();
const newcomer=async name=>(await call(null,{name},200,'platform/register','198.51.100.7')).player;
const f=await newcomer('Foxtrot'), g=await newcomer('Golf');
const lost=randomHex(16);
db.prepare('INSERT INTO rapid_matches(id,white,black,rated,created) VALUES(?,?,?,1,0)').run(lost,f.id,g.id);
function startedAgo(seconds) {
  const created=Math.floor(Date.now()/1000)-seconds;
  db.prepare('UPDATE rapid_matches SET created=?,started=? WHERE id=?').run(created,created*1000,lost);
}
startedAgo(1200);
assert.equal((await call(f)).match,lost);
await call(f,join,503);
startedAgo(1800);
assert.equal((await call(f)).match,undefined);
assert.ok((await call(f,join)).waiting);
const next=(await call(g,join)).match;
assert.ok(next && next!==lost);
assert.equal((await call(f,{...join,action:'resume'})).match,next);
console.log('A lost room releases both players once its game can no longer be running.');
