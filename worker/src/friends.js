import { settle } from './rapid.js';
import { fail, HttpError, json, randomHex, sha256 } from './util.js';
import { limit } from './identity.js';
import { act, colorFor, deadline, expire, fresh, RAPID } from './friend-game.js';

const DAY = 86400000;
const keyPattern = /^[0-9a-f]{64}$/;
const headers = { 'Cache-Control':'no-store' };
// Per room: sockets still waiting for their hello to be checked, and tabs per seat.
const HELLO_MS = 10000, PENDING = 4, TABS = 4;

export async function friends(req,env,id) {
  if (!env.FRIENDS) fail(503,'Friend games are not configured.');
  if (!id && req.method === 'GET') {
    await env.DB.prepare('SELECT rapid_elo FROM accounts,rapid_matches,rapid_reports,rapid_queue LIMIT 0').all();
    return json({rapid:RAPID/1000,version:2},200,headers);
  }
  const origin = req.headers.get('Origin');
  if (origin && origin !== new URL(req.url).origin &&
      !(env.ALLOWED_ORIGINS || '').split(',').map(s=>s.trim()).includes(origin)) fail(403,'Unknown origin');
  if (!id && req.method === 'POST') {
    const key = req.headers.get('Authorization')?.match(/^Bearer ([0-9a-f]{64})$/)?.[1];
    if (!key) fail(400,'Missing private seat');
    await limit(env,'friend-create',req.headers.get('CF-Connecting-IP') || 'local',60);
    const room = randomHex(16);
    const invite = randomHex(16);
    const stub = env.FRIENDS.get(env.FRIENDS.idFromName(room));
    const response = await stub.fetch('https://room/create',{
      method:'POST',body:JSON.stringify({host:await sha256(key),invite:await sha256(invite)}),
    });
    if (!response.ok) fail(503,'Could not create a room');
    return json({room,invite},201,headers);
  }
  if (!/^[0-9a-f]{32}$/.test(id) || req.method !== 'GET' ||
      req.headers.get('Upgrade')?.toLowerCase() !== 'websocket') fail(404,'Unknown friend game');
  return env.FRIENDS.get(env.FRIENDS.idFromName(id)).fetch(req);
}

function send(socket,data) {
  try { socket.send(JSON.stringify(data)); } catch { /* peer went away */ }
}
function shut(socket,code,reason) {
  try { socket.close(code,reason); } catch { /* already closed */ }
}
function reject(socket,error) {
  send(socket,{type:'fatal',error});
  shut(socket,4003,'Room unavailable');
}
// When a socket was opened, or when it took its seat.
const since = socket => socket.deserializeAttachment()?.at ?? 0;

// One SQLite-backed Durable Object per invitation. No remote I/O while
// mutating a game. Seats survive WebSocket hibernation and page refreshes.
export class FriendRoom {
  constructor(ctx,env) { this.env = env; this.ctx = ctx; this.store = ctx.storage; }

  async fetch(req) {
    if (req.method === 'POST') {
      if (new URL(req.url).pathname === '/rapid') {
        const rapid = await req.json();
        const saved = await this.store.get('room');
        if (saved) return new Response(null,{status:saved.rapid?.id===rapid.id ? 200 : 409});
        if (rapid.started) return new Response(null,{status:409});
        await this.persist({rapid,times:[],game:fresh(),expires:(rapid.created+60)*1000});
        return new Response(null,{status:201});
      }
      const {host,invite} = await req.json();
      if (await this.store.get('room')) return new Response(null,{status:409});
      await this.persist({keys:[host],invite,game:fresh(),expires:Date.now()+DAY});
      return new Response(null,{status:201});
    }
    const [client,socket] = Object.values(new WebSocketPair());
    this.ctx.acceptWebSocket(socket);
    socket.serializeAttachment({at:Date.now()});
    if (!await this.store.get('room')) reject(socket,'This invitation has expired.');
    else this.admit(socket);
    return new Response(null,{status:101,webSocket:client});
  }

  async persist(room) {
    // Persist the terminal position before posting the result to D1. Alarm
    // retries are safe because the rating trigger only fires on first finish.
    const due = room.rapid && room.game.result && !room.posted ? Date.now()+100 : deadline(room.game) ?? room.expires;
    await Promise.all([this.store.put('room',room),this.store.setAlarm(due)]);
  }
  peers() {
    return this.ctx.getWebSockets().filter(s => s.readyState === 1 && s.deserializeAttachment()?.seat != null);
  }
  // A socket proves nothing until its hello is checked, and anyone with the room
  // id can open one. Close the quiet ones and keep only the newest few, so they
  // can't lock a player out. A plain close lets a real client retry.
  admit(socket) {
    const now = Date.now();
    const waiting = this.ctx.getWebSockets()
      .filter(ws => ws !== socket && ws.readyState === 1 && ws.deserializeAttachment()?.seat == null)
      .sort((a,b) => since(a) - since(b));
    waiting.forEach((ws,i) => {
      if (i < waiting.length - (PENDING-1) || now - since(ws) > HELLO_MS) shut(ws,4008,'Superseded');
    });
  }
  // Keep a few tabs per seat. The oldest is told to stop, so it doesn't
  // reconnect and push this one out in turn.
  seat(socket,seat,now) {
    if (socket.readyState !== 1) return; // closed while its hello was checked
    socket.serializeAttachment({seat,at:now});
    const tabs = this.peers().filter(ws => ws !== socket && ws.deserializeAttachment().seat === seat)
      .sort((a,b) => since(a) - since(b));
    tabs.forEach((ws,i) => { if (i < tabs.length - (TABS-1)) reject(ws,'This game is open in another tab.'); });
  }
  broadcast(room) {
    const peers = this.peers();
    const {positions,...game} = room.game;
    const now = Date.now();
    for (const ws of peers) {
      const {seat} = ws.deserializeAttachment();
      const online = peers.some(p => p.deserializeAttachment().seat !== seat);
      const rapid = room.rapid && {rated:!!room.rapid.rated,w:room.rapid.w,b:room.rapid.b,posted:!!room.posted};
      send(ws,{type:'state',game,now,online,rapid,joined:!!rapid || room.keys.length === 2,you:colorFor(game.round,seat)});
    }
  }

  async webSocketMessage(socket,raw) {
    if (typeof raw !== 'string' || raw.length > 512) return reject(socket,'Invalid message.');
    let msg;
    try { msg = JSON.parse(raw); } catch { return reject(socket,'Invalid message.'); }
    const seat = socket.deserializeAttachment()?.seat;
    // A ping or sync can arrive while the hello is still being checked, because
    // hashing and the session lookup let other messages in. Ignore anything but a
    // hello until the seat is confirmed. The first state brings the client up to date.
    if (seat == null && msg?.type !== 'hello') return;
    if (seat == null && (typeof msg.key !== 'string' || !keyPattern.test(msg.key) ||
        (msg.rapid !== true && (typeof msg.invite !== 'string' || !/^[0-9a-f]{32}$/.test(msg.invite))))) return reject(socket,'Invalid invitation.');
    if (seat != null && msg?.type === 'ping') {
      send(socket,{type:'pong',now:Date.now(),nonce:msg.nonce});
      return;
    }
    // Hash outside the critical section. Neither secret travels in the request URL.
    const key = seat == null ? await sha256(msg.key) : null;
    const invite = key && msg.rapid !== true ? await sha256(msg.invite) : null;
    const session = key && msg.rapid === true && await this.env.DB.prepare(
      'SELECT player_id FROM sessions WHERE digest=? AND expires>?').bind(key,Math.floor(Date.now()/1000)).first();
    await this.ctx.blockConcurrencyWhile(async () => {
      const room = await this.store.get('room');
      const now = Date.now();
      if (!room || room.expires <= now) return reject(socket,'This invitation has expired.');
      const timedOut = expire(room.game,now);
      let changed = timedOut;
      if (seat == null && room.rapid) {
        const index = [room.rapid.white,room.rapid.black].indexOf(session?.player_id);
        if (index<0) return reject(socket,'Sign in with the profile that joined this game.');
        this.seat(socket,index,now);
      } else if (seat == null) {
        if (room.invite !== invite) return reject(socket,'Invalid invitation.');
        if (!room.keys.includes(key)) {
          if (room.keys.length === 2) return reject(socket,'Both seats are taken. Reopen the game in the browser you joined from.');
          if (msg.join !== true) return reject(socket,'Return to the invitation to join.');
          room.keys.push(key);
          changed = true;
        }
        this.seat(socket,room.keys.indexOf(key),now);
      } else if (!timedOut && msg?.type !== 'sync') {
        changed = true;
        try {
          if (room.rapid && room.game.result) fail(409,'Public games end after one round.');
          const elapsed = now - room.game.since;
          room.game = act(room.game,colorFor(room.game.round,seat),msg || {},now);
          if (room.rapid && msg.type==='move') room.times.push(elapsed);
        }
        catch (error) {
          if (!(error instanceof HttpError)) throw error;
          send(socket,{type:'error',error:error.message});
          this.broadcast(room);
          return;
        }
      }
      const g = room.game;
      if (!g.result && g.since === null && new Set(this.peers().map(p=>p.deserializeAttachment().seat)).size === 2) {
        changed = true;
        if (room.rapid) {
          const start = await this.env.DB.prepare(`UPDATE rapid_matches SET started=COALESCE(started,?)
            WHERE id=? AND finished IS NULL AND (started IS NOT NULL OR created>?)
            AND NOT EXISTS(SELECT 1 FROM players WHERE id IN (white,black) AND banned=1)
            RETURNING started`).bind(now,room.rapid.id,Math.floor(now/1000)-60).first();
          if (!start) return reject(socket,'This pairing is unavailable.');
          g.since = start.started;
        } else g.since = now;
        room.expires = now+DAY;
      }
      if (g.result) room.expires = g.result.at+DAY;
      if (changed) await this.persist(room);
      this.broadcast(room);
    });
  }
  async webSocketClose(socket) {
    try { socket.close(1000,'Left'); } catch { /* closed */ }
    const room = await this.store.get('room');
    if (room) this.broadcast(room);
  }
  webSocketError(socket) { return this.webSocketClose(socket); }

  async alarm() {
    const room = await this.store.get('room');
    if (!room) return;
    const now = Date.now();
    if (now >= room.expires) {
      for (const ws of this.ctx.getWebSockets()) reject(ws,'This invitation has expired.');
      await this.store.deleteAll();
      return;
    }
    if (expire(room.game,now)) room.expires = now+DAY;
    if (room.rapid && room.game.result && !room.posted) {
      try {
        await settle(this.env.DB,room);
        room.posted = true;
      } catch (error) {
        console.error('Rapid result pending',error);
        await this.store.put('room',room);
        await this.store.setAlarm(now+15000);
        this.broadcast(room);
        return;
      }
    }
    await this.persist(room);
    this.broadcast(room);
  }
}
