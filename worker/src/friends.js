import { fail, HttpError, json, randomHex, sha256 } from './util.js';
import { limit } from './identity.js';
import { act, colorFor, deadline, expire, fresh, RAPID } from './friend-game.js';

const DAY = 86400000;
const keyPattern = /^[0-9a-f]{64}$/;
const headers = { 'Cache-Control':'no-store' };

export async function friends(req,env,id) {
  if (!env.FRIENDS) fail(503,'Friend games are not configured.');
  if (!id && req.method === 'GET') return json({rapid:RAPID/1000,version:1},200,headers);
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
function reject(socket,error) {
  send(socket,{type:'fatal',error});
  socket.close(4003,'Room unavailable');
}

// One SQLite-backed Durable Object per invitation. No remote I/O while
// mutating a game. Seats survive WebSocket hibernation and page refreshes.
export class FriendRoom {
  constructor(ctx) { this.ctx = ctx; this.store = ctx.storage; }

  async fetch(req) {
    if (req.method === 'POST') {
      const {host,invite} = await req.json();
      if (await this.store.get('room')) return new Response(null,{status:409});
      await this.persist({keys:[host],invite,game:fresh(),expires:Date.now()+DAY});
      return new Response(null,{status:201});
    }
    const [client,socket] = Object.values(new WebSocketPair());
    this.ctx.acceptWebSocket(socket);
    if (!await this.store.get('room')) reject(socket,'This invitation has expired.');
    else if (this.ctx.getWebSockets().length > 12) reject(socket,'Too many connections. Close other tabs and retry.');
    return new Response(null,{status:101,webSocket:client});
  }

  async persist(room) {
    await Promise.all([this.store.put('room',room),this.store.setAlarm(deadline(room.game) ?? room.expires)]);
  }
  peers() {
    return this.ctx.getWebSockets().filter(s => s.readyState === 1 && s.deserializeAttachment()?.seat != null);
  }
  broadcast(room) {
    const peers = this.peers();
    const {positions,...game} = room.game;
    const now = Date.now();
    for (const ws of peers) {
      const {seat} = ws.deserializeAttachment();
      const online = peers.some(p => p.deserializeAttachment().seat !== seat);
      send(ws,{type:'state',game,now,online,joined:room.keys.length === 2,you:colorFor(game.round,seat)});
    }
  }

  async webSocketMessage(socket,raw) {
    if (typeof raw !== 'string' || raw.length > 512) return reject(socket,'Invalid message.');
    let msg;
    try { msg = JSON.parse(raw); } catch { return reject(socket,'Invalid message.'); }
    const seat = socket.deserializeAttachment()?.seat;
    if (seat == null && (msg?.type !== 'hello' || typeof msg.key !== 'string' || !keyPattern.test(msg.key) ||
        typeof msg.invite !== 'string' || !/^[0-9a-f]{32}$/.test(msg.invite))) return reject(socket,'Invalid invitation.');
    if (seat != null && msg?.type === 'ping') {
      send(socket,{type:'pong',now:Date.now(),nonce:msg.nonce});
      return;
    }
    // Hash outside the critical section. Neither secret travels in the request URL.
    const proof = seat == null ? [await sha256(msg.key),await sha256(msg.invite)] : null;
    await this.ctx.blockConcurrencyWhile(async () => {
      const room = await this.store.get('room');
      const now = Date.now();
      if (!room || room.expires <= now) return reject(socket,'This invitation has expired.');
      const timedOut = expire(room.game,now);
      let changed = timedOut;
      if (seat == null) {
        const [key,invite] = proof;
        if (room.invite !== invite) return reject(socket,'Invalid invitation.');
        if (!room.keys.includes(key)) {
          if (room.keys.length === 2) return reject(socket,'Both seats are taken. Reopen the game in the browser you joined from.');
          if (msg.join !== true) return reject(socket,'Return to the invitation to join.');
          room.keys.push(key);
          changed = true;
        }
        socket.serializeAttachment({seat:room.keys.indexOf(key)});
      } else if (!timedOut && msg?.type !== 'sync') {
        changed = true;
        try { room.game = act(room.game,colorFor(room.game.round,seat),msg || {},now); }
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
        g.since = now;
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
    await this.persist(room);
    this.broadcast(room);
  }
}
