import { API_URL } from './config.js';

const api = new URL('/api/friends',API_URL || location.origin);
const seatKey = () => Array.from(crypto.getRandomValues(new Uint8Array(32)),b=>b.toString(16).padStart(2,'0')).join('');
const seatName = ({room,invite}) => 'nags.friend.' + room + '.' + invite;
const inviteFormat = /^#([a-f0-9]{32})\.([a-f0-9]{32})$/;

export function invitation() {
  const match = location.hash.match(inviteFormat);
  if (!match) return null;
  const [,room,invite] = match;
  const saved = localStorage.getItem(seatName({room,invite}));
  return {room,invite,key:saved};
}
export function claim(ticket) {
  // A guest key is generated only on explicit Join, never by a link preview.
  ticket.key = localStorage.getItem(seatName(ticket)) || seatKey();
  localStorage.setItem(seatName(ticket),ticket.key);
}
export async function createRoom() {
  const key = seatKey();
  const res = await fetch(api,{
    method:'POST',credentials:'omit',headers:{Authorization:'Bearer '+key},
    signal:AbortSignal.timeout(15000),
  });
  const data = await res.json().catch(()=>({}));
  if (!res.ok) throw new Error(data.error || 'The private game service is unavailable.');
  const {room,invite} = data;
  if (!inviteFormat.test('#'+room+'.'+invite)) throw new Error('Invalid room response.');
  localStorage.setItem(seatName({room,invite}),key);
  history.replaceState(null,'','#'+room+'.'+invite);
  return {room,invite,key};
}

// A connection can be replaced at any time. Old socket callbacks must not
// update a new session. Unconfirmed moves are never replayed automatically.
export function connect(ticket, {state,offline,fatal,error}) {
  const url = new URL(api.href+'/'+ticket.room);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  let ws, retry, watch, failures=0, stopped=false, parked=false;
  let offset=null, bestRtt=Infinity, lastPacket, pingAt, awaiting=false;
  const now = () => performance.now() + offset;
  function send(data) {
    if (ws?.readyState !== WebSocket.OPEN) return false;
    ws.send(JSON.stringify(data));
    return true;
  }
  function ping() {
    pingAt = performance.now();
    send({type:'ping',nonce:pingAt});
  }
  function drop() {
    clearInterval(watch);
    clearTimeout(retry);
    const old = ws;
    ws = null;
    old?.close();
  }
  function reconnect() {
    drop();
    if (stopped || parked) return;
    offline();
    retry = setTimeout(open,Math.min(8000,400 * 2**Math.min(5,failures++)));
  }
  function open() {
    drop();
    if (parked || stopped) return;
    if (offset !== null) offline();
    if (!navigator.onLine) { reconnect(); return; }
    const current = ws = new WebSocket(url);
    lastPacket = performance.now();
    bestRtt = Infinity;
    awaiting = true;
    watch = setInterval(()=>{
      if (performance.now()-lastPacket > 13000) { reconnect(); return; }
      if (!awaiting) ping();
    },5000);
    current.onopen = () => {
      if (ws !== current) return;
      send({type:'hello',key:ticket.key,rapid:ticket.rapid,invite:ticket.invite,join:!ticket.rapid});
    };
    current.onclose = () => { if (ws === current) reconnect(); };
    current.onmessage = ({data}) => {
      if (ws !== current) return;
      const message = JSON.parse(data);
      lastPacket = performance.now();
      if (message.type === 'fatal') {
        stopped = true;
        drop();
        fatal(message.error);
      } else if (message.type === 'error') error(message.error);
      else if (message.type === 'pong' && message.nonce === pingAt) {
        const rtt = lastPacket - pingAt;
        // Align the monotonic clock with the server at the midpoint of a
        // round trip. Prefer a recent low-latency sample over a delayed one.
        if (rtt <= bestRtt+25) offset = message.now - (pingAt + lastPacket)/2;
        bestRtt = Math.min(bestRtt,rtt);
      } else if (message.type === 'state') {
        if (awaiting) {
          awaiting = false;
          failures = 0;
          offset = message.now - lastPacket;
          ping();
        }
        state(message);
      }
    };
  }
  const resume = () => {
    if (parked || stopped) return;
    // A suspended mobile socket can still report OPEN after losing service.
    if (ws?.readyState !== WebSocket.OPEN || performance.now()-lastPacket > 8000) open();
    // Until the first state confirms the seat, the hello reply brings everything.
    else if (!awaiting) {
      bestRtt = Infinity;
      ping();
      send({type:'sync'});
    }
  };
  addEventListener('pagehide',()=>{ parked=true; drop(); });
  addEventListener('pageshow',event=>{ if (event.persisted) { parked=false; open(); } });
  addEventListener('offline',reconnect);
  addEventListener('online',resume);
  document.addEventListener('visibilitychange',()=>{ if (!document.hidden) resume(); });
  open();
  return {send,now};
}
