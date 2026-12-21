// Guest games, private boards and imported files stay on this browser. One
// storage key per item lets two tabs save different games independently.
function owner() {
  try {
    const player=JSON.parse(localStorage.getItem('nags.player'));
    return player?.member ? player.id : 'guest';
  } catch { return 'guest'; }
}
const initial=owner();
const prefix='nags.library.'+initial+'.';
export function storeItem(item) {
  try {
    if (initial!==owner()) return false;
    localStorage.setItem(prefix+item.id,JSON.stringify(item));
    return true;
  } catch { return false; }
}
export function items() {
  const rows=[];
  try {
    for (const key of Object.keys(localStorage)) {
      if (!key.startsWith(prefix)) continue;
      try {
        const row=JSON.parse(localStorage.getItem(key));
        if (key===prefix+row.id) rows.push(row);
      } catch { /* Skip damaged entries. */ }
    }
  } catch { /* Account history can still be used. */ }
  return rows.sort((a,b)=>b.finished_at-a.finished_at);
}
export function removeItem(id) {
  localStorage.removeItem(prefix+id);
}
