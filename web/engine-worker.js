// Runs the NAGS WebAssembly build off the main thread. Messages in: UCI
// command strings. Messages out: UCI output lines, one per message.
const queue = [];
let nags = null;

Promise.resolve().then(() => {
  importScripts('nags.js');
  return createNags({ print: (line) => postMessage(line), printErr: (line) => console.warn(line) });
}).then((m) => {
  nags = m;
  while (queue.length) run(queue.shift());
}).catch(() => postMessage({ type: 'engine-error' }));

function run(cmd) {
  nags.ccall('nags_command', 'number', ['string'], [cmd]);
}

onmessage = (e) => (nags ? run(e.data) : queue.push(e.data));
