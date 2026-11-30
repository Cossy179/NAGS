// Runs the NAGS WebAssembly build off the main thread. Messages in: UCI
// command strings. Messages out: UCI output lines, one per message.
importScripts('nags.js');

const queue = [];
let nags = null;

createNags({ print: (line) => postMessage(line), printErr: (line) => console.warn(line) }).then((m) => {
  nags = m;
  while (queue.length) run(queue.shift());
});

function run(cmd) {
  nags.ccall('nags_command', 'number', ['string'], [cmd]);
}

onmessage = (e) => (nags ? run(e.data) : queue.push(e.data));
