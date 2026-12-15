// A second layer of light over the static sculpture. Sample the luminous
// contours once so the particle field follows the engraving at any size.
const size = 800;
function sample(img) {
  const buffer = document.createElement('canvas');
  buffer.width = buffer.height = size;
  const ctx = buffer.getContext('2d');
  ctx.drawImage(img, 0, 0, size, size);
  const pixels = ctx.getImageData(0, 0, size, size).data;
  const points = [];
  for (let y = 0; y < size; y += 4) {
    for (let x = 0; x < size; x += 4) {
      if (pixels[4 * (x + y * size) + 1] > 140) points.push({ x, y, seed: Math.random() });
    }
  }
  return points;
}

export async function projectKnight() {
  const canvas = document.getElementById('field');
  const scene = document.querySelector('.scene');
  const img = scene.querySelector('img');
  const button = document.getElementById('motion');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  await img.decode();
  canvas.width = canvas.height = size;
  const points = sample(img);
  const sparks = Array.from({ length: 150 }, () => ({
    x: Math.random() * size, y: Math.random() * size, speed: 10 + Math.random() * 55
  }));
  let pointer = null;
  scene.addEventListener('pointermove', (event) => {
    if (event.pointerType === 'touch' || event.target.closest('button')) {
      pointer = null;
      return;
    }
    const rect = canvas.getBoundingClientRect();
    pointer = { x: (event.clientX - rect.left) * size / rect.width, y: (event.clientY - rect.top) * size / rect.height };
  });
  scene.addEventListener('pointerleave', () => { pointer = null; });

  function draw(t) {
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#caff55';
    for (const p of sparks) {
      const x = (p.x + t * p.speed) % size;
      ctx.globalAlpha = .68 * Math.sin(x * Math.PI / size) * Math.abs(Math.sin(t * 1.3 + p.y));
      ctx.fillRect(x, p.y, p.speed > 59 ? 26 : 2.5, 1.8);
    }
    if (pointer) {
      ctx.save();
      ctx.translate(pointer.x, pointer.y);
      ctx.strokeStyle = '#baff44';
      ctx.globalAlpha = .65;
      ctx.lineWidth = 1.6;
      ctx.rotate(t * .45);
      for (let i = 0; i < 4; i++) {
        ctx.rotate(Math.PI / 2);
        ctx.beginPath();
        ctx.arc(0, 0, 86, 0, Math.PI / 7);
        ctx.stroke();
      }
      ctx.restore();
    }
    // Send a scan down the knight, with a short fade behind it.
    const scan = (t * 205) % 1280;
    ctx.fillStyle = '#f6ffce';
    for (const { x, y, seed } of points) {
      const delta = scan - y;
      const near = pointer && (pointer.x - x) ** 2 + (pointer.y - y) ** 2 < 8500;
      if (near) {
        ctx.globalAlpha = .55 + .45 * Math.sin(seed * 45 + t * 8);
        ctx.fillRect(x + Math.sin(seed * 38 + t * 3) * 9, y, 4, 2);
      } else if (delta >= 0 && delta < 90) {
        ctx.globalAlpha = (1 - delta / 90) ** 2;
        ctx.fillRect(x, y, delta < 4 ? 6 : 3, 2);
      } else if (seed < .025) {
        ctx.globalAlpha = .8 * Math.abs(Math.sin(seed * 800 + t * 2));
        ctx.fillRect(x, y, 3, 3);
      }
    }
  }

  let visible = false, paused = motion.matches;
  let frame, last = 0, elapsed = 0;
  function tick(now) {
    frame = requestAnimationFrame(tick);
    if (now - last < 30) return;
    elapsed += Math.min(now - last, 65) / 1000;
    last = now;
    draw(elapsed);
  }
  function update() {
    cancelAnimationFrame(frame);
    if (visible && !paused && !document.hidden) frame = requestAnimationFrame(tick);
    document.body.classList.toggle('paused', paused);
    button.setAttribute('aria-label', paused ? 'Play animation' : 'Pause animation');
  }
  button.hidden = false;
  button.onclick = () => { paused = !paused; update(); };
  motion.addEventListener('change', () => { paused = motion.matches; update(); });
  document.addEventListener('visibilitychange', update);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    update();
  }).observe(scene);
  update();
}
