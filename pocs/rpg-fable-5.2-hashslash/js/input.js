const KEYS = {
  KeyW: 'up', ArrowUp: 'up', KeyS: 'down', ArrowDown: 'down', KeyA: 'left', ArrowLeft: 'left', KeyD: 'right', ArrowRight: 'right',
  Space: 'attack', KeyJ: 'attack', KeyK: 'dash', ShiftLeft: 'dash', ShiftRight: 'dash', KeyP: 'pause', Escape: 'pause', KeyM: 'mute',
};
const STICK_REACH = 46;
const down = new Set();
const taps = new Set();
const stick = { x: 0, z: 0 };

function press(name) {
  if (!down.has(name)) taps.add(name);
  down.add(name);
}

function release(name) {
  down.delete(name);
}

addEventListener('keydown', e => {
  const name = KEYS[e.code];
  if (!name) return;
  e.preventDefault();
  press(name);
});
addEventListener('keyup', e => release(KEYS[e.code]));
addEventListener('blur', () => down.clear());

export const input = {
  get x() { return (down.has('right') ? 1 : 0) - (down.has('left') ? 1 : 0) + stick.x; },
  get z() { return (down.has('down') ? 1 : 0) - (down.has('up') ? 1 : 0) + stick.z; },
  held: name => down.has(name),
  tap(name) {
    const had = taps.has(name);
    taps.delete(name);
    return had;
  },
};

function button(el, name) {
  el.addEventListener('pointerdown', e => { e.preventDefault(); press(name); });
  for (const type of ['pointerup', 'pointercancel', 'pointerleave']) el.addEventListener(type, () => release(name));
}

export function bindPointer({ canvas, pad, nub, attack, dash, pause }) {
  canvas.addEventListener('pointerdown', e => { if (e.pointerType === 'mouse') press('attack'); });
  addEventListener('pointerup', e => { if (e.pointerType === 'mouse') release('attack'); });
  const block = e => e.preventDefault();
  let lastTouchEnd = 0;
  for (const type of ['gesturestart', 'gesturechange', 'gestureend', 'contextmenu', 'dblclick']) document.addEventListener(type, block);
  document.addEventListener('touchmove', block, { passive: false });
  document.addEventListener('touchstart', e => {
    if (e.touches.length > 1 || e.target.closest('#touch, #stage')) e.preventDefault();
  }, { passive: false });
  document.addEventListener('touchend', e => {
    const quick = e.timeStamp - lastTouchEnd < 350;
    const tapped = e.target.closest('button');
    lastTouchEnd = e.timeStamp;
    if (!quick) return;
    e.preventDefault();
    if (tapped) tapped.click();
  }, { passive: false });
  button(attack, 'attack');
  button(dash, 'dash');
  pause.addEventListener('click', () => taps.add('pause'));
  const steer = e => {
    const box = pad.getBoundingClientRect();
    let x = e.clientX - (box.left + box.width / 2);
    let y = e.clientY - (box.top + box.height / 2);
    const length = Math.hypot(x, y);
    if (length > STICK_REACH) {
      x *= STICK_REACH / length;
      y *= STICK_REACH / length;
    }
    stick.x = x / STICK_REACH;
    stick.z = y / STICK_REACH;
    nub.style.transform = 'translate(' + x + 'px,' + y + 'px)';
  };
  const rest = () => {
    stick.x = stick.z = 0;
    nub.style.transform = '';
  };
  pad.addEventListener('pointerdown', e => { pad.setPointerCapture(e.pointerId); steer(e); });
  pad.addEventListener('pointermove', e => { if (pad.hasPointerCapture(e.pointerId)) steer(e); });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) pad.addEventListener(type, rest);
}
