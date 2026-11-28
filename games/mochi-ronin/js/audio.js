let context = null;
let muted = false;
let beat = 0;
const A = 440, B = 493.88, D = 293.66, E = 329.63, G = 392, D5 = 587.33;
const TUNE = [A, 0, B, A, G, 0, E, 0, D, E, G, A, G, 0, E, 0, A, 0, D5, B, A, 0, G, 0, E, G, A, G, E, 0, D, 0];

function tone(freq, length, shape, volume, slide = 0, delay = 0) {
  if (!context || muted) return;
  const start = context.currentTime + delay;
  const osc = context.createOscillator();
  const gain = context.createGain();
  osc.type = shape;
  osc.frequency.setValueAtTime(freq, start);
  if (slide) osc.frequency.exponentialRampToValueAtTime(Math.max(40, freq + slide), start + length);
  gain.gain.setValueAtTime(volume, start);
  gain.gain.exponentialRampToValueAtTime(0.001, start + length);
  osc.connect(gain).connect(context.destination);
  osc.start(start);
  osc.stop(start + length);
}

function chime(notes, shape, volume, gap) {
  notes.forEach((note, i) => tone(note, gap * 2, shape, volume, 0, i * gap));
}

function step() {
  const note = TUNE[beat % TUNE.length];
  if (note) tone(note, 0.3, 'triangle', 0.035);
  if (beat % 8 === 0) tone(beat % 16 === 0 ? D / 2 : A / 4, 0.5, 'sine', 0.06);
  beat += 1;
}

export const sfx = {
  slash: () => tone(950, 0.09, 'sawtooth', 0.05, -650),
  spin: () => tone(400, 0.35, 'sawtooth', 0.07, 900),
  charge: () => tone(700, 0.15, 'triangle', 0.08, 500),
  hit: () => tone(330, 0.08, 'square', 0.08, -160),
  hurt: () => tone(190, 0.22, 'sawtooth', 0.11, -110),
  dash: () => tone(520, 0.12, 'triangle', 0.07, 520),
  pop: () => tone(640, 0.1, 'triangle', 0.09, -420),
  heart: () => chime([784, 1047], 'triangle', 0.09, 0.07),
  slam: () => tone(120, 0.35, 'square', 0.14, -70),
  level: () => chime([523, 659, 784, 1047], 'triangle', 0.11, 0.08),
  chest: () => chime([392, 523, 659, 784, 1047], 'square', 0.06, 0.07),
  over: () => chime([392, 330, 262, 196], 'triangle', 0.11, 0.18),
  win: () => chime([523, 659, 784, 659, 784, 1047, 1319], 'square', 0.07, 0.11),
};

export function startAudio() {
  if (context) return context.resume();
  context = new AudioContext();
  setInterval(step, 250);
}

export function toggleMute() {
  muted = !muted;
  return muted;
}
