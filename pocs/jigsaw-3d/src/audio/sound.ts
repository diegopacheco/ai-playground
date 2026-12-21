export type Sound = {
  readonly snap: () => void;
  readonly pick: () => void;
  readonly fanfare: () => void;
  readonly setMuted: (muted: boolean) => void;
};

export function createSound(): Sound {
  let ctx: AudioContext | undefined;
  let muted = false;
  let lastSnap = 0;

  const audio = (): AudioContext | undefined => {
    if (muted) return undefined;
    ctx ??= new AudioContext();
    if (ctx.state === "suspended") void ctx.resume();
    return ctx;
  };

  const tone = (a: AudioContext, freq: number, at: number, length: number, gain: number, type: OscillatorType): void => {
    const osc = a.createOscillator();
    const amp = a.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, at);
    osc.frequency.exponentialRampToValueAtTime(freq * 0.6, at + length);
    amp.gain.setValueAtTime(0.0001, at);
    amp.gain.exponentialRampToValueAtTime(gain, at + 0.006);
    amp.gain.exponentialRampToValueAtTime(0.0001, at + length);
    osc.connect(amp).connect(a.destination);
    osc.start(at);
    osc.stop(at + length + 0.02);
  };

  return {
    snap: () => {
      const a = audio();
      if (!a || a.currentTime - lastSnap < 0.035) return;
      lastSnap = a.currentTime;
      tone(a, 520 + Math.random() * 120, a.currentTime, 0.09, 0.22, "triangle");
      tone(a, 1600, a.currentTime, 0.03, 0.06, "square");
    },
    pick: () => {
      const a = audio();
      if (a) tone(a, 300, a.currentTime, 0.05, 0.06, "sine");
    },
    fanfare: () => {
      const a = audio();
      if (!a) return;
      [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => tone(a, f, a.currentTime + i * 0.13, 0.5, 0.16, "triangle"));
    },
    setMuted: (m) => {
      muted = m;
    },
  };
}
