export type Ease = (t: number) => number;

export const easeOutCubic: Ease = (t) => 1 - (1 - t) ** 3;
export const easeInOutCubic: Ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
export const easeOutBack: Ease = (t) => {
  const c = 1.70158;
  return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2;
};

type Job = {
  readonly start: number;
  readonly duration: number;
  readonly ease: Ease;
  readonly step: (k: number) => void;
  readonly done: () => void;
};

export class Tweens {
  private jobs: Job[] = [];

  add(now: number, delay: number, duration: number, ease: Ease, step: (k: number) => void, done: () => void = () => undefined): void {
    this.jobs.push({ start: now + delay, duration, ease, step, done });
  }

  tick(now: number): void {
    const finished: Job[] = [];
    for (const job of this.jobs) {
      if (now < job.start) continue;
      const t = Math.min(1, (now - job.start) / job.duration);
      job.step(job.ease(t));
      if (t >= 1) finished.push(job);
    }
    if (finished.length === 0) return;
    this.jobs = this.jobs.filter((j) => !finished.includes(j));
    for (const job of finished) job.done();
  }

  clear(): void {
    this.jobs = [];
  }

  get busy(): boolean {
    return this.jobs.length > 0;
  }
}
