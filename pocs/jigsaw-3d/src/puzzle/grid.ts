export type Grid = {
  readonly cols: number;
  readonly rows: number;
  readonly aspect: number;
};

const MAX_CROP = 0.34;

function cropLoss(imageAspect: number, gridAspect: number): number {
  return imageAspect > gridAspect ? 1 - gridAspect / imageAspect : 1 - imageAspect / gridAspect;
}

function cost(target: number, imageAspect: number, cols: number, rows: number): number {
  const countMiss = Math.abs(cols * rows - target) / target;
  const crop = cropLoss(imageAspect, cols / rows);
  const cropPenalty = crop > MAX_CROP ? 10 + crop : crop;
  return countMiss * 6 + cropPenalty;
}

export function chooseGrid(target: number, imageAspect: number): Grid {
  if (!(target >= 2) || !(imageAspect > 0)) throw new Error(`invalid grid request ${target} ${imageAspect}`);
  let best: Grid = { cols: 2, rows: 1, aspect: 2 };
  let bestCost = Number.POSITIVE_INFINITY;
  const limit = Math.ceil(Math.sqrt(target * 8)) + 2;
  for (let cols = 1; cols <= limit; cols++) {
    for (let rows = 1; rows <= limit; rows++) {
      if (cols * rows < 2) continue;
      const c = cost(target, imageAspect, cols, rows);
      if (c < bestCost) {
        bestCost = c;
        best = { cols, rows, aspect: cols / rows };
      }
    }
  }
  return best;
}
