export type Point = { readonly x: number; readonly y: number };

export type TwoBoneSolution = {
  readonly upper: number;
  readonly lower: number;
  readonly reached: boolean;
};

export function direction(angle: number, length: number): Point {
  return { x: Math.sin(angle) * length, y: -Math.cos(angle) * length };
}

export function angleOf(from: Point, to: Point): number {
  return Math.atan2(to.x - from.x, from.y - to.y);
}

export function solveTwoBone(
  joint: Point,
  target: Point,
  upperLength: number,
  lowerLength: number,
  bend: 1 | -1,
): TwoBoneSolution {
  const raw = Math.hypot(target.x - joint.x, target.y - joint.y);
  const min = Math.abs(upperLength - lowerLength) + 1e-4;
  const max = upperLength + lowerLength - 1e-4;
  const distance = Math.min(max, Math.max(min, raw));
  const aim = raw < 1e-6 ? 0 : angleOf(joint, target);
  const cos = (upperLength * upperLength + distance * distance - lowerLength * lowerLength) / (2 * upperLength * distance);
  const upper = aim + bend * Math.acos(Math.min(1, Math.max(-1, cos)));
  const knee = direction(upper, upperLength);
  const end = direction(aim, distance);
  const lower = angleOf(knee, end);
  return { upper, lower, reached: raw >= min && raw <= max };
}
