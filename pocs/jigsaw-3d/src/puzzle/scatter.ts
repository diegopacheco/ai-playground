import type { Board, Vec2 } from "./board";
import { between, shuffled, type Rng } from "./rng";

function slotsAround(board: Board, spacing: number, marginX: number, marginZ: number): Vec2[] {
  const halfW = board.width / 2 + marginX;
  const halfH = board.height / 2 + marginZ;
  const gap = spacing * 0.75;
  const out: Vec2[] = [];
  for (let x = -halfW + spacing / 2; x <= halfW - spacing / 2 + 1e-9; x += spacing) {
    for (let z = -halfH + spacing / 2; z <= halfH - spacing / 2 + 1e-9; z += spacing) {
      const insideBoard = Math.abs(x) < board.width / 2 + gap && Math.abs(z) < board.height / 2 + gap;
      if (!insideBoard) out.push({ x, z });
    }
  }
  return out;
}

export function scatterArea(board: Board, count: number, tall: boolean): { readonly spacing: number; readonly marginX: number; readonly marginZ: number } {
  const spacing = board.cell * 1.5;
  const tallSide = (Math.ceil(board.width / spacing) * spacing - board.width) / 2;
  const side = (m: number): number => (tall ? tallSide : m * 1.35);
  let margin = spacing * 1.2;
  for (let i = 0; i < 400; i++) {
    if (slotsAround(board, spacing, side(margin), margin).length >= count) break;
    margin += spacing * 0.25;
  }
  return { spacing, marginX: side(margin), marginZ: margin };
}

export function scatter(board: Board, count: number, rng: Rng, tall = false): readonly Vec2[] {
  const area = scatterArea(board, count, tall);
  const slots = shuffled(slotsAround(board, area.spacing, area.marginX, area.marginZ), rng).slice(0, count);
  if (slots.length < count) throw new Error(`scatter found ${slots.length} slots for ${count} pieces`);
  const jitter = area.spacing * 0.12;
  return slots.map((s) => ({ x: s.x + between(rng, -jitter, jitter), z: s.z + between(rng, -jitter, jitter) }));
}
