export const PIECE_COUNTS = [8, 24, 52, 100, 1000] as const;
export type PieceCount = (typeof PIECE_COUNTS)[number];

export function isPieceCount(n: number): n is PieceCount {
  return PIECE_COUNTS.some((c) => c === n);
}

export function countLabel(n: PieceCount): string {
  return n >= 1000 ? `${n / 1000}k` : String(n);
}
