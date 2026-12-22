import { makeBoard, slotCenter, type Board, type Vec2 } from "./board";
import { generateEdges, type EdgeSet } from "./edges";
import type { Grid } from "./grid";
import { between, type Rng } from "./rng";
import { scatter } from "./scatter";

export type Piece = {
  readonly id: number;
  readonly col: number;
  readonly row: number;
  readonly home: Vec2;
  readonly pos: Vec2;
  readonly yaw: number;
  readonly turns: Turns;
  readonly placed: boolean;
};

export type Turns = 0 | 1 | 2 | 3;

export type Rules = { readonly rotation: boolean; readonly tall?: boolean };

export type PieceState = readonly [x: number, z: number, turns: Turns, placed: 0 | 1];

export type Puzzle = {
  readonly board: Board;
  readonly edges: EdgeSet;
  readonly pieces: readonly Piece[];
  readonly order: readonly number[];
  readonly rules: Rules;
};

export type Progress = { readonly placed: number; readonly total: number; readonly ratio: number };

export const SNAP_RATIO = 0.32;
const MAX_YAW = 0.16;

function randomTurns(rng: Rng): Turns {
  const t = Math.floor(rng() * 4);
  return t === 1 || t === 2 || t === 3 ? t : 0;
}

export function nextTurn(t: Turns): Turns {
  switch (t) {
    case 0:
      return 1;
    case 1:
      return 2;
    case 2:
      return 3;
    case 3:
      return 0;
    default: {
      const unreachable: never = t;
      return unreachable;
    }
  }
}

export function createPuzzle(grid: Grid, rng: Rng, rules: Rules = { rotation: false }): Puzzle {
  const board = makeBoard(grid);
  const edges = generateEdges(grid.cols, grid.rows, rng);
  const total = grid.cols * grid.rows;
  const spots = scatter(board, total, rng, rules.tall);
  const pieces: Piece[] = [];
  for (let row = 0; row < grid.rows; row++) {
    for (let col = 0; col < grid.cols; col++) {
      const id = row * grid.cols + col;
      const pos = spots[id];
      if (!pos) throw new Error(`no scatter spot for piece ${id}`);
      const turns = rules.rotation ? randomTurns(rng) : 0;
      pieces.push({ id, col, row, home: slotCenter(board, col, row), pos, yaw: between(rng, -MAX_YAW, MAX_YAW), turns, placed: false });
    }
  }
  return { board, edges, pieces, order: pieces.map((p) => p.id), rules };
}

function update(puzzle: Puzzle, id: number, change: (p: Piece) => Piece): Puzzle {
  return { ...puzzle, pieces: puzzle.pieces.map((p) => (p.id === id ? change(p) : p)) };
}

export function bringToFront(puzzle: Puzzle, id: number): Puzzle {
  return { ...puzzle, order: [...puzzle.order.filter((o) => o !== id), id] };
}

export function distance(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.z - b.z);
}

export function snaps(puzzle: Puzzle, piece: Piece, pos: Vec2): boolean {
  return piece.turns === 0 && distance(pos, piece.home) <= puzzle.board.cell * SNAP_RATIO;
}

export function rotatePiece(puzzle: Puzzle, id: number): Puzzle {
  const piece = puzzle.pieces[id];
  if (!piece) throw new Error(`unknown piece ${id}`);
  if (piece.placed || !puzzle.rules.rotation) return puzzle;
  return bringToFront(update(puzzle, id, (p) => ({ ...p, turns: nextTurn(p.turns) })), id);
}

export function turnPiece(puzzle: Puzzle, id: number, turns: Turns): Puzzle {
  return bringToFront(update(puzzle, id, (p) => (p.placed ? p : { ...p, turns })), id);
}

export function pieceStates(puzzle: Puzzle): readonly PieceState[] {
  return puzzle.pieces.map((p) => [p.pos.x, p.pos.z, p.turns, p.placed ? 1 : 0]);
}

export function restorePieces(puzzle: Puzzle, states: readonly PieceState[]): Puzzle {
  if (states.length !== puzzle.pieces.length) throw new Error(`saved puzzle has ${states.length} pieces, expected ${puzzle.pieces.length}`);
  const pieces = puzzle.pieces.map((p, i) => {
    const state = states[i];
    if (!state) return p;
    const [x, z, turns, placed] = state;
    return placed ? { ...p, pos: p.home, yaw: 0, turns: 0 as const, placed: true } : { ...p, pos: { x, z }, turns };
  });
  const loose = puzzle.order.filter((id) => !pieces[id]?.placed);
  return { ...puzzle, pieces, order: [...puzzle.order.filter((id) => pieces[id]?.placed), ...loose] };
}

export type DropResult = { readonly puzzle: Puzzle; readonly snapped: boolean };

export function dropPiece(puzzle: Puzzle, id: number, pos: Vec2): DropResult {
  const piece = puzzle.pieces[id];
  if (!piece) throw new Error(`unknown piece ${id}`);
  if (piece.placed) return { puzzle, snapped: false };
  if (snaps(puzzle, piece, pos)) {
    return { puzzle: placePiece(puzzle, id), snapped: true };
  }
  return { puzzle: bringToFront(update(puzzle, id, (p) => ({ ...p, pos })), id), snapped: false };
}

export function placePiece(puzzle: Puzzle, id: number): Puzzle {
  const placed = update(puzzle, id, (p) => ({ ...p, pos: p.home, yaw: 0, turns: 0, placed: true }));
  return { ...placed, order: [id, ...placed.order.filter((o) => o !== id)] };
}

export function progress(puzzle: Puzzle): Progress {
  const placed = puzzle.pieces.filter((p) => p.placed).length;
  const total = puzzle.pieces.length;
  return { placed, total, ratio: total === 0 ? 0 : placed / total };
}

export function isSolved(puzzle: Puzzle): boolean {
  return puzzle.pieces.length > 0 && puzzle.pieces.every((p) => p.placed);
}

export function solveOrder(puzzle: Puzzle): readonly number[] {
  const left = puzzle.pieces.filter((p) => !p.placed);
  const edgeFirst = (p: Piece): number => {
    const onEdge = p.col === 0 || p.row === 0 || p.col === puzzle.board.cols - 1 || p.row === puzzle.board.rows - 1;
    return onEdge ? 0 : 1;
  };
  return [...left].sort((a, b) => edgeFirst(a) - edgeFirst(b) || a.row - b.row || a.col - b.col).map((p) => p.id);
}

export function pickPiece(puzzle: Puzzle, point: Vec2): number | undefined {
  const half = puzzle.board.cell * 0.5;
  for (let i = puzzle.order.length - 1; i >= 0; i--) {
    const id = puzzle.order[i];
    if (id === undefined) continue;
    const p = puzzle.pieces[id];
    if (!p || p.placed) continue;
    if (Math.abs(point.x - p.pos.x) <= half && Math.abs(point.z - p.pos.z) <= half) return id;
  }
  return undefined;
}
