import type { Grid } from "./grid";

export type Vec2 = { readonly x: number; readonly z: number };

export type Board = {
  readonly cols: number;
  readonly rows: number;
  readonly cell: number;
  readonly width: number;
  readonly height: number;
};

export const BOARD_LONG_SIDE = 10;

export function makeBoard(grid: Grid): Board {
  const cell = BOARD_LONG_SIDE / Math.max(grid.cols, grid.rows);
  return { cols: grid.cols, rows: grid.rows, cell, width: cell * grid.cols, height: cell * grid.rows };
}

export function slotCenter(board: Board, col: number, row: number): Vec2 {
  return {
    x: -board.width / 2 + (col + 0.5) * board.cell,
    z: -board.height / 2 + (row + 0.5) * board.cell,
  };
}
