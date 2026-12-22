import { describe, expect, test } from "bun:test";
import { chooseGrid } from "../../src/puzzle/grid";
import { bringToFront, createPuzzle, dropPiece, isSolved, pickPiece, placePiece, progress, rotatePiece, solveOrder } from "../../src/puzzle/puzzle";
import { seeded } from "../../src/puzzle/rng";

const make = (n: number) => createPuzzle(chooseGrid(n, 1.5), seeded(3));

describe("createPuzzle", () => {
  test("starts with every piece scattered off the board and nothing placed", () => {
    const p = make(24);
    expect(p.pieces.length).toBe(24);
    expect(progress(p)).toEqual({ placed: 0, total: 24, ratio: 0 });
    for (const piece of p.pieces) {
      const onBoard = Math.abs(piece.pos.x) < p.board.width / 2 && Math.abs(piece.pos.z) < p.board.height / 2;
      expect(onBoard).toBe(false);
    }
  });

  test("scatters a thousand pieces without stacking two in the same spot", () => {
    const p = make(1000);
    const spots = new Set(p.pieces.map((x) => `${Math.round(x.pos.x / p.board.cell)},${Math.round(x.pos.z / p.board.cell)}`));
    expect(spots.size).toBeGreaterThan(p.pieces.length * 0.6);
  });

  test("is deterministic for a seed", () => {
    expect(make(52).pieces).toEqual(make(52).pieces);
  });
});

describe("tall tables", () => {
  test("on an upright phone the pieces stay above and below the board so they are big enough to touch", () => {
    for (const n of [8, 24, 52, 100, 1000]) {
      const p = createPuzzle(chooseGrid(n, 1.5), seeded(3), { rotation: false, tall: true });
      const widest = Math.max(...p.pieces.map((x) => Math.abs(x.pos.x)));
      expect(widest).toBeLessThan(p.board.width / 2 + p.board.cell);
      expect(p.pieces.every((x) => Math.abs(x.pos.z) > p.board.height / 2)).toBe(true);
    }
  });
});

describe("dropPiece", () => {
  test("snaps a piece dropped near its home and counts it", () => {
    const p = make(8);
    const piece = p.pieces[3];
    if (!piece) throw new Error("missing piece");
    const near = { x: piece.home.x + p.board.cell * 0.2, z: piece.home.z - p.board.cell * 0.1 };
    const result = dropPiece(p, 3, near);
    expect(result.snapped).toBe(true);
    expect(result.puzzle.pieces[3]).toMatchObject({ placed: true, pos: piece.home, yaw: 0 });
    expect(progress(result.puzzle).placed).toBe(1);
  });

  test("leaves a piece dropped in the wrong spot where it fell", () => {
    const p = make(8);
    const piece = p.pieces[0];
    if (!piece) throw new Error("missing piece");
    const far = { x: piece.home.x + p.board.cell, z: piece.home.z };
    const result = dropPiece(p, 0, far);
    expect(result.snapped).toBe(false);
    expect(result.puzzle.pieces[0]?.pos).toEqual(far);
    expect(result.puzzle.order[result.puzzle.order.length - 1]).toBe(0);
    expect(progress(result.puzzle).placed).toBe(0);
  });

  test("ignores drops on a piece that is already placed", () => {
    const placed = placePiece(make(8), 2);
    expect(dropPiece(placed, 2, { x: 99, z: 99 }).puzzle).toBe(placed);
  });
});

describe("solving", () => {
  test("placing every piece in solve order completes the puzzle", () => {
    let p = make(24);
    const order = solveOrder(p);
    expect(order.length).toBe(24);
    for (const id of order) p = placePiece(p, id);
    expect(isSolved(p)).toBe(true);
    expect(progress(p).ratio).toBe(1);
    expect(solveOrder(p)).toEqual([]);
  });

  test("auto solve lays the frame before the middle", () => {
    const p = make(24);
    const order = solveOrder(p);
    const firstInner = order.findIndex((id) => {
      const x = p.pieces[id];
      return x !== undefined && x.col > 0 && x.row > 0 && x.col < p.board.cols - 1 && x.row < p.board.rows - 1;
    });
    const edges = 2 * p.board.cols + 2 * p.board.rows - 4;
    expect(firstInner).toBe(edges);
  });
});

describe("pickPiece", () => {
  test("returns the top piece under the pointer", () => {
    const p = make(8);
    const a = p.pieces[1];
    if (!a) throw new Error("missing piece");
    const stacked = { ...p, pieces: p.pieces.map((x) => (x.id === 5 ? { ...x, pos: a.pos } : x)) };
    expect(pickPiece(bringToFront(stacked, 1), a.pos)).toBe(1);
    expect(pickPiece(bringToFront(stacked, 5), a.pos)).toBe(5);
  });

  test("never picks a placed piece or empty table", () => {
    const p = placePiece(make(8), 4);
    const home = p.pieces[4]?.home;
    if (!home) throw new Error("missing piece");
    expect(pickPiece(p, home)).toBeUndefined();
    expect(pickPiece(p, { x: 500, z: 500 })).toBeUndefined();
  });
});

describe("fourfold rotation", () => {
  const rotated = () => createPuzzle(chooseGrid(24, 1.5), seeded(9), { rotation: true });

  test("pieces start turned in all four directions only when rotation is on", () => {
    const turns = new Set(rotated().pieces.map((p) => p.turns));
    expect(turns.size).toBe(4);
    expect(new Set(make(24).pieces.map((p) => p.turns))).toEqual(new Set([0]));
  });

  test("a turned piece never snaps, four quarter turns bring it back", () => {
    let p = rotated();
    const piece = p.pieces.find((x) => x.turns !== 0);
    if (!piece) throw new Error("no turned piece");
    expect(dropPiece(p, piece.id, piece.home).snapped).toBe(false);
    while (p.pieces[piece.id]?.turns !== 0) p = rotatePiece(p, piece.id);
    expect(dropPiece(p, piece.id, piece.home).snapped).toBe(true);
  });

  test("rotating is ignored when rotation is off", () => {
    const p = make(8);
    expect(rotatePiece(p, 2)).toBe(p);
  });

  test("auto solve places turned pieces upright", () => {
    let p = rotated();
    for (const id of solveOrder(p)) p = placePiece(p, id);
    expect(p.pieces.every((x) => x.turns === 0 && x.placed)).toBe(true);
  });
});
