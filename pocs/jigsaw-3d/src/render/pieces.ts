import { type BufferGeometry, type CanvasTexture, ExtrudeGeometry, Mesh, MeshBasicMaterial, MeshStandardMaterial, Shape, Vector2 } from "three";
import { pieceOutline, samplesFor } from "../puzzle/outline";
import type { Piece, Puzzle } from "../puzzle/puzzle";

export type PieceLook = {
  readonly face: MeshStandardMaterial;
  readonly side: MeshStandardMaterial;
  readonly thickness: number;
};

export function pieceThickness(cell: number): number {
  return Math.min(0.2, Math.max(0.045, cell * 0.11));
}

export function createLook(picture: CanvasTexture, cell: number): PieceLook {
  return {
    face: new MeshStandardMaterial({ map: picture, roughness: 0.5, metalness: 0 }),
    side: new MeshStandardMaterial({ color: 0xe4d6bb, roughness: 0.92 }),
    thickness: pieceThickness(cell),
  };
}

function pieceGeometry(puzzle: Puzzle, piece: Piece, thickness: number): BufferGeometry {
  const { board } = puzzle;
  const cell = board.cell;
  const samples = samplesFor(puzzle.pieces.length);
  const outline = pieceOutline(puzzle.edges, piece.col, piece.row, cell, samples);
  const cx = (piece.col + 0.5) * cell;
  const cy = (piece.row + 0.5) * cell;
  const shape = new Shape(outline.map((p) => new Vector2(p.x - cx, cy - p.y)));
  const bevel = Math.min(cell * 0.035, thickness * 0.4);
  const big = puzzle.pieces.length > 300;
  const uv = (x: number, y: number): Vector2 => new Vector2((x + cx) / board.width, 1 - (cy - y) / board.height);
  const geometry = new ExtrudeGeometry(shape, {
    depth: thickness - bevel * 2,
    curveSegments: 1,
    steps: 1,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelOffset: -bevel,
    bevelSegments: big ? 1 : 3,
    UVGenerator: {
      generateTopUV: (_g, v, a, b, c) => [uv(v[a * 3] ?? 0, v[a * 3 + 1] ?? 0), uv(v[b * 3] ?? 0, v[b * 3 + 1] ?? 0), uv(v[c * 3] ?? 0, v[c * 3 + 1] ?? 0)],
      generateSideWallUV: () => [new Vector2(), new Vector2(), new Vector2(), new Vector2()],
    },
  });
  geometry.rotateX(-Math.PI / 2);
  geometry.translate(0, bevel, 0);
  return geometry;
}

export function buildPieceMesh(puzzle: Puzzle, piece: Piece, look: PieceLook): Mesh {
  const mesh = new Mesh(pieceGeometry(puzzle, piece, look.thickness), [look.face, look.side]);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.userData = { pieceId: piece.id };
  return mesh;
}

export function paintBorder(mesh: Mesh, look: PieceLook, color: string): () => void {
  const paint = new MeshBasicMaterial({ color, toneMapped: false });
  const outline = new Mesh(mesh.geometry, paint);
  outline.scale.set(1.09, 0.8, 1.09);
  mesh.material = [look.face, paint];
  mesh.add(outline);
  return () => {
    mesh.material = [look.face, look.side];
    mesh.remove(outline);
    paint.dispose();
  };
}

export function disposeLook(look: PieceLook): void {
  look.face.dispose();
  look.side.dispose();
}
