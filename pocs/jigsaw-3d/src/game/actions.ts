import type { PieceState, Turns } from "../puzzle/puzzle";

export type Action =
  | { readonly kind: "move"; readonly id: number; readonly x: number; readonly z: number }
  | { readonly kind: "drop"; readonly id: number; readonly x: number; readonly z: number }
  | { readonly kind: "turn"; readonly id: number; readonly turns: Turns }
  | { readonly kind: "place"; readonly id: number }
  | { readonly kind: "solve" };

export type GameState = {
  readonly pieces: readonly PieceState[];
  readonly byHand: number;
  readonly elapsed: number;
  readonly solving: boolean;
};
