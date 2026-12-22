import type { Action, GameState } from "../game/actions";
import { PHOTO_PREFIX, type PictureRef } from "../image/picture";
import { isPieceCount, type PieceCount } from "../puzzle/counts";
import type { PieceState, Turns } from "../puzzle/puzzle";

export type Spec = {
  readonly epoch: number;
  readonly id: string;
  readonly seed: number;
  readonly count: PieceCount;
  readonly rotation: boolean;
  readonly tall: boolean;
  readonly picture: PictureRef;
};

export type SavedGame = { readonly spec: Spec; readonly state: GameState };

export type Rank = { readonly epoch: number; readonly id: string; readonly placed: number; readonly live: boolean };

export type Message =
  | { readonly type: "hello"; readonly name: string; readonly seat: number; readonly since: number; readonly rank: Rank }
  | { readonly type: "ask"; readonly photo: string }
  | { readonly type: "game"; readonly game: SavedGame }
  | { readonly type: "act"; readonly game: string; readonly action: Action };

type Json = Readonly<Record<string, unknown>>;

export const NAME_LENGTH = 24;
const MAX_PIECES = 1200;

const isJson = (v: unknown): v is Json => typeof v === "object" && v !== null && !Array.isArray(v);
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isText = (v: unknown, max = 100): v is string => typeof v === "string" && v.length <= max;
const isSeat = (v: unknown): v is number => isNumber(v) && Number.isInteger(v) && v >= 0 && v < 1000;
const isTurns = (v: unknown): v is Turns => v === 0 || v === 1 || v === 2 || v === 3;

export function cleanName(name: string): string {
  return name.replace(/\s+/g, " ").trim().slice(0, NAME_LENGTH);
}

export function outranks(a: Rank, b: Rank): boolean {
  if (a.epoch !== b.epoch) return a.epoch > b.epoch;
  if (a.id !== b.id) return a.id > b.id;
  if (a.placed !== b.placed) return a.placed > b.placed;
  return a.live && !b.live;
}

export function placedCount(state: GameState): number {
  return state.pieces.filter((p) => p[3] === 1).length;
}

function parsePicture(v: unknown): PictureRef | undefined {
  if (!isJson(v)) return undefined;
  if (v.kind === "sample" && isText(v.id)) return { kind: "sample", id: v.id };
  if (v.kind !== "photo" || !isText(v.key) || !isText(v.name, 300) || typeof v.data !== "string") return undefined;
  if (v.data !== "" && !v.data.startsWith(PHOTO_PREFIX)) return undefined;
  return { kind: "photo", key: v.key, name: v.name, data: v.data };
}

function parsePiece(v: unknown): PieceState | undefined {
  if (!Array.isArray(v)) return undefined;
  const [x, z, turns, placed]: unknown[] = v;
  if (!isNumber(x) || !isNumber(z) || !isTurns(turns) || (placed !== 0 && placed !== 1)) return undefined;
  return [x, z, turns, placed];
}

export function parseGame(v: unknown): SavedGame | undefined {
  if (!isJson(v) || !isJson(v.spec) || !isJson(v.state)) return undefined;
  const { epoch, id, seed, count, rotation, tall } = v.spec;
  const { pieces, byHand, elapsed, solving } = v.state;
  const picture = parsePicture(v.spec.picture);
  if (!picture || !isNumber(epoch) || !isText(id) || !isNumber(seed) || !isNumber(count) || !isPieceCount(count)) return undefined;
  if (typeof rotation !== "boolean" || typeof tall !== "boolean" || typeof solving !== "boolean") return undefined;
  if (!isNumber(byHand) || !isNumber(elapsed) || !Array.isArray(pieces) || pieces.length > MAX_PIECES) return undefined;
  const parsed = pieces.map(parsePiece).filter((p) => p !== undefined);
  if (parsed.length !== pieces.length) return undefined;
  return { spec: { epoch, id, seed, count, rotation, tall, picture }, state: { pieces: parsed, byHand, elapsed, solving } };
}

function parseAction(v: unknown): Action | undefined {
  if (!isJson(v)) return undefined;
  const { kind, id, x, z, turns } = v;
  if (kind === "solve") return { kind };
  if (!isNumber(id)) return undefined;
  if (kind === "place") return { kind, id };
  if (kind === "turn" && isTurns(turns)) return { kind, id, turns };
  if ((kind === "move" || kind === "drop") && isNumber(x) && isNumber(z)) return { kind, id, x, z };
  return undefined;
}

export function parseMessage(v: unknown): Message | undefined {
  if (!isJson(v)) return undefined;
  switch (v.type) {
    case "hello": {
      const r = v.rank;
      if (!isSeat(v.seat) || !isNumber(v.since)) return undefined;
      if (typeof v.name !== "string" || !isJson(r) || !isNumber(r.epoch) || !isText(r.id) || !isNumber(r.placed)) return undefined;
      return { type: "hello", name: cleanName(v.name) || "Player", seat: v.seat, since: v.since, rank: { epoch: r.epoch, id: r.id, placed: r.placed, live: r.live === true } };
    }
    case "ask":
      return isText(v.photo) ? { type: "ask", photo: v.photo } : undefined;
    case "game": {
      const game = parseGame(v.game);
      return game && { type: "game", game };
    }
    case "act": {
      const action = parseAction(v.action);
      return action && isText(v.game) ? { type: "act", game: v.game, action } : undefined;
    }
    default:
      return undefined;
  }
}
