import type { PictureRef } from "../image/picture";
import { cleanName, parseGame, type SavedGame } from "./messages";

export type SavedTable = { readonly room: string; readonly game: SavedGame };

const NAME = "jigsaw-3d.name";
const TABLE = "jigsaw-3d.table";
const PHOTO = "jigsaw-3d.photo";

export function readName(): string {
  return cleanName(localStorage.getItem(NAME) ?? "");
}

export function saveName(name: string): void {
  localStorage.setItem(NAME, name);
}

function readJson(key: string): unknown {
  try {
    return JSON.parse(localStorage.getItem(key) ?? "null");
  } catch {
    return null;
  }
}

function withPhoto(picture: PictureRef): PictureRef | undefined {
  if (picture.kind === "sample") return picture;
  const photo = readJson(PHOTO);
  if (typeof photo !== "object" || photo === null || !("key" in photo) || !("data" in photo)) return undefined;
  return photo.key === picture.key && typeof photo.data === "string" ? { ...picture, data: photo.data } : undefined;
}

export function readTable(): SavedTable | undefined {
  const raw = readJson(TABLE);
  if (typeof raw !== "object" || raw === null || !("room" in raw) || !("game" in raw) || typeof raw.room !== "string") return undefined;
  const game = parseGame(raw.game);
  const picture = game && withPhoto(game.spec.picture);
  return picture && { room: raw.room, game: { ...game, spec: { ...game.spec, picture } } };
}

export function saveTable({ room, game }: SavedTable): void {
  const { picture } = game.spec;
  if (picture.kind === "sample") localStorage.removeItem(PHOTO);
  else if (withPhoto(picture) === undefined) {
    localStorage.removeItem(TABLE);
    localStorage.setItem(PHOTO, JSON.stringify({ key: picture.key, data: picture.data }));
  }
  const light = picture.kind === "photo" ? { ...picture, data: "" } : picture;
  localStorage.setItem(TABLE, JSON.stringify({ room, game: { ...game, spec: { ...game.spec, picture: light } } }));
}
