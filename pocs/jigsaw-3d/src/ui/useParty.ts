import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { config } from "../config";
import type { Engine } from "../game/engine";
import { loadPicture, loadSample } from "../image/picture";
import { logger } from "../logger";
import { Party, type PartyView } from "../net/party";
import { newRoomId, openRoom, roomFromHash } from "../net/room";
import { readName, readTable, saveName, saveTable, type SavedTable } from "../net/storage";

const EMPTY: PartyView = { room: "", connected: false, seat: 0, players: [], count: undefined, rotation: false, picture: undefined };
const noop = (): (() => void) => () => undefined;

export const isTall = (): boolean => window.innerHeight > window.innerWidth;

export function useParty(engine: Engine | undefined, onTrouble: (text: string) => void) {
  const [party, setParty] = useState<Party | undefined>(undefined);
  const [room, setRoom] = useState(() => roomFromHash(window.location.hash));
  const [name, setName] = useState(readName);
  const [named, setNamed] = useState(false);
  const [savedRoom, setSavedRoom] = useState("");
  const view = useSyncExternalStore(party?.subscribe ?? noop, party?.getView ?? (() => EMPTY));

  const report = useCallback(
    (e: unknown) => {
      const message = e instanceof Error ? e.message : String(e);
      logger.error("table failed", { message });
      onTrouble(message);
    },
    [onTrouble],
  );

  useEffect(() => {
    if (!engine) return;
    let closed = false;
    const saved = readTable();
    const mine = room !== "" && saved?.room === room ? saved : undefined;
    setSavedRoom(saved?.room ?? "");
    const save = (table: SavedTable) => {
      try {
        saveTable(table);
        setSavedRoom(table.room);
      } catch (e) {
        logger.error("table not saved", { message: String(e) });
        onTrouble("This table could not be saved on this device. Keep this tab open to keep the puzzle.");
      }
    };
    const created = new Party(engine, { open: openRoom, loadPicture, save, onTrouble }, room !== "" && !mine);
    const first = async () => {
      const [sample] = config.samples;
      if (!sample) throw new Error("no sample pictures");
      const picture = await loadSample(sample);
      if (!closed) await created.play(picture, config.defaultCount, false, isTall());
    };
    const begin = async () => {
      if (!mine) return first();
      try {
        await created.restore(mine.game);
      } catch (e) {
        report(e);
        await first();
      }
    };
    begin()
      .catch(report)
      .finally(() => {
        if (!closed) setParty(created);
      });
    const reload = () => window.location.reload();
    window.addEventListener("pagehide", created.saveNow);
    window.addEventListener("hashchange", reload);
    return () => {
      closed = true;
      window.removeEventListener("pagehide", created.saveNow);
      window.removeEventListener("hashchange", reload);
      created.leave();
      setParty(undefined);
    };
  }, [engine]);

  useEffect(() => {
    if (party && room && named) party.connect(room, name).catch(report);
  }, [party, room, named]);

  return {
    party,
    view,
    room,
    name,
    named,
    savedRoom,
    rename: (next: string) => {
      saveName(next);
      setName(next);
      setNamed(true);
      party?.rename(next);
    },
    share: () => {
      if (!party) return;
      const id = newRoomId();
      party.hostTable();
      window.history.replaceState(null, "", `#room=${id}`);
      setRoom(id);
    },
    leave: () => {
      party?.leave();
      window.history.replaceState(null, "", window.location.pathname);
      setRoom("");
      setNamed(false);
    },
  };
}
