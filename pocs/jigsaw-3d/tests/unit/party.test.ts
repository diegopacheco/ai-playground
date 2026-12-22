import { beforeEach, describe, expect, test } from "bun:test";
import type { Action, GameState } from "../../src/game/actions";
import type { StartRequest } from "../../src/game/engine";
import type { Picture, PictureRef } from "../../src/image/picture";
import { Party, type Table } from "../../src/net/party";
import type { OpenRoom, RoomEvents } from "../../src/net/room";
import type { SavedTable } from "../../src/net/storage";
import { chooseGrid } from "../../src/puzzle/grid";
import { createPuzzle, dropPiece, pieceStates, placePiece, restorePieces, type Puzzle } from "../../src/puzzle/puzzle";
import { seeded } from "../../src/puzzle/rng";

const settle = () => new Promise((r) => setTimeout(r, 5));

class FakeTable implements Table {
  me = "";
  puzzle: Puzzle | undefined;
  released: string[] = [];
  gate: Promise<void> = Promise.resolve();
  onAction: (action: Action) => void = () => undefined;

  async start(r: StartRequest): Promise<void> {
    const fresh = createPuzzle(chooseGrid(r.count, r.picture.aspect), seeded(r.seed), { rotation: r.rotation, tall: r.tall });
    this.puzzle = r.state ? restorePieces(fresh, r.state.pieces) : fresh;
    await this.gate;
  }

  apply(action: Action): void {
    if (!this.puzzle) return;
    if (action.kind === "place") this.puzzle = placePiece(this.puzzle, action.id);
    if (action.kind === "drop") this.puzzle = dropPiece(this.puzzle, action.id, { x: action.x, z: action.z }).puzzle;
  }

  act(action: Action): void {
    this.apply(action);
    this.onAction(action);
  }

  releasePeer(peer: string): void {
    this.released.push(peer);
  }

  exportState(): GameState {
    return { pieces: this.puzzle ? pieceStates(this.puzzle) : [], byHand: 0, elapsed: 1000, solving: false };
  }

  get placed(): number {
    return this.puzzle?.pieces.filter((p) => p.placed).length ?? 0;
  }
}

class Net {
  readonly peers = new Map<string, RoomEvents>();
  readonly sent: { readonly from: string; readonly text: string }[] = [];

  opener(id: string): OpenRoom {
    return async (_room, events) => {
      const others = [...this.peers];
      this.peers.set(id, events);
      queueMicrotask(() => {
        for (const [other, e] of others) {
          e.onJoin(id);
          events.onJoin(other);
        }
      });
      return {
        me: id,
        send: (message, peer) => {
          const text = JSON.stringify(message);
          this.sent.push({ from: id, text });
          for (const [other, e] of this.peers) if (other !== id && (peer === undefined || peer === other)) queueMicrotask(() => e.onMessage(JSON.parse(text), id));
        },
        leave: () => {
          this.peers.delete(id);
          for (const e of this.peers.values()) e.onLeave(id);
        },
      };
    };
  }
}

const loadPicture = async (ref: PictureRef): Promise<Picture> => {
  if (ref.kind === "photo" && ref.data === "") throw new Error("photo without data");
  return { image: {} as HTMLImageElement, name: ref.kind === "photo" ? ref.name : ref.id, aspect: 1.5, ref };
};
const sample = (id: string) => loadPicture({ kind: "sample", id });

let net = new Net();
beforeEach(() => {
  net = new Net();
});

function seat(id: string, guest: boolean) {
  const table = new FakeTable();
  const saves: SavedTable[] = [];
  const troubles: string[] = [];
  const party = new Party(table, { open: net.opener(id), loadPicture, save: (t) => saves.push(t), onTrouble: (t) => troubles.push(t) }, guest);
  return { table, party, saves, troubles };
}

async function sharedTable() {
  const host = seat("a-host", false);
  await host.party.play(await sample("yosemite"), 24, false, false);
  host.party.hostTable();
  await host.party.connect("room", "Ana");
  const guest = seat("z-guest", true);
  await guest.party.play(await sample("sunset-lake"), 24, false, false);
  return { host, guest };
}

describe("playing together", () => {
  test("a guest gets the table of the person who shared, with the pieces already placed", async () => {
    const { host, guest } = await sharedTable();
    host.table.act({ kind: "place", id: 3 });
    await guest.party.connect("room", "Bob");
    await settle();
    expect(guest.party.getView().picture?.name).toBe("yosemite");
    expect(guest.table.puzzle).toEqual(host.table.puzzle);
    expect(guest.table.placed).toBe(1);
    expect(host.party.getView().players.map((p) => p.name)).toEqual(["Bob"]);
    expect(guest.party.getView().players.map((p) => p.name)).toEqual(["Ana"]);
  });

  test("moves go both ways", async () => {
    const { host, guest } = await sharedTable();
    await guest.party.connect("room", "Bob");
    await settle();
    guest.table.act({ kind: "place", id: 5 });
    host.table.act({ kind: "drop", id: 7, x: 9, z: 9 });
    await settle();
    expect(host.table.puzzle?.pieces[5]?.placed).toBe(true);
    expect(guest.table.puzzle?.pieces[7]?.pos).toEqual({ x: 9, z: 9 });
  });

  test("a move made while the guest is still cutting is not lost", async () => {
    const { host, guest } = await sharedTable();
    let open = () => undefined as void;
    guest.table.gate = new Promise((r) => (open = r));
    await guest.party.connect("room", "Bob");
    await settle();
    host.table.act({ kind: "place", id: 2 });
    await settle();
    expect(guest.table.placed).toBe(0);
    open();
    await settle();
    expect(guest.table.placed).toBe(1);
  });

  test("a new puzzle from a guest replaces the puzzle for everyone", async () => {
    const { host, guest } = await sharedTable();
    await guest.party.connect("room", "Bob");
    await settle();
    await guest.party.play(await sample("lake-tahoe"), 52, true, false);
    await settle();
    expect(host.party.getView()).toMatchObject({ count: 52, rotation: true });
    expect(host.table.puzzle).toEqual(guest.table.puzzle);
  });

  test("two new puzzles at the same moment end as one", async () => {
    const { host, guest } = await sharedTable();
    await guest.party.connect("room", "Bob");
    await settle();
    await Promise.all([host.party.play(await sample("los-angeles"), 8, false, false), guest.party.play(await sample("lake-tahoe"), 8, false, false)]);
    await settle();
    expect(host.party.getView().picture?.name).toBe(guest.party.getView().picture?.name ?? "none");
    expect(host.table.puzzle).toEqual(guest.table.puzzle);
  });

  test("the puzzle goes on after the person who shared leaves, and a third player can still join", async () => {
    const { host, guest } = await sharedTable();
    await guest.party.connect("room", "Bob");
    await settle();
    host.table.act({ kind: "place", id: 1 });
    await settle();
    host.party.leave();
    expect(guest.table.released).toContain("a-host");
    const third = seat("m-third", true);
    await third.party.play(await sample("sunset-lake"), 24, false, false);
    await third.party.connect("room", "Cleo");
    await settle();
    expect(third.table.puzzle).toEqual(guest.table.puzzle);
    expect(third.table.placed).toBe(1);
  });

  test("an uploaded photo is sent once, not again on every shuffle", async () => {
    const { host, guest } = await sharedTable();
    await guest.party.connect("room", "Bob");
    await settle();
    const photo = await loadPicture({ kind: "photo", key: "k1", name: "cat.jpg", data: "data:image/jpeg;base64,CATCAT" });
    await host.party.play(photo, 8, false, false);
    await settle();
    await host.party.play(photo, 8, false, false);
    await settle();
    expect(net.sent.filter((m) => m.text.includes("CATCAT")).length).toBe(1);
    expect(guest.troubles).toEqual([]);
    expect(guest.table.puzzle).toEqual(host.table.puzzle);
  });

  test("every player gets a color of their own, all agree on it, and nobody already seated changes", async () => {
    const { host, guest } = await sharedTable();
    await settle();
    await guest.party.connect("room", "Bob");
    await settle();
    const third = seat("b-third", true);
    await third.party.play(await sample("sunset-lake"), 24, false, false);
    await third.party.connect("room", "Cleo");
    await settle();
    expect([host, guest, third].map((p) => p.party.getView().seat)).toEqual([0, 1, 2]);
    for (const p of [host, guest, third]) {
      const v = p.party.getView();
      expect([v.seat, ...v.players.map((x) => x.seat)].sort()).toEqual([0, 1, 2]);
    }
    guest.party.leave();
    const fourth = seat("a-fourth", true);
    await fourth.party.play(await sample("sunset-lake"), 24, false, false);
    await fourth.party.connect("room", "Dan");
    await settle();
    expect([host, third, fourth].map((p) => p.party.getView().seat)).toEqual([0, 2, 1]);
  });

  test("broken messages are ignored", async () => {
    const { host } = await sharedTable();
    const before = host.table.puzzle;
    const events = net.peers.get("a-host");
    for (const bad of [null, 4, {}, { type: "act", game: 1 }, { type: "act", game: "x", action: { kind: "move", id: 1, x: "a", z: null } }, { type: "game", game: { spec: {}, state: {} } }]) events?.onMessage(bad, "evil");
    await settle();
    expect(host.table.puzzle).toBe(before);
    expect(host.party.getView().players).toEqual([]);
  });
});

describe("the saved table", () => {
  test("only the person who shares saves, and gets the puzzle back later", async () => {
    const { host, guest } = await sharedTable();
    await guest.party.connect("room", "Bob");
    await settle();
    host.table.act({ kind: "place", id: 4 });
    await settle();
    guest.party.leave();
    host.party.leave();
    expect(guest.saves).toEqual([]);
    const saved = host.saves.at(-1);
    if (!saved) throw new Error("nothing saved");
    const back = seat("a-host", false);
    await back.party.restore(saved.game);
    expect(saved.room).toBe("room");
    expect(back.table.puzzle).toEqual(host.table.puzzle);
  });

  test("coming back takes the progress the others made meanwhile", async () => {
    const { host, guest } = await sharedTable();
    await guest.party.connect("room", "Bob");
    await settle();
    host.party.leave();
    const saved = host.saves.at(-1);
    if (!saved) throw new Error("nothing saved");
    guest.table.act({ kind: "place", id: 6 });
    guest.table.act({ kind: "drop", id: 8, x: 7, z: 7 });
    const back = seat("a-host", false);
    await back.party.restore(saved.game);
    await back.party.connect("room", "Ana");
    await settle();
    expect(back.table.puzzle?.pieces[6]?.placed).toBe(true);
    expect(back.table.puzzle?.pieces[8]?.pos).toEqual({ x: 7, z: 7 });
  });
});
