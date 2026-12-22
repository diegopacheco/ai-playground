import type { Action, GameState } from "../game/actions";
import type { StartRequest } from "../game/engine";
import type { Picture, PictureRef } from "../image/picture";
import type { PieceCount } from "../puzzle/counts";
import { outranks, parseMessage, placedCount, type Message, type Rank, type SavedGame, type Spec } from "./messages";
import type { OpenRoom, RoomLink } from "./room";
import type { SavedTable } from "./storage";

export type Table = {
  me: string;
  onAction: (action: Action) => void;
  start(request: StartRequest): Promise<void>;
  apply(action: Action, peer: string): void;
  releasePeer(peer: string): void;
  exportState(): GameState;
};

export type Player = { readonly id: string; readonly name: string; readonly seat: number };

export type PartyView = {
  readonly room: string;
  readonly connected: boolean;
  readonly seat: number;
  readonly players: readonly Player[];
  readonly count: PieceCount | undefined;
  readonly rotation: boolean;
  readonly picture: Picture | undefined;
};

export type PartyTools = {
  readonly open: OpenRoom;
  readonly loadPicture: (ref: PictureRef) => Promise<Picture>;
  readonly save: (table: SavedTable) => void;
  readonly onTrouble: (text: string) => void;
};

type Waiting = { readonly game: string; readonly action: Action; readonly from: string };

const NO_RANK: Rank = { epoch: -1, id: "", placed: 0, live: false };
const SAVE_EVERY = 800;
const MAX_WAITING = 3000;

export class Party {
  private view: PartyView = { room: "", connected: false, seat: 0, players: [], count: undefined, rotation: false, picture: undefined };
  private readonly listeners = new Set<() => void>();
  private spec: Spec | undefined;
  private ready = false;
  private live = true;
  private startPlaced = 0;
  private loads = 0;
  private link: RoomLink | undefined;
  private name = "";
  private since = 0;
  private wanted: { readonly from: string; readonly rank: Rank } | undefined;
  private waiting: Waiting[] = [];
  private asks: { readonly peer: string; readonly photo: string }[] = [];
  private saveTimer: ReturnType<typeof setTimeout> | undefined;
  private readonly table: Table;
  private readonly tools: PartyTools;
  private guest: boolean;
  private host = false;

  constructor(table: Table, tools: PartyTools, guest: boolean) {
    this.table = table;
    this.tools = tools;
    this.guest = guest;
    table.onAction = (action) => {
      if (!this.spec || !this.ready) return;
      this.send({ type: "act", game: this.spec.id, action });
      if (action.kind !== "move") this.saveSoon();
    };
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getView = (): PartyView => this.view;

  private show(change: Partial<PartyView>): void {
    this.view = { ...this.view, ...change };
    for (const l of this.listeners) l();
  }

  async play(picture: Picture, count: PieceCount, rotation: boolean, tall: boolean): Promise<void> {
    const before = this.spec?.epoch ?? 0;
    const untouched = this.guest && before === 0 && this.view.players.length === 0;
    const spec: Spec = {
      epoch: untouched ? 0 : before + 1,
      id: crypto.randomUUID(),
      seed: Math.floor(Math.random() * 2 ** 31),
      count,
      rotation,
      tall,
      picture: picture.ref,
    };
    this.live = true;
    if (await this.load(spec, picture)) this.greet();
  }

  async restore(game: SavedGame): Promise<void> {
    this.host = true;
    const picture = await this.tools.loadPicture(game.spec.picture);
    this.live = false;
    await this.load(game.spec, picture, game.state);
  }

  async connect(room: string, name: string): Promise<void> {
    this.name = name;
    this.since = Date.now();
    this.show({ room, connected: false, seat: 0, players: [] });
    const link = await this.tools.open(room, {
      onJoin: (peer) => this.greet(peer),
      onLeave: (peer) => this.forget(peer),
      onMessage: (raw, peer) => {
        const message = parseMessage(raw);
        if (message && this.view.room === room) this.receive(message, peer);
      },
      onTrouble: this.tools.onTrouble,
    });
    if (this.view.room !== room) {
      link.leave();
      return;
    }
    this.link = link;
    this.table.me = link.me;
    this.show({ connected: true });
    this.greet();
    this.saveSoon();
  }

  hostTable(): void {
    this.host = true;
    this.guest = false;
    if (this.spec?.epoch === 0) this.spec = { ...this.spec, epoch: 1 };
  }

  rename(name: string): void {
    this.name = name;
    this.greet();
  }

  leave(): void {
    this.saveNow();
    this.link?.leave();
    this.link = undefined;
    this.host = false;
    this.wanted = undefined;
    for (const p of this.view.players) this.table.releasePeer(p.id);
    this.show({ room: "", connected: false, players: [] });
  }

  saveNow = (): void => {
    clearTimeout(this.saveTimer);
    this.saveTimer = undefined;
    if (!this.host || !this.ready || !this.spec || !this.view.room) return;
    this.tools.save({ room: this.view.room, game: { spec: this.spec, state: this.table.exportState() } });
  };

  private saveSoon(): void {
    if (this.host) this.saveTimer ??= setTimeout(this.saveNow, SAVE_EVERY);
  }

  private rank(): Rank {
    if (!this.spec) return NO_RANK;
    const placed = this.ready ? placedCount(this.table.exportState()) : this.startPlaced;
    return { epoch: this.spec.epoch, id: this.spec.id, placed, live: this.live };
  }

  private send(message: Message, peer?: string): void {
    this.link?.send(message, peer);
  }

  private greet(peer?: string): void {
    this.send({ type: "hello", name: this.name, seat: this.view.seat, since: this.since, rank: this.rank() }, peer);
  }

  private async load(spec: Spec, picture: Picture, state?: GameState): Promise<boolean> {
    const turn = ++this.loads;
    this.spec = spec;
    this.ready = false;
    this.startPlaced = state ? placedCount(state) : 0;
    this.show({ count: spec.count, rotation: spec.rotation, picture });
    await this.table.start({ picture, count: spec.count, rotation: spec.rotation, tall: spec.tall, seed: spec.seed, state });
    if (turn !== this.loads) return false;
    this.ready = true;
    for (const w of this.waiting) if (w.game === spec.id) this.table.apply(w.action, w.from);
    this.waiting = [];
    for (const a of this.asks) this.answer(a.peer, a.photo);
    this.asks = [];
    this.saveSoon();
    return true;
  }

  private answer(peer: string, photo: string): void {
    if (!this.spec) return;
    const { picture } = this.spec;
    const light = picture.kind === "photo" && picture.key === photo ? { ...picture, data: "" } : picture;
    this.send({ type: "game", game: { spec: { ...this.spec, picture: light }, state: this.table.exportState() } }, peer);
  }

  private receive(message: Message, from: string): void {
    switch (message.type) {
      case "hello":
        this.meet({ id: from, name: message.name, seat: message.seat }, message.rank);
        this.keepOwnSeat(from, message.seat, message.since);
        return;
      case "ask":
        if (this.ready) this.answer(from, message.photo);
        else this.asks.push({ peer: from, photo: message.photo });
        return;
      case "game":
        this.adopt(message.game).catch((e: unknown) => this.tools.onTrouble(`The shared puzzle could not be opened: ${e instanceof Error ? e.message : String(e)}`));
        return;
      case "act":
        if (this.ready && message.game === this.spec?.id) {
          this.table.apply(message.action, from);
          if (message.action.kind !== "move") this.saveSoon();
        } else if (this.waiting.length < MAX_WAITING) this.waiting.push({ game: message.game, action: message.action, from });
        return;
    }
  }

  private keepOwnSeat(peer: string, seat: number, since: number): void {
    if (seat !== this.view.seat) return;
    const theyWereFirst = since === this.since ? peer < this.table.me : since < this.since;
    if (!theyWereFirst) return;
    const taken = new Set(this.view.players.map((p) => p.seat));
    let free = 0;
    while (taken.has(free)) free++;
    this.show({ seat: free });
    this.greet();
  }

  private meet(player: Player, rank: Rank): void {
    const peer = player.id;
    this.show({ players: [...this.view.players.filter((p) => p.id !== peer), player].sort((a, b) => a.seat - b.seat) });
    const mine = this.rank();
    if (outranks(rank, mine)) {
      if (this.wanted && !outranks(rank, this.wanted.rank)) return;
      this.wanted = { from: peer, rank };
      this.send({ type: "ask", photo: this.spec?.picture.kind === "photo" ? this.spec.picture.key : "" }, peer);
    } else if (outranks(mine, rank)) this.greet(peer);
    else this.live = true;
  }

  private async adopt(game: SavedGame): Promise<void> {
    this.wanted = undefined;
    const rank: Rank = { epoch: game.spec.epoch, id: game.spec.id, placed: placedCount(game.state), live: true };
    if (!outranks(rank, this.rank())) return;
    const mine = this.view.picture;
    const { picture: ref } = game.spec;
    const known = mine && mine.ref.kind === "photo" && ref.kind === "photo" && mine.ref.key === ref.key ? mine : undefined;
    const picture = known ?? (await this.tools.loadPicture(ref));
    if (!outranks(rank, this.rank())) return;
    this.live = true;
    await this.load({ ...game.spec, picture: picture.ref }, picture, game.state);
  }

  private forget(peer: string): void {
    this.table.releasePeer(peer);
    this.show({ players: this.view.players.filter((p) => p.id !== peer) });
    if (this.wanted?.from !== peer) return;
    this.wanted = undefined;
    this.greet();
  }
}
