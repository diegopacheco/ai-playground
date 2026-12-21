import { CanvasTexture, Group, type Mesh, Plane, Raycaster, SRGBColorSpace, Vector2, Vector3 } from "three";
import { createSound, type Sound } from "../audio/sound";
import { cropToCanvas, type Picture } from "../image/picture";
import { logger } from "../logger";
import type { Vec2 } from "../puzzle/board";
import type { PieceCount } from "../puzzle/counts";
import { chooseGrid } from "../puzzle/grid";
import { bringToFront, createPuzzle, distance, dropPiece, isSolved, pickPiece, placePiece, progress, rotatePiece, snaps, solveOrder, type Puzzle } from "../puzzle/puzzle";
import { seeded } from "../puzzle/rng";
import { createEffects, type Effects } from "../render/effects";
import { buildPieceMesh, createLook, disposeLook, type PieceLook } from "../render/pieces";
import { createRoom, type Room } from "../render/room";
import { createStage, type Stage } from "../render/stage";
import { createTray, type Tray } from "../render/tray";
import { easeInOutCubic, easeOutBack, easeOutCubic, Tweens } from "../render/tween";

export type Phase = "idle" | "cutting" | "playing" | "solving" | "solved";

export type Snapshot = {
  readonly phase: Phase;
  readonly placed: number;
  readonly total: number;
  readonly byHand: number;
  readonly cut: number;
  readonly cols: number;
  readonly rows: number;
  readonly startedAt: number;
  readonly finishedAt: number;
  readonly pictureName: string;
  readonly rotation: boolean;
};

export type StartRequest = { readonly picture: Picture; readonly count: PieceCount; readonly rotation: boolean; readonly ghost: boolean };

type Drag = { readonly id: number; readonly pointerId: number; readonly offset: Vec2; readonly x: number; readonly y: number; moved: boolean };

type Session = {
  puzzle: Puzzle;
  readonly meshes: Mesh[];
  readonly restY: Map<number, number>;
  readonly angle: Map<number, number>;
  readonly look: PieceLook;
  readonly tray: Tray;
  readonly texture: CanvasTexture;
  readonly group: Group;
};

const EMPTY: Snapshot = { phase: "idle", placed: 0, total: 0, byHand: 0, cut: 0, cols: 0, rows: 0, startedAt: 0, finishedAt: 0, pictureName: "", rotation: false };
const QUARTER = Math.PI / 2;
const TAU = Math.PI * 2;

export class Engine {
  private readonly stage: Stage;
  private readonly room: Room;
  private readonly effects: Effects;
  private readonly sound: Sound;
  private readonly tweens = new Tweens();
  private readonly listeners = new Set<() => void>();
  private readonly ray = new Raycaster();
  private readonly floor = new Plane(new Vector3(0, 1, 0), 0);
  private snapshot: Snapshot = EMPTY;
  private session: Session | undefined;
  private drag: Drag | undefined;
  private generation = 0;
  private framed = false;
  private readonly host: HTMLElement;

  constructor(host: HTMLElement) {
    this.host = host;
    this.stage = createStage(host);
    this.room = createRoom(this.stage, () => logger.info("props loaded"));
    this.effects = createEffects(this.stage.scene);
    this.sound = createSound();
    this.stage.onFrame((now) => {
      this.tweens.tick(now);
      this.effects.tick(now);
    });
    host.addEventListener("pointerdown", this.onDown, { capture: true });
    host.addEventListener("pointermove", this.onHover);
    window.addEventListener("pointermove", this.onMove);
    window.addEventListener("pointerup", this.onUp);
    window.addEventListener("pointercancel", this.onUp);
    host.addEventListener("contextmenu", this.onContext);
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getSnapshot = (): Snapshot => this.snapshot;

  private emit(change: Partial<Snapshot>): void {
    this.snapshot = { ...this.snapshot, ...change };
    for (const l of this.listeners) l();
  }

  async start(request: StartRequest): Promise<void> {
    const generation = ++this.generation;
    this.tweens.clear();
    this.effects.clear();
    this.drag = undefined;
    this.teardown();
    const grid = chooseGrid(request.count, request.picture.aspect);
    const total = grid.cols * grid.rows;
    this.emit({ ...EMPTY, phase: "cutting", total, cols: grid.cols, rows: grid.rows, pictureName: request.picture.name, rotation: request.rotation });
    const puzzle = createPuzzle(grid, seeded(Math.floor(Math.random() * 2 ** 31)), { rotation: request.rotation });
    const maxSide = Math.min(this.stage.renderer.capabilities.maxTextureSize, total > 300 ? 4096 : 2048);
    const texture = new CanvasTexture(cropToCanvas(request.picture, grid.cols / grid.rows, maxSide));
    texture.colorSpace = SRGBColorSpace;
    texture.anisotropy = this.stage.renderer.capabilities.getMaxAnisotropy();
    const look = createLook(texture, puzzle.board.cell);
    const tray = createTray(puzzle.board, texture, this.room.wood, look.thickness, request.ghost);
    const group = new Group();
    group.add(tray.group);
    this.stage.scene.add(group);
    const session: Session = { puzzle, meshes: [], restY: new Map(), angle: new Map(), look, tray, texture, group };
    this.session = session;
    this.room.showPicture(texture);
    const half = this.extent(puzzle);
    this.room.fit(half.x, half.z);
    this.stage.frameTo(half.x, half.z, !this.framed);
    this.framed = true;

    const batch = total > 300 ? 60 : total;
    for (let i = 0; i < total; i += batch) {
      for (const piece of puzzle.pieces.slice(i, i + batch)) {
        const mesh = buildPieceMesh(puzzle, piece, look);
        const angle = piece.yaw - piece.turns * QUARTER;
        mesh.position.set(piece.pos.x, 0, piece.pos.z);
        mesh.rotation.y = angle;
        session.angle.set(piece.id, angle);
        session.restY.set(piece.id, 0);
        session.meshes.push(mesh);
        group.add(mesh);
      }
      this.emit({ cut: Math.min(total, i + batch) / total });
      await new Promise((r) => requestAnimationFrame(r));
      if (generation !== this.generation) return;
    }
    logger.info("puzzle cut", { pieces: total, cols: grid.cols, rows: grid.rows, rotation: request.rotation });
    this.emit({ phase: "playing", cut: 1, startedAt: Date.now() });
  }

  private extent(puzzle: Puzzle): Vector3 {
    let x = puzzle.board.width / 2;
    let z = puzzle.board.height / 2;
    for (const p of puzzle.pieces) {
      x = Math.max(x, Math.abs(p.pos.x));
      z = Math.max(z, Math.abs(p.pos.z));
    }
    return new Vector3(x + puzzle.board.cell * 0.8, 0, z + puzzle.board.cell * 0.8);
  }

  private teardown(): void {
    const s = this.session;
    if (!s) return;
    this.stage.scene.remove(s.group);
    for (const m of s.meshes) m.geometry.dispose();
    s.tray.dispose();
    disposeLook(s.look);
    s.texture.dispose();
    this.session = undefined;
  }

  setGhost(visible: boolean): void {
    this.session?.tray.setGhost(visible);
  }

  setMuted(muted: boolean): void {
    this.sound.setMuted(muted);
  }

  autoSolve(): void {
    const s = this.session;
    if (!s || this.snapshot.phase !== "playing") return;
    const order = solveOrder(s.puzzle);
    if (order.length === 0) return;
    this.emit({ phase: "solving" });
    const n = order.length;
    const stagger = Math.max(5, Math.min(150, 5200 / n));
    const flight = n > 300 ? 520 : 760;
    const now = performance.now();
    const arc = s.puzzle.board.cell * 1.6 + 0.4;
    order.forEach((id, i) => {
      const mesh = s.meshes[id];
      const piece = s.puzzle.pieces[id];
      if (!mesh || !piece) return;
      const from = mesh.position.clone();
      const fromAngle = s.angle.get(id) ?? 0;
      const toAngle = Math.round(fromAngle / TAU) * TAU;
      this.tweens.add(
        now,
        i * stagger,
        flight,
        easeInOutCubic,
        (k) => {
          mesh.position.set(from.x + (piece.home.x - from.x) * k, from.y * (1 - k) + Math.sin(Math.PI * k) * arc, from.z + (piece.home.z - from.z) * k);
          mesh.rotation.y = fromAngle + (toAngle - fromAngle) * k;
        },
        () => {
          s.angle.set(id, toAngle);
          this.land(id, n <= 120 || i % 12 === 0);
        },
      );
    });
  }

  private land(id: number, flair: boolean): void {
    const s = this.session;
    if (!s) return;
    s.puzzle = placePiece(s.puzzle, id);
    s.restY.set(id, 0);
    const piece = s.puzzle.pieces[id];
    if (flair && piece) this.effects.sparkle(piece.home.x, s.look.thickness, piece.home.z, s.puzzle.board.cell);
    this.sound.snap();
    const p = progress(s.puzzle);
    const byHand = this.snapshot.phase === "playing" ? this.snapshot.byHand + 1 : this.snapshot.byHand;
    this.emit({ placed: p.placed, byHand });
    if (isSolved(s.puzzle)) this.finish();
  }

  private finish(): void {
    const s = this.session;
    if (!s) return;
    this.emit({ phase: "solved", finishedAt: Date.now() });
    logger.info("puzzle solved", { pieces: s.puzzle.pieces.length, byHand: this.snapshot.byHand });
    this.sound.fanfare();
    this.effects.confetti(s.puzzle.board.width / 2 + 1, s.puzzle.board.height / 2 + 1);
    this.stage.topView();
  }

  private floorPoint(clientX: number, clientY: number, height: number): Vec2 | undefined {
    const rect = this.stage.renderer.domElement.getBoundingClientRect();
    const ndc = new Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.ray.setFromCamera(ndc, this.stage.camera);
    this.floor.constant = -height;
    const hit = this.ray.ray.intersectPlane(this.floor, new Vector3());
    return hit ? { x: hit.x, z: hit.z } : undefined;
  }

  private onDown = (e: PointerEvent): void => {
    const s = this.session;
    if (!s || e.button !== 0 || this.snapshot.phase !== "playing") return;
    const point = this.floorPoint(e.clientX, e.clientY, s.look.thickness);
    if (!point) return;
    const id = pickPiece(s.puzzle, point);
    if (id === undefined) return;
    const mesh = s.meshes[id];
    if (!mesh) return;
    e.stopPropagation();
    e.preventDefault();
    s.puzzle = bringToFront(s.puzzle, id);
    this.drag = { id, pointerId: e.pointerId, offset: { x: mesh.position.x - point.x, z: mesh.position.z - point.z }, x: e.clientX, y: e.clientY, moved: false };
    this.stage.controls.enabled = false;
    this.host.style.cursor = "grabbing";
    mesh.renderOrder = 1;
    const lift = s.look.thickness * 2.5 + 0.15;
    const fromY = mesh.position.y;
    this.tweens.add(performance.now(), 0, 120, easeOutCubic, (k) => {
      if (this.drag?.id === id) mesh.position.y = fromY + (lift - fromY) * k;
    });
    this.sound.pick();
  };

  private onMove = (e: PointerEvent): void => {
    const s = this.session;
    const d = this.drag;
    if (!s || !d || e.pointerId !== d.pointerId) return;
    if (!d.moved && Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4) d.moved = true;
    if (!d.moved) return;
    const point = this.floorPoint(e.clientX, e.clientY, s.look.thickness);
    const mesh = s.meshes[d.id];
    if (!point || !mesh) return;
    mesh.position.x = point.x + d.offset.x;
    mesh.position.z = point.z + d.offset.z;
  };

  private onHover = (e: PointerEvent): void => {
    const s = this.session;
    if (!s || this.drag) return;
    const point = this.snapshot.phase === "playing" ? this.floorPoint(e.clientX, e.clientY, s.look.thickness) : undefined;
    this.host.style.cursor = point && pickPiece(s.puzzle, point) !== undefined ? "grab" : "";
  };

  private onContext = (e: MouseEvent): void => {
    e.preventDefault();
  };

  private onUp = (e: PointerEvent): void => {
    const s = this.session;
    const d = this.drag;
    if (!s || !d || e.pointerId !== d.pointerId) return;
    this.drag = undefined;
    this.stage.controls.enabled = true;
    this.host.style.cursor = "grab";
    const mesh = s.meshes[d.id];
    if (!mesh) return;
    mesh.renderOrder = 0;
    if (!d.moved && s.puzzle.rules.rotation) {
      s.puzzle = rotatePiece(s.puzzle, d.id);
      const from = s.angle.get(d.id) ?? 0;
      const to = from - QUARTER;
      s.angle.set(d.id, to);
      this.tweens.add(performance.now(), 0, 260, easeOutBack, (k) => {
        mesh.rotation.y = from + (to - from) * k;
      });
      this.release(d.id, mesh);
      return;
    }
    this.release(d.id, mesh);
  };

  private release(id: number, mesh: Mesh): void {
    const s = this.session;
    if (!s) return;
    const pos = { x: mesh.position.x, z: mesh.position.z };
    const piece = s.puzzle.pieces[id];
    if (!piece) return;
    if (!snaps(s.puzzle, piece, pos)) {
      s.puzzle = dropPiece(s.puzzle, id, pos).puzzle;
      this.settle(id, mesh);
      return;
    }
    const from = mesh.position.clone();
    const fromAngle = s.angle.get(id) ?? 0;
    const toAngle = Math.round(fromAngle / TAU) * TAU;
    s.angle.set(id, toAngle);
    this.tweens.add(
      performance.now(),
      0,
      170,
      easeOutCubic,
      (k) => {
        mesh.position.set(from.x + (piece.home.x - from.x) * k, from.y * (1 - k), from.z + (piece.home.z - from.z) * k);
        mesh.rotation.y = fromAngle + (toAngle - fromAngle) * k;
      },
      () => {
        this.effects.sparkle(piece.home.x, s.look.thickness, piece.home.z, s.puzzle.board.cell);
        this.land(id, false);
      },
    );
  }

  private settle(id: number, mesh: Mesh): void {
    const s = this.session;
    if (!s) return;
    let y = 0;
    const here = { x: mesh.position.x, z: mesh.position.z };
    for (const p of s.puzzle.pieces) {
      if (p.id === id || p.placed) continue;
      const other = s.meshes[p.id];
      if (!other) continue;
      if (distance(here, { x: other.position.x, z: other.position.z }) < s.puzzle.board.cell * 0.9) y = Math.max(y, (s.restY.get(p.id) ?? 0) + s.look.thickness);
    }
    y = Math.min(y, s.look.thickness * 8);
    s.restY.set(id, y);
    const fromY = mesh.position.y;
    this.tweens.add(performance.now(), 0, 160, easeOutCubic, (k) => {
      mesh.position.y = fromY + (y - fromY) * k;
    });
  }

  probe(): EngineProbe {
    const s = this.session;
    const toScreen = (x: number, y: number, z: number): { x: number; y: number } => {
      const v = new Vector3(x, y, z).project(this.stage.camera);
      const rect = this.stage.renderer.domElement.getBoundingClientRect();
      return { x: rect.left + ((v.x + 1) / 2) * rect.width, y: rect.top + ((1 - v.y) / 2) * rect.height };
    };
    return {
      snapshot: this.snapshot,
      unplaced: s ? s.puzzle.pieces.filter((p) => !p.placed).map((p) => p.id) : [],
      pieceScreen: (id) => {
        const m = s?.meshes[id];
        return m ? toScreen(m.position.x, m.position.y + (s?.look.thickness ?? 0), m.position.z) : undefined;
      },
      homeScreen: (id) => {
        const p = s?.puzzle.pieces[id];
        return p ? toScreen(p.home.x, s?.look.thickness ?? 0, p.home.z) : undefined;
      },
      turns: (id) => s?.puzzle.pieces[id]?.turns ?? 0,
    };
  }

  dispose(): void {
    this.generation++;
    this.teardown();
    this.host.removeEventListener("pointerdown", this.onDown, { capture: true });
    this.host.removeEventListener("pointermove", this.onHover);
    window.removeEventListener("pointermove", this.onMove);
    window.removeEventListener("pointerup", this.onUp);
    window.removeEventListener("pointercancel", this.onUp);
    this.host.removeEventListener("contextmenu", this.onContext);
    this.stage.dispose();
  }
}

export type ScreenPoint = { readonly x: number; readonly y: number };

export type EngineProbe = {
  readonly snapshot: Snapshot;
  readonly unplaced: readonly number[];
  readonly pieceScreen: (id: number) => ScreenPoint | undefined;
  readonly homeScreen: (id: number) => ScreenPoint | undefined;
  readonly turns: (id: number) => number;
};
