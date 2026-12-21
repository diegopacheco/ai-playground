import { BoxGeometry, type CanvasTexture, Group, Mesh, MeshBasicMaterial, MeshStandardMaterial, PlaneGeometry, type Texture } from "three";
import type { Board } from "../puzzle/board";

export type Tray = {
  readonly group: Group;
  readonly setGhost: (visible: boolean) => void;
  readonly dispose: () => void;
};

export function createTray(board: Board, picture: CanvasTexture, wood: Texture, thickness: number, ghostVisible: boolean): Tray {
  const group = new Group();
  const rail = Math.max(0.18, board.cell * 0.22);
  const height = thickness * 1.9 + 0.04;
  const base = new Mesh(new BoxGeometry(board.width + rail * 2, 0.06, board.height + rail * 2), new MeshStandardMaterial({ color: 0x1b1410, roughness: 0.8 }));
  base.position.y = -0.03;
  base.receiveShadow = true;
  group.add(base);

  const bed = new Mesh(new PlaneGeometry(board.width, board.height), new MeshStandardMaterial({ color: 0x2b211b, roughness: 0.95 }));
  bed.rotation.x = -Math.PI / 2;
  bed.position.y = 0.001;
  bed.receiveShadow = true;
  group.add(bed);

  const ghostMat = new MeshBasicMaterial({ map: picture, transparent: true, opacity: 0.2, depthWrite: false });
  const ghost = new Mesh(new PlaneGeometry(board.width, board.height), ghostMat);
  ghost.rotation.x = -Math.PI / 2;
  ghost.position.y = 0.003;
  ghost.visible = ghostVisible;
  group.add(ghost);

  const railMat = new MeshStandardMaterial({ map: wood, color: 0xc89b6d, roughness: 0.35 });
  const sides: readonly (readonly [number, number, number, number])[] = [
    [0, -(board.height / 2 + rail / 2), board.width + rail * 2, rail],
    [0, board.height / 2 + rail / 2, board.width + rail * 2, rail],
    [-(board.width / 2 + rail / 2), 0, rail, board.height],
    [board.width / 2 + rail / 2, 0, rail, board.height],
  ];
  for (const [x, z, w, d] of sides) {
    const m = new Mesh(new BoxGeometry(w, height, d), railMat);
    m.position.set(x, height / 2 - 0.06, z);
    m.castShadow = true;
    m.receiveShadow = true;
    group.add(m);
  }

  return {
    group,
    setGhost: (visible) => {
      ghost.visible = visible;
    },
    dispose: () => {
      group.traverse((o) => {
        if (o instanceof Mesh) o.geometry.dispose();
      });
      ghostMat.dispose();
      railMat.dispose();
    },
  };
}
