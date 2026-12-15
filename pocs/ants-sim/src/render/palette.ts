import { Color } from "three";
import { Cell } from "../sim/grid";
import type { FoodKind } from "../sim/species";
import type { Biome } from "../sim/vegetation";

export const SOIL_COLORS: Readonly<Record<number, Color>> = {
  [Cell.Topsoil]: new Color(0x4a3222),
  [Cell.Loam]: new Color(0x6b4a30),
  [Cell.Clay]: new Color(0xa0603a),
  [Cell.Sand]: new Color(0xd9bd84),
  [Cell.Gravel]: new Color(0x8c8780),
  [Cell.Bedrock]: new Color(0x4b4d52),
  [Cell.Mound]: new Color(0x7a5636),
};

export const GROUND_COLORS: Readonly<Record<Biome, Color>> = {
  meadow: new Color(0x5e9c3a),
  forest: new Color(0x3f6d2c),
  desert: new Color(0xdcc086),
  jungle: new Color(0x2f7f34),
};

export const FOOD_COLORS: Readonly<Record<FoodKind, Color>> = {
  sugar: new Color(0xffffff),
  apple: new Color(0xd1322a),
  seeds: new Color(0xc8a26a),
  cricket: new Color(0x5a3a20),
  leaf: new Color(0x45a63c),
  berries: new Color(0x6a2fa0),
};

export const SNOW = new Color(0xf4f8ff);
