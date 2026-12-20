export type VariantResult = {
  readonly id: string;
  readonly title: string;
  readonly bug: string;
  readonly find: string;
  readonly replace: string;
  readonly mustBreak: readonly string[];
  readonly refused: boolean;
  readonly broken: readonly string[];
  readonly expectedBroken: boolean;
  readonly firstError: string;
  readonly ms: number;
};
