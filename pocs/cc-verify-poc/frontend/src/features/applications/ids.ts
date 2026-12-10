export const BAD_ID = "Application id must be a positive whole number";

export function parseApplicationId(raw: string): number {
  if (!/^[1-9]\d{0,15}$/.test(raw)) throw new Error(BAD_ID);
  const id = Number(raw);
  if (!Number.isSafeInteger(id)) throw new Error(BAD_ID);
  return id;
}
