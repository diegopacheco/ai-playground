import { num, object, text } from "../../shared/parse";

export type Member = { readonly id: number; readonly name: string; readonly email: string };
export type NewMember = { readonly name: string; readonly email: string };

export function parseMember(raw: unknown): Member {
  const o = object(raw);
  return { id: num(o, "id"), name: text(o, "name"), email: text(o, "email") };
}
