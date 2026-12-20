type Tone = "ok" | "bad" | "wait" | "info";
type PillProps = { readonly tone: Tone; readonly text: string };

export function Pill({ tone, text }: PillProps) {
  return <span className={`pill pill-${tone}`}>{text}</span>;
}
