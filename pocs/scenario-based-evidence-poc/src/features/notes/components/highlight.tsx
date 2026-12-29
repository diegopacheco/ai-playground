import { findRanges } from "../search.ts";

type HighlightProps = { readonly text: string; readonly query: string };

export function Highlight({ text, query }: HighlightProps) {
  const ranges = findRanges(text, query);
  return (
    <>
      {ranges.map(({ start, end }, index) => (
        <span key={start}>
          {text.slice(ranges[index - 1]?.end ?? 0, start)}
          <mark>{text.slice(start, end)}</mark>
        </span>
      ))}
      {text.slice(ranges.at(-1)?.end ?? 0)}
    </>
  );
}
