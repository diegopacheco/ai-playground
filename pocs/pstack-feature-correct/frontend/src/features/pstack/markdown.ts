export type Block =
  | { readonly kind: "heading"; readonly level: 1 | 2 | 3; readonly text: string }
  | { readonly kind: "paragraph"; readonly text: string }
  | { readonly kind: "list"; readonly ordered: boolean; readonly items: readonly string[] }
  | { readonly kind: "table"; readonly header: readonly string[]; readonly rows: readonly (readonly string[])[] }
  | { readonly kind: "code"; readonly text: string };

export type Section = { readonly title: string; readonly blocks: readonly Block[] };

export type Doc = { readonly title: string; readonly summary: string; readonly sections: readonly Section[] };

const HEADING = /^(#{1,3})\s+(.*)$/;
const BULLET = /^\s*[-*]\s+(.*)$/;
const NUMBERED = /^\s*\d+\.\s+(.*)$/;

function cells(line: string): string[] {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}

function isDivider(line: string): boolean {
  return /^\s*\|?\s*:?-{3,}/.test(line);
}

export function parseBlocks(markdown: string): Block[] {
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  const blocks: Block[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i] ?? "";
    const heading = HEADING.exec(line);
    if (line.trim() === "") {
      i++;
    } else if (line.startsWith("```")) {
      const body: string[] = [];
      i++;
      while (i < lines.length && !(lines[i] ?? "").startsWith("```")) body.push(lines[i++] ?? "");
      i++;
      blocks.push({ kind: "code", text: body.join("\n") });
    } else if (heading) {
      const level = (heading[1] ?? "#").length === 1 ? 1 : (heading[1] ?? "").length === 2 ? 2 : 3;
      blocks.push({ kind: "heading", level, text: heading[2] ?? "" });
      i++;
    } else if (line.trim().startsWith("|")) {
      const header = cells(line);
      const rows: string[][] = [];
      i++;
      if (isDivider(lines[i] ?? "")) i++;
      while (i < lines.length && (lines[i] ?? "").trim().startsWith("|")) rows.push(cells(lines[i++] ?? ""));
      blocks.push({ kind: "table", header, rows });
    } else if (BULLET.test(line) || NUMBERED.test(line)) {
      const ordered = NUMBERED.test(line);
      const pattern = ordered ? NUMBERED : BULLET;
      const items: string[] = [];
      while (i < lines.length && pattern.test(lines[i] ?? "")) items.push(pattern.exec(lines[i++] ?? "")?.[1] ?? "");
      blocks.push({ kind: "list", ordered, items });
    } else {
      const text: string[] = [];
      while (i < lines.length && (lines[i] ?? "").trim() !== "" && !HEADING.test(lines[i] ?? "") && !BULLET.test(lines[i] ?? "") && !(lines[i] ?? "").trim().startsWith("|")) {
        text.push((lines[i++] ?? "").trim());
      }
      blocks.push({ kind: "paragraph", text: text.join(" ") });
    }
  }
  return blocks;
}

export function parseDoc(markdown: string): Doc {
  const blocks = parseBlocks(markdown);
  let title = "";
  const intro: string[] = [];
  const sections: { title: string; blocks: Block[] }[] = [];
  for (const block of blocks) {
    if (block.kind === "heading" && block.level === 1) title = block.text;
    else if (block.kind === "heading" && block.level === 2) sections.push({ title: block.text, blocks: [] });
    else if (sections.length === 0 && block.kind === "paragraph") intro.push(block.text);
    else sections.at(-1)?.blocks.push(block);
  }
  return { title, summary: intro.join(" "), sections };
}

export function section(doc: Doc, title: string): Section | undefined {
  return doc.sections.find((s) => s.title.toLowerCase().startsWith(title.toLowerCase()));
}

export function firstTable(s: Section | undefined): Extract<Block, { kind: "table" }> | undefined {
  return s?.blocks.find((b): b is Extract<Block, { kind: "table" }> => b.kind === "table");
}

export function listItems(s: Section | undefined): readonly string[] {
  return s?.blocks.flatMap((b) => (b.kind === "list" ? b.items : [])) ?? [];
}
