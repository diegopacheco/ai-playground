import { escapeHtml, renderMarkdown } from "./markdown.ts";
import { inlineImages, titleOf } from "./note.ts";
import type { Note } from "./types.ts";

export type ExportFile = { readonly name: string; readonly type: string; readonly content: string };

const HTML_STYLE =
  "body{font:17px/1.65 system-ui,sans-serif;max-width:720px;margin:48px auto;padding:0 20px;color:#17211c;overflow-wrap:anywhere}img{max-width:100%;border-radius:8px}pre{background:#eef2ee;padding:14px;border-radius:8px;overflow:auto}blockquote{margin:0;padding-left:16px;border-left:3px solid #1f5c46}.task{list-style:none;margin-left:-22px}.task>:is(ul,ol){padding-left:62px}";

export function fileName(title: string, extension: string): string {
  const safe = title.replace(/[\\/:*?"<>|\p{Cc}]+/gu, "-").replace(/^[\s.-]+|[\s.-]+$/g, "");
  return `${[...safe].slice(0, 80).join("") || "note"}.${extension}`;
}

export function exportMarkdown(note: Note): ExportFile {
  return { name: fileName(titleOf(note), "md"), type: "text/markdown", content: `# ${titleOf(note)}\n\n${inlineImages(note)}\n` };
}

export function exportHtml(note: Note): ExportFile {
  const title = escapeHtml(titleOf(note));
  const content = `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${title}</title><style>${HTML_STYLE}</style></head>
<body><h1>${title}</h1>
${renderMarkdown(note.body, note.images)}
</body>
</html>
`;
  return { name: fileName(titleOf(note), "html"), type: "text/html", content };
}
