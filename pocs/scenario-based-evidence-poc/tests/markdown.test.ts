import { describe, expect, test } from "bun:test";
import { renderMarkdown } from "../src/features/notes/markdown.ts";
import { anImage } from "./builders.ts";

describe("markdown", () => {
  test("html typed in a note is shown as text so a note can never run a script", () => {
    expect(renderMarkdown('<img src=x onerror="alert(1)">', [])).toBe("<p>&lt;img src=x onerror=&quot;alert(1)&quot;&gt;</p>");
  });

  test("a javascript link keeps its text and loses its target", () => {
    expect(renderMarkdown("[click](javascript:alert)", [])).toBe("<p>click</p>");
  });

  test("a stored image is shown from the note itself so it works offline", () => {
    expect(renderMarkdown("![lake](image:i1)", [anImage()])).toBe('<p><img src="data:image/png;base64,AAAA" alt="lake"></p>');
  });

  test("markdown inside a code fence stays as typed", () => {
    expect(renderMarkdown("```\n# not a title\n```\nafter", [])).toBe("<pre><code># not a title</code></pre>\n<p>after</p>");
  });

  test("task lists show which items are done", () => {
    expect(renderMarkdown("- [x] milk\n- [ ] eggs", [])).toBe('<ul><li class="task"><input type="checkbox" disabled checked> milk</li><li class="task"><input type="checkbox" disabled> eggs</li></ul>');
  });

  test("bold and italic nest", () => {
    expect(renderMarkdown("**very *big* deal**", [])).toBe("<p><strong>very <em>big</em> deal</strong></p>");
  });

  test("math keeps its asterisks because they have spaces around them", () => {
    expect(renderMarkdown("2 * 3 * 4 = 24", [])).toBe("<p>2 * 3 * 4 = 24</p>");
  });

  test("an address with parentheses is kept whole so encyclopedia links open the right page", () => {
    expect(renderMarkdown("[rust](https://a.org/Rust_(fungus))", [])).toBe('<p><a href="https://a.org/Rust_(fungus)" target="_blank" rel="noreferrer">rust</a></p>');
  });

  test("a numbered list goes on after a paragraph so recipe steps keep their numbers", () => {
    expect(renderMarkdown("1. mix\n\nwait\n\n2. bake", [])).toBe('<ol><li>mix</li></ol>\n<p>wait</p>\n<ol start="2"><li>bake</li></ol>');
  });

  test("a list inside a list keeps its level and the outer list goes on after it", () => {
    expect(renderMarkdown("- fruit\n  1. apple\n  2. pear\n- bread", [])).toBe("<ul><li>fruit<ol><li>apple</li><li>pear</li></ol></li><li>bread</li></ul>");
  });
});
