import { Glob } from "bun";
import { GENERATED, scan, type Violation } from "./correct-rules";

const root = new URL("..", import.meta.url).pathname;
const generated: readonly string[] = GENERATED;
const violations: Violation[] = [];
let files = 0;
for await (const file of new Glob("src/**/*.{ts,tsx}").scan({ cwd: root })) {
  if (generated.includes(file)) continue;
  files++;
  violations.push(...scan(file, await Bun.file(root + file).text()));
}
for (const v of violations) process.stderr.write(`${v.file}:${v.line} [${v.ruleId}] ${v.fix}\n`);
process.stdout.write(`correct lint: ${files} files, ${violations.length} violations\n`);
if (files === 0) {
  process.stderr.write("correct lint scanned 0 files, the glob is wrong\n");
  process.exit(1);
}
process.exit(violations.length === 0 ? 0 : 1);
