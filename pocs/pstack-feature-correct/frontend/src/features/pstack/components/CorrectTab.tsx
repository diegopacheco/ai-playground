import type { Doc } from "../markdown";
import { firstTable, section } from "../markdown";
import { Blocks } from "./Blocks";
import { Inline } from "./Inline";

const LEVELS = ["architecture", "types", "lint", "test", "docs"] as const;

function levelClass(level: string): string {
  const found = LEVELS.find((l) => level.toLowerCase().startsWith(l));
  return `badge level-${found ?? "docs"}`;
}

export function CorrectTab({ doc }: { readonly doc: Doc | undefined }) {
  if (!doc) return <p className="empty">No correct run recorded for this feature yet.</p>;
  const table = firstTable(section(doc, "Mistake classes"));
  const rest = doc.sections.filter((s) => s.title !== "Mistake classes");
  const header = table?.header ?? [];
  const col = (name: string) => header.findIndex((h) => h.toLowerCase() === name);
  return (
    <div className="stack">
      <p className="intro">{doc.summary}</p>
      <div className="cards">
        {(table?.rows ?? []).map((row) => (
          <article key={row[0]} className="card" aria-label={`Mistake class ${row[col("id")] ?? ""}`}>
            <header>
              <span className="mono">{row[col("id")]}</span>
              <span className={levelClass(row[col("level")] ?? "")}>{row[col("level")]}</span>
            </header>
            <h3>
              <Inline text={row[col("mistake class")] ?? ""} />
            </h3>
            <dl>
              <dt>Evidence</dt>
              <dd>
                <Inline text={row[col("evidence")] ?? ""} />
              </dd>
              <dt>Artifact</dt>
              <dd>
                <Inline text={row[col("artifact")] ?? ""} />
              </dd>
              <dt>Proof it fails on the past mistake</dt>
              <dd>
                <Inline text={row[col("proof")] ?? ""} />
              </dd>
            </dl>
          </article>
        ))}
      </div>
      {rest.map((s) => (
        <div key={s.title} className="panel">
          <h3>{s.title}</h3>
          <Blocks blocks={s.blocks} />
        </div>
      ))}
    </div>
  );
}
