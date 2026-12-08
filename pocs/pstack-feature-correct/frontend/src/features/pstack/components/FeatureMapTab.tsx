import type { Doc } from "../markdown";
import { listItems, section } from "../markdown";
import { Blocks } from "./Blocks";
import { Inline } from "./Inline";

export function FeatureMapTab({ doc }: { readonly doc: Doc | undefined }) {
  if (!doc) return <p className="empty">This feature has no feature map. It is cross-cutting, so it only has correct artifacts.</p>;
  const subFeatures = listItems(section(doc, "Sub-features"));
  const rest = doc.sections.filter((s) => s.title !== "Sub-features");
  return (
    <div className="stack">
      <p className="intro">{doc.summary}</p>
      <div className="panel">
        <h3>Sub-features ({subFeatures.length})</h3>
        <ul className="chips">
          {subFeatures.map((item) => (
            <li key={item} className="chip">
              <Inline text={item} />
            </li>
          ))}
        </ul>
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
