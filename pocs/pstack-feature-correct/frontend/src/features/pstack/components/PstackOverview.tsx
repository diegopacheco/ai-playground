import { Link } from "@tanstack/react-router";
import { Page } from "../../../shared/components/Page";
import { features, ruleTable } from "../docs";
import { firstTable, listItems, section } from "../markdown";
import { Blocks } from "./Blocks";

export function PstackOverview() {
  const rules = ruleTable ? section(ruleTable, "Rule table") : undefined;
  return (
    <Page title="pstack: feature map and correct" intro="This library app was built with 2 skills from pstack. The feature map says how to prove each feature works. Correct makes the mistakes agents repeat impossible.">
      <div className="explain">
        <div className="panel">
          <h3>pstack</h3>
          <p>A set of agent skills by poteto (cursor/plugins). The goal is less code with higher quality: each skill encodes an engineering habit an agent follows.</p>
        </div>
        <div className="panel">
          <h3>Feature map</h3>
          <p>From create-verification-skill. One file per user feature: sub-features, how a user reaches it, the exact commands that drive it, and the gotchas. The verify skill reads it cold.</p>
        </div>
        <div className="panel">
          <h3>Correct</h3>
          <p>Finds the mistake classes agents repeat and fixes each at the highest level: architecture, then types, then a lint that names the fix, then a test, docs last.</p>
        </div>
      </div>
      <h2>Features</h2>
      <div className="cards">
        {features.map((f) => (
          <Link key={f.id} to="/pstack/$featureId" params={{ featureId: f.id }} className="card link-card" aria-label={`Open ${f.id}`}>
            <header>
              <span className="mono">{f.id}</span>
            </header>
            <h3>{f.featureMap?.title ?? f.correct?.title ?? f.id}</h3>
            <p>{f.featureMap?.summary ?? f.correct?.summary}</p>
            <p className="counts">
              {listItems(f.featureMap ? section(f.featureMap, "Sub-features") : undefined).length} sub-features ·{" "}
              {firstTable(f.correct ? section(f.correct, "Mistake classes") : undefined)?.rows.length ?? 0} mistake classes ·{" "}
              {f.evidence ? "verified" : "not verified"}
            </p>
          </Link>
        ))}
      </div>
      <h2>Rule table (CLAUDE.md)</h2>
      {rules ? <Blocks blocks={rules.blocks} /> : <p className="empty">No rule table in CLAUDE.md yet.</p>}
    </Page>
  );
}
