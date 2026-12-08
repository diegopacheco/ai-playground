import { useState } from "react";
import { Page } from "../../../shared/components/Page";
import { featureById } from "../docs";
import { CorrectTab } from "./CorrectTab";
import { EvidenceTab } from "./EvidenceTab";
import { FeatureMapTab } from "./FeatureMapTab";

const TABS = ["Feature map", "Correct", "Evidence"] as const;
type Tab = (typeof TABS)[number];

export function FeatureDetail({ featureId }: { readonly featureId: string }) {
  const feature = featureById(featureId);
  const [tab, setTab] = useState<Tab>(feature?.featureMap ? "Feature map" : "Correct");
  if (!feature) return <Page title="Unknown feature" intro={`There is no folder features/${featureId}.`}>{null}</Page>;
  return (
    <Page title={feature.featureMap?.title ?? feature.correct?.title ?? feature.id} intro={`features/${feature.id}/`}>
      <div role="tablist" className="tabs">
        {TABS.map((t) => (
          <button key={t} type="button" role="tab" aria-selected={tab === t} className={tab === t ? "tab active" : "tab"} onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
      </div>
      <div role="tabpanel">
        {tab === "Feature map" && <FeatureMapTab doc={feature.featureMap} />}
        {tab === "Correct" && <CorrectTab doc={feature.correct} />}
        {tab === "Evidence" && <EvidenceTab raw={feature.evidence} />}
      </div>
    </Page>
  );
}
