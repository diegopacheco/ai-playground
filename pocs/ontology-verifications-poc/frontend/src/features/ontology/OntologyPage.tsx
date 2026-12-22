import { useState } from "react";
import type { Ontology, Rule } from "../../api/types";
import { LoadError, Skeleton } from "../../components/Feedback";
import { ClassGraph } from "./ClassGraph";
import { rulesFor } from "./hierarchy";
import { useOntology } from "./hooks";

export function OntologyPage() {
  const ontology = useOntology();
  if (ontology.isPending) return <Skeleton label="Loading the ontology" lines={10} />;
  if (ontology.error) return <LoadError error={ontology.error} retry={ontology.refetch} />;
  return <OntologyView ontology={ontology.data} />;
}

export function OntologyView({ ontology }: { readonly ontology: Ontology }) {
  const [selected, setSelected] = useState("shop:RefundAction");
  return (
    <>
      <section className="panel">
        <h2>Where the words come from</h2>
        <ul className="sources">
          {ontology.sources.map((source) => (
            <li key={source.prefix} className={source.prefix}>
              <strong>{source.name}</strong>
              <span>{source.terms} terms used</span>
              {source.prefix === "shop" ? (
                <span>Defined in this project</span>
              ) : (
                <a href={source.url} rel="noreferrer" target="_blank">
                  Open {source.name}
                </a>
              )}
            </li>
          ))}
        </ul>
      </section>
      <section className="panel">
        <h2>Classes</h2>
        <p className="hint">
          Parents are on the left. A dashed box is a class nobody states: OWL infers it. Pick a class to see its rules.
        </p>
        <ClassGraph classes={ontology.classes} selected={selected} onSelect={setSelected} />
        <ClassDetails ontology={ontology} id={selected} />
      </section>
      <section className="panel">
        <h2>Order lifecycle</h2>
        <Lifecycle transitions={ontology.transitions} />
      </section>
      <section className="panel">
        <h2>All {ontology.rules.length} rules</h2>
        <RuleList rules={ontology.rules} />
      </section>
      <section className="panel">
        <h2>Properties</h2>
        <ul className="properties">
          {ontology.properties.map((property) => (
            <li key={property.id}>
              <code className={property.vocabulary}>{property.id}</code>
              <span>{property.comment}</span>
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}

function ClassDetails({ ontology, id }: { readonly ontology: Ontology; readonly id: string }) {
  const item = ontology.classes.find((entry) => entry.id === id);
  if (!item) return null;
  const rules = rulesFor(ontology.classes, ontology.rules, id);
  return (
    <div className="details" aria-live="polite">
      <h3>
        {item.label} <code className={item.vocabulary}>{item.id}</code>
      </h3>
      <p>{item.comment}</p>
      <h4>{rules.length === 0 ? "No rule targets this class" : `Rules that apply, own and inherited: ${rules.length}`}</h4>
      <RuleList rules={rules} />
    </div>
  );
}

function RuleList({ rules }: { readonly rules: readonly Rule[] }) {
  return (
    <ul className="rule-list">
      {rules.map((rule) => (
        <li key={rule.id}>
          <details>
            <summary>
              <strong>{rule.name}</strong> <code>{rule.target}</code>
            </summary>
            <p>{rule.message}</p>
            <pre>{rule.source}</pre>
          </details>
        </li>
      ))}
    </ul>
  );
}

function Lifecycle({ transitions }: { readonly transitions: Ontology["transitions"] }) {
  const sources = [...new Set(transitions.map((item) => item.source))];
  return (
    <ul className="lifecycle">
      {sources.map((source) => (
        <li key={source}>
          <code className="schema">{source}</code>
          <span>can become</span>
          {transitions
            .filter((item) => item.source === source)
            .map((item) => (
              <code key={item.target} className="schema">
                {item.target}
              </code>
            ))}
        </li>
      ))}
    </ul>
  );
}
