import { createRootRoute, Link, Outlet } from "@tanstack/react-router";
import { LoadError } from "../components/Feedback";

const TABS = [
  { to: "/", label: "Check an action" },
  { to: "/ontology", label: "Ontology" },
  { to: "/scenarios", label: "Scenarios" },
  { to: "/lint", label: "Lint" },
] as const;

export const Route = createRootRoute({
  component: Layout,
  errorComponent: ({ error, reset }) => (
    <LoadError error={error instanceof Error ? error : new Error(String(error))} retry={reset} />
  ),
});

function Layout() {
  return (
    <>
      <header className="top">
        <img src="/logo.svg" alt="" width={36} height={36} />
        <h1>Ontology Gate</h1>
        <nav aria-label="Main">
          {TABS.map((tab) => (
            <Link key={tab.to} to={tab.to}>
              {tab.label}
            </Link>
          ))}
        </nav>
      </header>
      <main>
        <Outlet />
      </main>
      <footer>
        Built after reading{" "}
        <a href="https://mdflow.cz/blog/why-agentic-systems-need-ontologies" rel="noreferrer" target="_blank">
          Why Agentic Systems Need Ontologies
        </a>
      </footer>
    </>
  );
}
