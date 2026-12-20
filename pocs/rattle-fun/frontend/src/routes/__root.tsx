import { Link, Outlet, createRootRoute } from "@tanstack/react-router";
import { RouteError } from "../shared/components/ErrorPanel";

const TABS = [
  { to: "/", label: "Ride the elevator" },
  { to: "/proofs", label: "Proofs" },
  { to: "/tests", label: "Bugs it catches" },
  { to: "/guarantees", label: "What is guaranteed" },
  { to: "/rattle", label: "Rattle code" },
] as const;

export const Route = createRootRoute({
  component: Layout,
  errorComponent: RouteError,
});

function Layout() {
  return (
    <div className="app">
      <header className="masthead">
        <img src="/logo.svg" alt="" width={44} height={44} />
        <div>
          <h1>Rattle Fun</h1>
          <p>An elevator controller whose safety and progress are proved by Anthropic's Rattle and its checker, AnTT.</p>
        </div>
      </header>
      <nav className="tabs">
        {TABS.map((t) => (
          <Link key={t.to} to={t.to} activeOptions={{ exact: true }} activeProps={{ className: "tab active" }} inactiveProps={{ className: "tab" }}>
            {t.label}
          </Link>
        ))}
      </nav>
      <main>
        <Outlet />
      </main>
    </div>
  );
}
