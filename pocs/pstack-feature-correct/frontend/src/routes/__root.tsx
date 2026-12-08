import { type ErrorComponentProps, Link, Outlet, createRootRoute } from "@tanstack/react-router";
import { features } from "../features/pstack/docs";

function Layout() {
  return (
    <div className="app">
      <nav className="nav" aria-label="Main">
        <span className="brand">pstack library</span>
        <Link to="/pstack" activeOptions={{ exact: true }} activeProps={{ className: "active" }}>
          pstack overview
        </Link>
        {features.map((f) => (
          <Link key={f.id} to="/pstack/$featureId" params={{ featureId: f.id }} activeProps={{ className: "active" }} className="sub">
            {f.id}
          </Link>
        ))}
        <span className="nav-group">Library app</span>
        <Link to="/books" activeProps={{ className: "active" }}>
          Books
        </Link>
        <Link to="/members" activeProps={{ className: "active" }}>
          Members
        </Link>
        <Link to="/loans" activeProps={{ className: "active" }}>
          Loans
        </Link>
      </nav>
      <main>
        <Outlet />
      </main>
    </div>
  );
}

function RouteError({ error }: ErrorComponentProps) {
  return (
    <p className="error" role="alert">
      {error instanceof Error ? error.message : String(error)}
    </p>
  );
}

export const Route = createRootRoute({ component: Layout, errorComponent: RouteError });
