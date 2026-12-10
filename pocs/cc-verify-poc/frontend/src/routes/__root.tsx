import { type ErrorComponentProps, Link, Outlet, createRootRoute } from "@tanstack/react-router";

function Layout() {
  return (
    <div className="app">
      <nav className="nav" aria-label="Main">
        <span className="brand">Loan app</span>
        <Link to="/apply" activeProps={{ className: "active" }}>
          Apply for a loan
        </Link>
        <Link to="/applications" activeProps={{ className: "active" }}>
          Review applications
        </Link>
        <Link to="/policy" activeProps={{ className: "active" }}>
          Policy and terms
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
