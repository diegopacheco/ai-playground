import { createRootRoute, type ErrorComponentProps, Outlet, useParams } from "@tanstack/react-router";
import { ToastProvider } from "../components/toast.tsx";
import { Sidebar } from "../features/notes/components/sidebar.tsx";

export const Route = createRootRoute({ component: Layout, errorComponent: ErrorPage });

function Layout() {
  const { noteId } = useParams({ strict: false });
  return (
    <ToastProvider>
      <div className={noteId ? "layout layout-note" : "layout"}>
        <Sidebar />
        <main>
          <Outlet />
        </main>
      </div>
    </ToastProvider>
  );
}

function ErrorPage({ error }: ErrorComponentProps) {
  return (
    <div className="welcome">
      <h1>The app stopped</h1>
      <p>{error instanceof Error ? error.message : String(error)}</p>
      <a href="/">Reload the app</a>
    </div>
  );
}
