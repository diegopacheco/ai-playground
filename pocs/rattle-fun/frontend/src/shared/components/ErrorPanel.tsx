import type { ErrorComponentProps } from "@tanstack/react-router";

type ErrorPanelProps = { readonly error: unknown };

export function ErrorPanel({ error }: ErrorPanelProps) {
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div className="error-panel" role="alert">
      <strong>Something failed</strong>
      <p>{message}</p>
    </div>
  );
}

export function RouteError({ error }: ErrorComponentProps) {
  return <ErrorPanel error={error} />;
}
