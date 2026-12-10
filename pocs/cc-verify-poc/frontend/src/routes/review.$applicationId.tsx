import { type ErrorComponentProps, Link, createFileRoute } from "@tanstack/react-router";
import { ApplicationDetailPage } from "../features/applications/components/ApplicationDetailPage";
import { parseApplicationId } from "../features/applications/ids";

export const Route = createFileRoute("/review/$applicationId")({
  params: {
    parse: (raw) => ({ applicationId: parseApplicationId(raw.applicationId) }),
    stringify: (p) => ({ applicationId: String(p.applicationId) }),
  },
  component: ReviewRoute,
  errorComponent: BadId,
});

function ReviewRoute() {
  const { applicationId } = Route.useParams();
  return <ApplicationDetailPage id={applicationId} />;
}

function BadId({ error }: ErrorComponentProps) {
  return (
    <section className="page">
      <h1>Application not found</h1>
      <p className="error" role="alert">
        {error instanceof Error ? error.message : "This application cannot be shown"}
      </p>
      <Link to="/applications">Back to all applications</Link>
    </section>
  );
}
