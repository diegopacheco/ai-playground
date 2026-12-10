import { createFileRoute } from "@tanstack/react-router";
import { ApplicationDetailPage } from "../features/applications/components/ApplicationDetailPage";

export const Route = createFileRoute("/review/$applicationId")({ component: ReviewRoute });

function ReviewRoute() {
  const { applicationId } = Route.useParams();
  return <ApplicationDetailPage id={Number(applicationId)} />;
}
