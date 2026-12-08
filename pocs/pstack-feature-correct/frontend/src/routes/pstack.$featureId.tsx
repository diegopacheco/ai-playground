import { createFileRoute } from "@tanstack/react-router";
import { FeatureDetail } from "../features/pstack/components/FeatureDetail";

function FeatureRoute() {
  const { featureId } = Route.useParams();
  return <FeatureDetail key={featureId} featureId={featureId} />;
}

export const Route = createFileRoute("/pstack/$featureId")({ component: FeatureRoute });
