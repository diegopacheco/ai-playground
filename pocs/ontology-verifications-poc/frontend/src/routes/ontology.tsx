import { createFileRoute } from "@tanstack/react-router";
import { OntologyPage } from "../features/ontology/OntologyPage";

export const Route = createFileRoute("/ontology")({ component: OntologyPage });
