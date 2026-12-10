import { createFileRoute } from "@tanstack/react-router";
import { VersionsPage } from "../features/versions/components/VersionsPage";

export const Route = createFileRoute("/policy")({ component: VersionsPage });
