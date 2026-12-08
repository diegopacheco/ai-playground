import { createFileRoute } from "@tanstack/react-router";
import { PstackOverview } from "../features/pstack/components/PstackOverview";

export const Route = createFileRoute("/pstack/")({ component: PstackOverview });
