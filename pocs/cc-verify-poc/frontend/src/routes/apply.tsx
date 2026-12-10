import { createFileRoute } from "@tanstack/react-router";
import { ApplyPage } from "../features/applications/components/ApplyPage";

export const Route = createFileRoute("/apply")({ component: ApplyPage });
