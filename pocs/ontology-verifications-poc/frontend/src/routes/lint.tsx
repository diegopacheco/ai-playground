import { createFileRoute } from "@tanstack/react-router";
import { LintPage } from "../features/lint/LintPage";

export const Route = createFileRoute("/lint")({ component: LintPage });
