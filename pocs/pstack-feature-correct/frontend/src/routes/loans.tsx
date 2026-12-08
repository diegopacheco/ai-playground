import { createFileRoute } from "@tanstack/react-router";
import { LoansPage } from "../features/loans/components/LoansPage";

export const Route = createFileRoute("/loans")({ component: LoansPage });
