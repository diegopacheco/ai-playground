import { createFileRoute } from "@tanstack/react-router";
import { MembersPage } from "../features/members/components/MembersPage";

export const Route = createFileRoute("/members")({ component: MembersPage });
