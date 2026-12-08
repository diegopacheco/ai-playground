import { useForm } from "@tanstack/react-form";
import { columnHelper, DataTable } from "../../../shared/components/DataTable";
import { ErrorNote } from "../../../shared/components/ErrorNote";
import { Page } from "../../../shared/components/Page";
import { TextField } from "../../../shared/components/TextField";
import { useJoinMember, useMembers } from "../hooks";
import type { Member } from "../types";

const col = columnHelper<Member>();
const columns = col.columns([
  col.accessor("id", { header: "ID" }),
  col.accessor("name", { header: "Name" }),
  col.accessor("email", { header: "Email" }),
]);

export function MembersPage() {
  const members = useMembers();
  const join = useJoinMember();
  const form = useForm({
    defaultValues: { name: "", email: "" },
    onSubmit: ({ value, formApi }) => join.mutate(value, { onSuccess: () => formApi.reset() }),
  });
  return (
    <Page title="Members" intro="Register a member. One email belongs to one member, case does not matter.">
      <form
        className="form"
        aria-label="Register a member"
        onSubmit={(e) => {
          e.preventDefault();
          void form.handleSubmit();
        }}
      >
        <form.Field name="name" children={(f) => <TextField label="Name" value={f.state.value} onChange={f.handleChange} onBlur={f.handleBlur} />} />
        <form.Field name="email" children={(f) => <TextField label="Email" placeholder="ana@library.test" value={f.state.value} onChange={f.handleChange} onBlur={f.handleBlur} />} />
        <button type="submit" disabled={join.isPending}>
          Register member
        </button>
      </form>
      <ErrorNote error={join.error} />
      <DataTable label="Members" rows={members.data} columns={columns} loading={members.isPending} empty="No members yet" />
    </Page>
  );
}
