import { createFileRoute } from "@tanstack/react-router";

export const Route = createFileRoute("/")({ component: Welcome });

function Welcome() {
  return (
    <div className="welcome">
      <h1>Pick a note or start a new one</h1>
      <p>Notes and images stay in this browser. Use Export all to keep a copy.</p>
    </div>
  );
}
