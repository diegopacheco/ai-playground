import { useState } from "react";
import { cleanName, NAME_LENGTH } from "../net/messages";

type NameDialogProps = { readonly name: string; readonly invited: boolean; readonly onSave: (name: string) => void; readonly onCancel: () => void };

export function NameDialog({ name, invited, onSave, onCancel }: NameDialogProps) {
  const [text, setText] = useState(name);
  const clean = cleanName(text);
  return (
    <div className="veil">
      <form
        className="dialog"
        role="dialog"
        aria-label="Your name"
        data-testid="name-dialog"
        onSubmit={(e) => {
          e.preventDefault();
          if (clean) onSave(clean);
        }}
      >
        <h2>{invited ? "You are invited to a puzzle" : "Play together"}</h2>
        <label className="name-field">
          Your name, so the other players know who you are
          <input value={text} maxLength={NAME_LENGTH} autoFocus autoComplete="nickname" enterKeyHint="go" onChange={(e) => setText(e.target.value)} data-testid="name-input" />
        </label>
        <div className="dialog-actions">
          <button type="button" className="ghost-button" onClick={onCancel}>
            {invited ? "Play alone" : "Cancel"}
          </button>
          <button type="submit" className="solve" disabled={!clean} data-testid="name-save">
            {invited ? "Join the table" : "Save"}
          </button>
        </div>
      </form>
    </div>
  );
}
