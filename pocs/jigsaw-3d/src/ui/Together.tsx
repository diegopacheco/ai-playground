import { useRef, useState } from "react";
import { playerColor } from "../config";
import type { Player } from "../net/party";
import { roomLink } from "../net/room";

type TogetherProps = {
  readonly room: string;
  readonly connected: boolean;
  readonly name: string;
  readonly seat: number;
  readonly players: readonly Player[];
  readonly savedRoom: string;
  readonly onShare: () => void;
  readonly onRename: () => void;
  readonly onLeave: () => void;
};

const LOCAL_HOSTS = ["localhost", "127.0.0.1"];

export function Together({ room, connected, name, seat, players, savedRoom, onShare, onRename, onLeave }: TogetherProps) {
  const field = useRef<HTMLInputElement | null>(null);
  const [copied, setCopied] = useState(false);

  if (!room) {
    return (
      <>
        <button type="button" className="upload" onClick={onShare} data-testid="share">
          <span className="upload-title">Play together</span>
          <span className="upload-hint">get a link, everyone who opens it joins</span>
        </button>
        {savedRoom && (
          <a className="text-button" href={roomLink(savedRoom)} data-testid="saved-table">
            Back to the table you shared
          </a>
        )}
      </>
    );
  }

  const link = roomLink(room);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(link);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      field.current?.select();
    }
  };

  return (
    <div className="together">
      <input ref={field} className="link-field" readOnly value={link} aria-label="Link to this table" onFocus={(e) => e.target.select()} data-testid="room-link" />
      <div className="together-actions">
        <button type="button" className="solve" onClick={copy} data-testid="copy-link">
          {copied ? "Copied" : "Copy link"}
        </button>
        {"share" in navigator && (
          <button type="button" className="ghost-button" onClick={() => navigator.share({ title: "Jigsaw 3D", text: "Solve this puzzle with me", url: link }).catch(() => undefined)}>
            Send
          </button>
        )}
      </div>
      {LOCAL_HOSTS.includes(window.location.hostname) && <p className="note">This link only opens on this computer. Put the app on a website to play with people elsewhere.</p>}
      <ul className="players" data-testid="players">
        <li>
          <span className="player-color" style={{ background: playerColor(seat) }} />
          <span className="player-name">{name} (you)</span>
          <button type="button" className="text-button" onClick={onRename}>
            Change
          </button>
        </li>
        {players.map((p) => (
          <li key={p.id}>
            <span className="player-color" style={{ background: playerColor(p.seat) }} />
            <span className="player-name">{p.name}</span>
          </li>
        ))}
      </ul>
      <p className="note" role="status">
        {!connected ? "Opening the table…" : players.length === 0 ? "Waiting for other players." : `${players.length + 1} players at the table.`}
      </p>
      <button type="button" className="text-button" onClick={onLeave} data-testid="leave">
        Leave the table
      </button>
    </div>
  );
}
