import type { Snapshot } from "../game/engine";
import { formatDuration } from "./useClock";

type FinaleProps = { readonly snapshot: Snapshot; readonly onAgain: () => void; readonly onClose: () => void };

export function Finale({ snapshot, onAgain, onClose }: FinaleProps) {
  const time = formatDuration(snapshot.finishedAt - snapshot.startedAt);
  const auto = snapshot.total - snapshot.byHand;
  return (
    <div className="finale" role="dialog" aria-label="Puzzle solved" data-testid="finale">
      <p className="finale-kicker">Complete</p>
      <h2>Every piece is home.</h2>
      <dl>
        <div>
          <dt>Pieces</dt>
          <dd>{snapshot.total.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Time</dt>
          <dd>{time}</dd>
        </div>
        <div>
          <dt>By hand</dt>
          <dd>{snapshot.byHand.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Auto</dt>
          <dd>{auto.toLocaleString()}</dd>
        </div>
      </dl>
      <div className="finale-actions">
        <button type="button" className="ghost-button" onClick={onClose}>
          Admire it
        </button>
        <button type="button" className="solve" onClick={onAgain}>
          Shuffle and play again
        </button>
      </div>
    </div>
  );
}
