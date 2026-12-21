import type { Snapshot } from "../game/engine";
import { formatDuration } from "./useClock";

type ProgressDockProps = { readonly snapshot: Snapshot; readonly now: number; readonly onSolve: () => void; readonly onReshuffle: () => void };

export function ProgressDock({ snapshot, now, onSolve, onReshuffle }: ProgressDockProps) {
  const { placed, total, phase } = snapshot;
  const ratio = total === 0 ? 0 : placed / total;
  const elapsed = snapshot.startedAt === 0 ? 0 : (snapshot.finishedAt || now) - snapshot.startedAt;
  const solving = phase === "solving";
  return (
    <div className="dock" data-testid="dock">
      <div className="dock-progress">
        <div className="dock-row">
          <span className="dock-count" data-testid="progress-text">
            <strong>{placed.toLocaleString()}</strong> of {total.toLocaleString()} pieces in place
          </span>
          <span className="dock-meta">
            <span data-testid="progress-percent">{Math.floor(ratio * 100)}%</span>
            <span className="dot" />
            <span>{formatDuration(elapsed)}</span>
          </span>
        </div>
        <div className="bar" role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={placed} data-testid="progress-bar">
          <div className="bar-fill" style={{ width: `${ratio * 100}%` }} />
          <div className="bar-ticks" />
        </div>
      </div>
      <div className="dock-actions">
        <button type="button" className="ghost-button" onClick={onReshuffle} disabled={phase === "cutting" || solving}>
          Shuffle again
        </button>
        <button type="button" className="solve" onClick={onSolve} disabled={phase !== "playing"} data-testid="auto-solve">
          {solving ? "Solving…" : "Auto solve"}
        </button>
      </div>
    </div>
  );
}
