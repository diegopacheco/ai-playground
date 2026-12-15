import type { ColonySnapshot } from "../sim/simulation";
import type { Task } from "../sim/types";
import { TASK_COLORS } from "./options";

const TASKS: readonly Task[] = ["forage", "return", "dig", "haul", "nurse"];

function Sparkline({ values, color }: { readonly values: readonly number[]; readonly color: string }) {
  if (values.length < 2) return <svg className="spark" viewBox="0 0 100 28" />;
  const max = Math.max(...values, 1);
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * 100},${27 - (v / max) * 25}`).join(" ");
  return (
    <svg className="spark" viewBox="0 0 100 28" preserveAspectRatio="none">
      <polyline points={pts} fill="none" stroke={color} strokeWidth="2" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function ColonyCard({ c, onFocus }: { readonly c: ColonySnapshot; readonly onFocus: () => void }) {
  const total = Math.max(1, c.workers);
  return (
    <button type="button" className="colony" onClick={onFocus} title="Fly the camera to this nest">
      <div className="colony-head">
        <span className="swatch" style={{ background: c.color }} />
        <strong>{c.name}</strong>
        <span className={c.queenAlive ? "queen" : "queen dead"}>{c.queenAlive ? "queen alive" : "queen lost"}</span>
      </div>
      <div className="nums">
        <span><b>{c.workers}</b> workers</span>
        <span><b>{c.brood}</b> brood</span>
        <span><b>{c.food.toFixed(0)}</b> food</span>
        <span><b>{c.excavated}</b> dug</span>
      </div>
      <div className="taskbar">
        {TASKS.map((t) => (
          <span key={t} style={{ width: `${(c.tasks[t] / total) * 100}%`, background: TASK_COLORS[t] }} title={`${t}: ${c.tasks[t]}`} />
        ))}
      </div>
      <Sparkline values={c.history} color={c.color === "#1e140e" || c.color === "#2b2b30" ? "#c9c3b8" : c.color} />
      <div className="deaths">
        eaten {c.stats.eaten} · killed {c.stats.killed} · drowned {c.stats.drowned} · starved {c.stats.starved} · old age {c.stats.aged}
      </div>
    </button>
  );
}

type StatsPanelProps = { readonly colonies: readonly ColonySnapshot[]; readonly onFocus: (id: number) => void };

export function StatsPanel({ colonies, onFocus }: StatsPanelProps) {
  return (
    <aside className="stats panel">
      <div className="legend">
        {TASKS.map((t) => (
          <span key={t}><i style={{ background: TASK_COLORS[t] }} />{t}</span>
        ))}
      </div>
      {colonies.map((c) => (
        <ColonyCard key={c.id} c={c} onFocus={() => onFocus(c.id)} />
      ))}
    </aside>
  );
}
