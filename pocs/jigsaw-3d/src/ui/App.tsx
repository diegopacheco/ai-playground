import { useCallback, useEffect, useState } from "react";
import { config } from "../config";
import { loadPictureFile, loadPictureUrl, PictureError, type Picture } from "../image/picture";
import { logger } from "../logger";
import { countLabel, type PieceCount } from "../puzzle/counts";
import { Finale } from "./Finale";
import { PicturePicker } from "./PicturePicker";
import { PiecePicker } from "./PiecePicker";
import { ProgressDock } from "./ProgressDock";
import { Switch } from "./Switch";
import { useClock } from "./useClock";
import { useEngine } from "./useEngine";

type Settings = { readonly count: PieceCount; readonly rotation: boolean; readonly ghost: boolean; readonly muted: boolean };

export function App() {
  const { hostRef, engine, snapshot } = useEngine();
  const [picture, setPicture] = useState<Picture | undefined>(undefined);
  const [settings, setSettings] = useState<Settings>({ count: config.defaultCount, rotation: false, ghost: true, muted: false });
  const [error, setError] = useState("");
  const [dropping, setDropping] = useState(false);
  const [finaleClosed, setFinaleClosed] = useState(false);
  const now = useClock(snapshot.phase === "playing" || snapshot.phase === "solving");

  const cut = useCallback(
    (next: Picture, s: Settings) => {
      if (!engine) return;
      setFinaleClosed(false);
      setError("");
      engine.start({ picture: next, count: s.count, rotation: s.rotation, ghost: s.ghost }).catch((e: unknown) => {
        const message = e instanceof Error ? e.message : String(e);
        logger.error("cut failed", { message });
        setError(message);
      });
    },
    [engine],
  );

  const openPicture = useCallback(
    (load: Promise<Picture>) => {
      load.then(
        (p) => {
          setPicture(p);
          cut(p, settings);
        },
        (e: unknown) => setError(e instanceof PictureError ? e.message : "That picture could not be opened"),
      );
    },
    [cut, settings],
  );

  useEffect(() => {
    const first = config.samples[0];
    if (engine && first) openPicture(loadPictureUrl(first.url, first.title));
  }, [engine]);

  useEffect(() => {
    const over = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes("Files")) return;
      e.preventDefault();
      setDropping(true);
    };
    const leave = (e: DragEvent) => {
      if (e.relatedTarget === null) setDropping(false);
    };
    const drop = (e: DragEvent) => {
      e.preventDefault();
      setDropping(false);
      const file = e.dataTransfer?.files[0];
      if (file) openPicture(loadPictureFile(file));
    };
    window.addEventListener("dragover", over);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", over);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("drop", drop);
    };
  }, [openPicture]);

  const change = (patch: Partial<Settings>, recut: boolean) => {
    const next = { ...settings, ...patch };
    setSettings(next);
    if (patch.ghost !== undefined) engine?.setGhost(patch.ghost);
    if (patch.muted !== undefined) engine?.setMuted(patch.muted);
    if (recut && picture) cut(picture, next);
  };

  const busy = snapshot.phase === "cutting" || snapshot.phase === "solving";
  const showFinale = snapshot.phase === "solved" && !finaleClosed;

  return (
    <div className="app">
      <div className="viewport" ref={hostRef} data-testid="viewport" />
      <div className="vignette" aria-hidden="true" />

      <header className="brand">
        <img src="/logo.svg" alt="" className="brand-logo" />
        <div>
          <h1>Jigsaw</h1>
          <p>any picture, cut into a 3D puzzle</p>
        </div>
      </header>

      <aside className="panel">
        <section>
          <h3>Picture</h3>
          <PicturePicker current={snapshot.pictureName} disabled={busy} onFile={(f) => openPicture(loadPictureFile(f))} onSample={(url, title) => openPicture(loadPictureUrl(url, title))} />
        </section>
        <section>
          <h3>Pieces</h3>
          <PiecePicker value={settings.count} disabled={busy} onPick={(count) => change({ count }, true)} />
          {snapshot.total > 0 && snapshot.total !== settings.count && (
            <p className="note">
              Cut as {snapshot.cols} × {snapshot.rows} = {snapshot.total} to keep the pieces square on this picture.
            </p>
          )}
        </section>
        <section className="toggles">
          <Switch testId="toggle-fourfold" label="Fourfold turns" hint="Pieces arrive turned four ways. Click one to turn it." checked={settings.rotation} onChange={(rotation) => change({ rotation }, true)} />
          <Switch testId="toggle-ghost" label="Ghost image" hint="A faint guide printed on the board." checked={settings.ghost} onChange={(ghost) => change({ ghost }, false)} />
          <Switch testId="toggle-sound" label="Sound" hint="A soft click on every fit." checked={!settings.muted} onChange={(on) => change({ muted: !on }, false)} />
        </section>
      </aside>

      <ProgressDock snapshot={snapshot} now={now} onSolve={() => engine?.autoSolve()} onReshuffle={() => picture && cut(picture, settings)} />

      <p className="help">
        Drag a piece onto its spot · Right drag to orbit · Scroll to zoom{snapshot.rotation ? " · Click a piece to turn it" : ""}
      </p>

      {snapshot.phase === "cutting" && (
        <div className="cutting" data-testid="cutting">
          <span>Cutting {countLabel(settings.count)} pieces</span>
          <div className="cutting-bar">
            <div style={{ width: `${snapshot.cut * 100}%` }} />
          </div>
        </div>
      )}

      {error && (
        <div className="toast" role="alert" onClick={() => setError("")}>
          {error}
        </div>
      )}

      {dropping && (
        <div className="drop-veil">
          <p>Drop to cut a new puzzle</p>
        </div>
      )}

      {showFinale && <Finale snapshot={snapshot} onAgain={() => picture && cut(picture, settings)} onClose={() => setFinaleClosed(true)} />}
    </div>
  );
}
