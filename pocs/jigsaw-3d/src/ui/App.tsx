import { useCallback, useEffect, useState } from "react";
import { config, playerColor } from "../config";
import { loadPictureFile, loadSample, PictureError, type Picture } from "../image/picture";
import { logger } from "../logger";
import { countLabel, type PieceCount } from "../puzzle/counts";
import { CameraDialog } from "./CameraDialog";
import { Finale } from "./Finale";
import { NameDialog } from "./NameDialog";
import { PicturePicker } from "./PicturePicker";
import { PiecePicker } from "./PiecePicker";
import { ProgressDock } from "./ProgressDock";
import { Switch } from "./Switch";
import { Together } from "./Together";
import { useClock } from "./useClock";
import { useEngine } from "./useEngine";
import { isTall, useParty } from "./useParty";

type Cut = { readonly count: PieceCount; readonly rotation: boolean };
type Asking = "no" | "share" | "rename";

export function App() {
  const { hostRef, engine, snapshot } = useEngine();
  const [error, setError] = useState("");
  const { party, view, room, name, named, savedRoom, rename, share, leave } = useParty(engine, setError);
  const [ghost, setGhost] = useState(true);
  const [muted, setMuted] = useState(false);
  const [asking, setAsking] = useState<Asking>("no");
  const [camera, setCamera] = useState(false);
  const [options, setOptions] = useState(false);
  const [dropping, setDropping] = useState(false);
  const [finaleClosed, setFinaleClosed] = useState(false);
  const now = useClock(snapshot.phase === "playing" || snapshot.phase === "solving");

  const cut = useCallback(
    (next: Picture, s: Cut) => {
      if (!party) return;
      setError("");
      setOptions(false);
      party.play(next, s.count, s.rotation, isTall()).catch((e: unknown) => {
        const message = e instanceof Error ? e.message : String(e);
        logger.error("cut failed", { message });
        setError(message);
      });
    },
    [party],
  );

  const settings: Cut = { count: view.count ?? config.defaultCount, rotation: view.rotation };
  const { count, rotation } = settings;

  const openPicture = useCallback(
    (load: Promise<Picture>) => {
      load.then(
        (p) => cut(p, { count, rotation }),
        (e: unknown) => setError(e instanceof PictureError ? e.message : "That picture could not be opened"),
      );
    },
    [cut, count, rotation],
  );

  useEffect(() => {
    if (snapshot.phase === "cutting") setFinaleClosed(false);
  }, [snapshot.phase]);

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

  const recut = (patch: Partial<Cut>) => {
    if (view.picture) cut(view.picture, { ...settings, ...patch });
  };

  const invited = room !== "" && !named;

  useEffect(() => {
    engine?.setColors({ mine: view.connected ? playerColor(view.seat) : undefined, others: new Map(view.players.map((p) => [p.id, playerColor(p.seat)])) });
  }, [engine, view.connected, view.seat, view.players]);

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

      <button type="button" className="menu-button" aria-expanded={options} onClick={() => setOptions(!options)} data-testid="options">
        {options ? "Close" : view.players.length > 0 ? `Options · ${view.players.length + 1} players` : "Options"}
      </button>

      <aside className={options ? "panel panel-open" : "panel"}>
        <section>
          <h3>Picture</h3>
          <PicturePicker current={snapshot.pictureName} disabled={busy} onFile={(f) => openPicture(loadPictureFile(f))} onSample={(s) => openPicture(loadSample(s))} onCamera={() => setCamera(true)} />
        </section>
        <section>
          <h3>Together</h3>
          <Together
            room={room}
            connected={view.connected}
            name={name}
            seat={view.seat}
            players={view.players}
            savedRoom={savedRoom}
            onShare={() => setAsking("share")}
            onRename={() => setAsking("rename")}
            onLeave={leave}
          />
        </section>
        <section>
          <h3>Pieces</h3>
          <PiecePicker value={settings.count} disabled={busy} onPick={(n) => recut({ count: n })} />
          {snapshot.total > 0 && snapshot.total !== settings.count && (
            <p className="note">
              Cut as {snapshot.cols} × {snapshot.rows} = {snapshot.total} to keep the pieces square on this picture.
            </p>
          )}
        </section>
        <section className="toggles">
          <Switch testId="toggle-fourfold" label="Fourfold turns" hint="Pieces arrive turned four ways. Click one to turn it." checked={settings.rotation} onChange={(on) => recut({ rotation: on })} />
          <Switch testId="toggle-ghost" label="Ghost image" hint="A faint guide printed on the board." checked={ghost} onChange={(on) => {
              setGhost(on);
              engine?.setGhost(on);
            }} />
          <Switch testId="toggle-sound" label="Sound" hint="A soft click on every fit." checked={!muted} onChange={(on) => {
              setMuted(!on);
              engine?.setMuted(!on);
            }} />
        </section>
      </aside>

      <ProgressDock snapshot={snapshot} now={now} onSolve={() => engine?.autoSolve()} onReshuffle={() => recut({})} />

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

      {showFinale && <Finale snapshot={snapshot} onAgain={() => recut({})} onClose={() => setFinaleClosed(true)} />}

      {camera && (
        <CameraDialog
          onClose={() => setCamera(false)}
          onUse={(file) => {
            setCamera(false);
            openPicture(loadPictureFile(file));
          }}
        />
      )}

      {(invited || asking !== "no") && (
        <NameDialog
          name={name}
          invited={invited}
          onCancel={() => {
            if (invited) leave();
            setAsking("no");
          }}
          onSave={(next) => {
            rename(next);
            if (asking === "share") share();
            setAsking("no");
          }}
        />
      )}
    </div>
  );
}
