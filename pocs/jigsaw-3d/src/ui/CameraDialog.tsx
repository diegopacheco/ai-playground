import { useEffect, useRef, useState } from "react";
import { logger } from "../logger";

type Facing = "user" | "environment";
type Shot = { readonly file: File; readonly url: string };
type CameraDialogProps = { readonly onUse: (file: File) => void; readonly onClose: () => void };

function cameraProblem(e: unknown): string {
  const name = e instanceof DOMException ? e.name : "";
  if (name === "NotAllowedError") return "The camera is blocked. Allow it in the browser settings, or use a photo from this device.";
  if (name === "NotFoundError") return "No camera was found on this device.";
  if (name === "NotReadableError") return "Another app is using the camera.";
  return "The camera could not be opened here.";
}

export function CameraDialog({ onUse, onClose }: CameraDialogProps) {
  const video = useRef<HTMLVideoElement | null>(null);
  const fallback = useRef<HTMLInputElement | null>(null);
  const [facing, setFacing] = useState<Facing>(() => (window.matchMedia("(pointer: coarse)").matches ? "environment" : "user"));
  const [live, setLive] = useState(false);
  const [problem, setProblem] = useState("");
  const [shot, setShot] = useState<Shot | undefined>(undefined);

  useEffect(() => {
    let closed = false;
    let stream: MediaStream | undefined;
    const stop = () => stream?.getTracks().forEach((t) => t.stop());
    const open = async () => {
      if (!navigator.mediaDevices) throw new Error("camera needs https");
      stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: facing }, width: { ideal: 1920 }, height: { ideal: 1080 } } });
      if (closed || !video.current) {
        stop();
        return;
      }
      video.current.srcObject = stream;
      await video.current.play();
      if (!closed) setLive(true);
    };
    setLive(false);
    setProblem("");
    open().catch((e: unknown) => {
      if (closed) return;
      logger.warn("camera failed", { message: String(e) });
      setProblem(cameraProblem(e));
    });
    return () => {
      closed = true;
      stop();
    };
  }, [facing]);

  useEffect(() => () => {
    if (shot) URL.revokeObjectURL(shot.url);
  }, [shot]);

  const take = () => {
    const v = video.current;
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    if (!v || !ctx) return;
    canvas.width = v.videoWidth;
    canvas.height = v.videoHeight;
    ctx.drawImage(v, 0, 0);
    canvas.toBlob(
      (blob) => {
        if (!blob) setProblem("The photo could not be taken. Try again.");
        else setShot({ file: new File([blob], "Camera photo", { type: "image/jpeg" }), url: URL.createObjectURL(blob) });
      },
      "image/jpeg",
      0.92,
    );
  };

  return (
    <div className="veil">
      <div className="dialog camera" role="dialog" aria-label="Take a photo" data-testid="camera-dialog">
        <div className="camera-view">
          <video ref={video} playsInline muted className={facing === "user" ? "mirror" : ""} hidden={!live} />
          {shot && <img src={shot.url} alt="Your photo" data-testid="camera-shot" />}
          {problem && <p role="alert">{problem}</p>}
          {!live && !problem && <p>Opening the camera…</p>}
        </div>
        <input
          ref={fallback}
          type="file"
          accept="image/*"
          capture="environment"
          hidden
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onUse(file);
          }}
        />
        <div className="dialog-actions">
          <button type="button" className="ghost-button" onClick={onClose}>
            Close
          </button>
          {problem && (
            <button type="button" className="solve" onClick={() => fallback.current?.click()}>
              Use a photo
            </button>
          )}
          {live && !shot && (
            <>
              <button type="button" className="ghost-button" onClick={() => setFacing(facing === "user" ? "environment" : "user")}>
                Flip
              </button>
              <button type="button" className="solve" onClick={take} data-testid="camera-take">
                Take photo
              </button>
            </>
          )}
          {shot && (
            <>
              <button type="button" className="ghost-button" onClick={() => setShot(undefined)} data-testid="camera-retake">
                Retake
              </button>
              <button type="button" className="solve" onClick={() => onUse(shot.file)} data-testid="camera-use">
                Make the puzzle
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
