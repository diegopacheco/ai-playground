import { useRef } from "react";
import { config } from "../config";

type PicturePickerProps = {
  readonly current: string;
  readonly disabled: boolean;
  readonly onFile: (file: File) => void;
  readonly onSample: (url: string, title: string) => void;
};

export function PicturePicker({ current, disabled, onFile, onSample }: PicturePickerProps) {
  const input = useRef<HTMLInputElement | null>(null);
  return (
    <div className="picture-picker">
      <button type="button" className="upload" disabled={disabled} onClick={() => input.current?.click()} data-testid="upload">
        <span className="upload-title">Upload your picture</span>
        <span className="upload-hint">or drop it anywhere on the table</span>
      </button>
      <input
        ref={input}
        type="file"
        accept="image/*"
        hidden
        data-testid="file-input"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onFile(file);
          e.target.value = "";
        }}
      />
      <div className="samples">
        {config.samples.map((s) => (
          <button
            key={s.id}
            type="button"
            className={current === s.title ? "sample sample-on" : "sample"}
            disabled={disabled}
            title={`Cut ${s.title}`}
            onClick={() => onSample(s.url, s.title)}
          >
            <img src={s.url} alt={s.title} />
            <span>{s.title}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
