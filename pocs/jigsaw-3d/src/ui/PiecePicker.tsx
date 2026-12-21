import { countLabel, PIECE_COUNTS, type PieceCount } from "../puzzle/counts";

type PiecePickerProps = { readonly value: PieceCount; readonly disabled: boolean; readonly onPick: (count: PieceCount) => void };

export function PiecePicker({ value, disabled, onPick }: PiecePickerProps) {
  return (
    <div className="chips" role="radiogroup" aria-label="Number of pieces">
      {PIECE_COUNTS.map((n) => (
        <button
          key={n}
          type="button"
          role="radio"
          aria-checked={n === value}
          className={n === value ? "chip chip-on" : "chip"}
          disabled={disabled}
          data-testid={`count-${n}`}
          onClick={() => onPick(n)}
        >
          {countLabel(n)}
        </button>
      ))}
    </div>
  );
}
