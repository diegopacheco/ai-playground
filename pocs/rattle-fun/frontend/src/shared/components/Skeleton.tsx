type SkeletonProps = { readonly lines: number; readonly label: string };

export function Skeleton({ lines, label }: SkeletonProps) {
  return (
    <div className="skeleton" aria-busy="true" aria-label={label}>
      <p className="skeleton-label">{label}</p>
      {Array.from({ length: lines }, (_, i) => (
        <div key={i} className="skeleton-line" style={{ width: `${92 - ((i * 17) % 40)}%` }} />
      ))}
    </div>
  );
}
