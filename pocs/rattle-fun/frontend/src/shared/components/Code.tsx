type CodeProps = { readonly text: string; readonly label?: string };

export function Code({ text, label }: CodeProps) {
  return (
    <figure className="code">
      {label ? <figcaption>{label}</figcaption> : null}
      <pre>
        <code>{text}</code>
      </pre>
    </figure>
  );
}
