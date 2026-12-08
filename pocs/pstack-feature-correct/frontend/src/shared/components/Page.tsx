import type { ReactNode } from "react";

type PageProps = { readonly title: string; readonly intro: string; readonly children: ReactNode };

export function Page({ title, intro, children }: PageProps) {
  return (
    <section className="page">
      <h1>{title}</h1>
      <p className="intro">{intro}</p>
      {children}
    </section>
  );
}
