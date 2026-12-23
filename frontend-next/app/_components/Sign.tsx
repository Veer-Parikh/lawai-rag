// The signs. Colour is taken by what a law is about, so a state is told by its form: a disc for being in force, a ring
// for not being, a square for a kind of source, and the four forms of an opening for what became of a section.

import type { ReactNode } from "react";
import type { Sign as Name } from "../_lib/status";

const RING = <circle cx="8" cy="8" r="6.6" />;
const FRAME = <rect x="1.8" y="1.8" width="12.4" height="12.4" />;

const DRAWN: Record<Name, ReactNode> = {
  full: <circle cx="8" cy="8" r="7.5" fill="currentColor" stroke="none" />,
  half: <>{RING}<path d="M8 1.4a6.6 6.6 0 0 1 0 13.2z" fill="currentColor" stroke="none" /></>,
  open: RING,
  dashed: <circle cx="8" cy="8" r="6.6" strokeDasharray="3.4 3.51" />,
  barred: <>{RING}<path d="M3.4 8h9.2" /></>,
  crossed: <>{RING}<path d="m4.9 4.9 6.2 6.2m0-6.2-6.2 6.2" /></>,
  asking: <><circle cx="8" cy="8" r="7.5" fill="currentColor" stroke="none" /><path d="M6 6.2a2.1 2.1 0 1 1 2.9 2c-.6.2-.9.6-.9 1.3m0 1.9v.2" stroke="var(--surface)" strokeWidth="1.7" /></>,
  square: <rect x="1" y="1" width="14" height="14" fill="currentColor" stroke="none" />,
  frame: FRAME,
  added: <>{FRAME}<path d="M8 4.8v6.4M4.8 8h6.4" /></>,
  gone: <path d="m2.6 2.6 10.8 10.8m0-10.8L2.6 13.4" />,
};

export function Sign({ name }: { name: Name }) {
  return <svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">{DRAWN[name]}</svg>;
}
