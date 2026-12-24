/** The chosen index is blue. The others differ by the form of their marks, since every other colour belongs to a law. */
export type Tone = "lead" | "plain" | "quiet";

const FORM = {
  lead: <circle cx="8" cy="8" r="5.5" />,
  plain: <rect x="3" y="3" width="10" height="10" />,
  quiet: <path d="M8 1.6 14.4 8 8 14.4 1.6 8z" />,
};

/** The mark of a line; with a piece of the line itself for the legend, and empty for a copy that was not checked. */
export function Mark({ tone, line = false, empty = false }: { tone: Tone; line?: boolean; empty?: boolean }) {
  return (
    <svg viewBox={line ? "-8 0 32 16" : "0 0 16 16"} width={line ? 32 : 16} height="16" data-empty={empty ? "" : undefined} aria-hidden="true">
      {line && <path d="M-8 8h32" fill="none" stroke="currentColor" strokeWidth="2" />}
      {FORM[tone]}
    </svg>
  );
}
