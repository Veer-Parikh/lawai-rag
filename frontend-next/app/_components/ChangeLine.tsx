import type { ChangeEvent } from "../api";
import { dateAndTime, shortDate } from "../_lib/dates";
import { authorityName, type Tone } from "../_lib/status";
import { Tag } from "./basics";
import styles from "./ChangeLine.module.css";

export const OUTCOME: Record<ChangeEvent["outcome"], { label: string; tone: Tone }> = {
  changed: { label: "Text changed", tone: "warn" },
  added: { label: "New document", tone: "ok" },
  new: { label: "First check", tone: "ink" },
  failed: { label: "Check failed", tone: "bad" },
  unchanged: { label: "No change", tone: "muted" },
};

const time = (value: string) => dateAndTime(value).split(", ").at(-1);

/** One entry of the change watch: what was seen at an official source, and when. */
export function ChangeLine({ event, proof = false }: { event: ChangeEvent; /** Under a heading with the day, with the fingerprints. */ proof?: boolean }) {
  const { label, tone } = OUTCOME[event.outcome] ?? { label: event.outcome, tone: "muted" };
  return (
    <li className={styles.line}>
      <Tag tone={tone}>{label}</Tag>
      <div>
        {event.url ? <a href={event.url} target="_blank" rel="noreferrer" className={styles.title}>{event.title}</a> : <span className={styles.title}>{event.title}</span>}
        <p className={styles.detail}>{[authorityName(event.authority), event.error ?? event.detail].filter(Boolean).join(". ")}</p>
        {proof && event.content_hash && (
          <details className={styles.proof}>
            <summary>Fingerprint of the file</summary>
            <p className="mono">SHA-256 {event.content_hash}</p>
            {event.previous_hash && <p className="mono">Before {event.previous_hash}</p>}
          </details>
        )}
      </div>
      <time dateTime={event.checked_at}>{proof ? time(event.checked_at) : shortDate(event.checked_at)}</time>
    </li>
  );
}
