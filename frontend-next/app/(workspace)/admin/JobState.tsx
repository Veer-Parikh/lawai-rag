import type { ReactNode } from "react";
import type { Job } from "../../api";
import { dateAndTime } from "../../_lib/dates";
import { Problem, Tag } from "../../_components/basics";
import styles from "./admin.module.css";

type Props = { job: Job | null | undefined; doing: string; /** The run ended, but not everything went well. */ trouble?: boolean; children?: ReactNode };

/** Where a background job stands. `children` is its result, in words. */
export function JobState({ job, doing, trouble = false, children }: Props) {
  if (!job) return null;
  if (job.status === "running") {
    const { progress_done: done, progress_total: total, current } = job;
    return (
      <div className={styles.job} role="status">
        <p><strong>{doing}</strong>{total > 0 && `, ${done} of ${total} done`}{current && `. Now: ${current}`}</p>
        <progress max={total || undefined} value={total ? done : undefined} aria-label={doing} />
      </div>
    );
  }
  const by = `${job.requested_by}, ${dateAndTime(job.finished_at)}`;
  if (job.status === "failed") return <Problem error={`The last run failed (${by}). ${job.error ?? ""}`} />;
  return (
    <div className={styles.job} role="status">
      <p><Tag sign={trouble ? "half" : "full"}>{trouble ? "Finished with problems" : "Finished"}</Tag> <span className="muted">{by}</span></p>
      {children}
    </div>
  );
}
