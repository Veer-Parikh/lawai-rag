import type { ReactNode } from "react";
import type { SearchResponse } from "../../api";
import { longDate } from "../../_lib/dates";
import { type Question, SCOPES } from "../../_lib/conversation";
import styles from "./how.module.css";

const INTENT: Record<string, string> = {
  exact_lookup: "a lookup of one section",
  crosswalk: "a question about what replaced what",
  temporal_status: "a question about what was in force when",
  compare: "a comparison of two sections",
  conceptual: "a question about what the law says",
  case_law: "a search for judgments",
  follow_up: "a follow-up to the question before",
  advice_seeking: "a request for advice",
};

/** The stages of a search in the order they run. What is not named here is counted as "Everything else". */
const STAGES: Record<string, string> = {
  models: "Loading the models",
  embed: "Turning the question into numbers",
  statutes: "Searching the Acts",
  bm25: "Searching by words",
  dense: "Searching by meaning",
  rerank: "Ranking the passages",
  cite: "Checking the quotes",
  fast: "Reading the records",
};

const duration = (ms: number) => (ms < 1 ? "under 1 ms" : ms < 1_000 ? `${Math.round(ms)} ms` : `${(ms / 1_000).toFixed(1)} s`);

/** How the result came about, for whoever wants to check it. */
export function HowFound({ asked, result, children }: { asked: Question; result: SearchResponse; children?: ReactNode }) {
  const { plan, timings_ms: timings, candidates, reranked, route, config_hash: config, corpus_version: corpus } = result;
  const { total = 0, ...stages } = timings;
  const named = Object.entries(stages).filter(([name]) => STAGES[name]).sort((a, b) => b[1] - a[1]).slice(0, 6);
  const rest = Math.max(0, total - named.reduce((sum, [, ms]) => sum + ms, 0));
  const longest = Math.max(...named.map(([, ms]) => ms), rest, 1);
  const facts: [string, string][] = [
    ["Read as", `${INTENT[plan.intent] ?? plan.intent.replace(/_/g, " ")}, ${plan.decided_by === "rules" ? "by fixed rules" : "by comparing it with known questions"}`],
    ["Answered from", route === "fast" ? "the records, without a search" : reranked ? "a search by words and by meaning, then ranked" : "a search by words and by meaning"],
    ["Searched in", SCOPES[asked.scope].what],
    ...(plan.court ? [["Court", plan.court] as [string, string]] : []),
    ["Law as on", plan.as_of ? longDate(plan.as_of) : "today"],
  ];
  return (
    <details className={`${styles.how} no-print`}>
      <summary>How this was found</summary>
      <div className={styles.howBody}>
        <dl className={styles.facts}>
          {facts.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
          <div><dt>Settings and corpus</dt><dd className="mono">{config}{corpus && `, ${corpus}`}</dd></div>
        </dl>
        {total > 0 && (
          <section aria-label="Time">
            <h4>{duration(total)} in all</h4>
            <table className={styles.times}>
              <tbody>
                {[...named.map(([name, ms]) => [STAGES[name], ms] as const), ["Everything else", rest] as const].map(([name, ms]) => (
                  <tr key={name}>
                    <th scope="row">{name}</th>
                    <td><span style={{ width: `${Math.max(0.5, (ms / longest) * 100)}%` }} /></td>
                    <td>{duration(ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}
        {candidates.length > 0 && (
          <section aria-label="Passages that were ranked">
            <h4>Passages that were ranked</h4>
            <p className="muted">The score puts search results in order. It does not say how certain the law is.</p>
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Passage</th><th className="end">Score</th></tr></thead>
                <tbody>
                  {candidates.map(({ anchor, score }) => (
                    <tr key={anchor}><td className="mono">{anchor}</td><td className="end">{score.toFixed(4)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
        {children}
      </div>
    </details>
  );
}
