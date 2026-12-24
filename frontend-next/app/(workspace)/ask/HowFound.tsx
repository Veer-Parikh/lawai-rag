import Link from "next/link";
import type { ReactNode } from "react";
import { JAEGER_URL, type SearchResponse } from "../../api";
import { useSession } from "../../auth";
import type { Turn } from "../../_lib/conversation";
import { longDate } from "../../_lib/dates";
import { sectionOf } from "../../_lib/evidence";
import { scopeWords } from "../../_lib/filters";
import { type Placed, placeName, searchesOf } from "../../_lib/inspect";
import { judgmentHref } from "../../_lib/judgment";
import { sectionHref } from "../../_lib/sections";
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

/** What was done to the question before it was searched. A step that is not named here is shown by its own name. */
const STEP: Record<string, string> = {
  normalize: "Spelled as",
  rewrite: "Completed to",
  court: "Limited to the court",
  years: "Limited to the years",
  date: "Taken for the law of",
  multi_query: "Also searched as",
  hyde: "Also searched with an invented passage",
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

function answeredFrom({ route, cache, reranked }: SearchResponse): string {
  if (cache) return cache.layer === "semantic" ? "a stored result, for a question in slightly different words" : "a stored result, for the same question";
  if (route === "fast") return "the records, without a search";
  return `a search by words and by meaning${reranked ? ", then ranked" : ""}`;
}

/** The name of a passage, which opens it where it has a page. */
function Name({ anchor }: { anchor: string }) {
  const section = sectionOf(anchor);
  const href = judgmentHref(anchor) ?? (section && sectionHref(section));
  return <th scope="row" title={anchor}>{href ? <Link href={href}>{placeName(anchor)}</Link> : placeName(anchor)}</th>;
}

/** Its place in one search, or that this search did not find it. */
function Places({ places }: { places: Placed["places"] }) {
  return places.map((place, index) => <td key={index} className="end">{place ?? <><span aria-hidden="true">–</span><span className="sr-only">not found</span></>}</td>);
}

/** What each search found on its own, next to what came out of them together. */
function Ranking({ lists, candidates }: SearchResponse) {
  const { searches, rows, others } = searchesOf(lists, candidates);
  if (rows.length === 0) return null;
  const heads = searches.map(({ name, label }) => <th key={name} scope="col" className="end">{label}</th>);
  return (
    <section aria-label="Passages that were ranked">
      <h4>Passages that were ranked</h4>
      <p className="muted">
        {searches.length > 0 && "Each search has a list of its own; the numbers are the places in it. "}The score puts the passages in order. It does not say how certain the law is.
      </p>
      <div className="table-wrap">
        <table className="table">
          <thead><tr><th scope="col">Passage</th>{heads}<th scope="col" className="end">Score</th></tr></thead>
          <tbody>
            {rows.map(({ key, anchor, places, score }) => (
              <tr key={key}><Name anchor={anchor} /><Places places={places} /><td className="end">{score.toFixed(4)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      {others.length > 0 && (
        <details className={styles.others}>
          <summary>{others.length} more that a search found and that were left out</summary>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th scope="col">Passage</th>{heads}</tr></thead>
              <tbody>
                {others.map(({ key, anchor, places }) => <tr key={key}><Name anchor={anchor} /><Places places={places} /></tr>)}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </section>
  );
}

/** How the result came about, for whoever wants to check it. */
export function HowFound({ turn, result, children }: { turn: Turn; result: SearchResponse; children?: ReactNode }) {
  const { session } = useSession();
  const { plan, timings_ms: timings, config_hash: config, corpus_version: corpus } = result;
  const { total = 0, ...stages } = timings;
  const named = Object.entries(stages).filter(([name]) => STAGES[name]).sort((a, b) => b[1] - a[1]).slice(0, 6);
  const sum = named.reduce((all, [, ms]) => all + ms, 0);
  const rest = Math.max(0, total - sum);
  const longest = Math.max(...named.map(([, ms]) => ms), rest, 1);
  const mentioned = [...plan.provisions.map(placeName), ...plan.cases, plan.court].filter(Boolean).join(", ");
  const facts: [string, string][] = [
    ["Read as", `${INTENT[plan.intent] ?? plan.intent.replace(/_/g, " ")}, ${plan.decided_by === "rules" ? "by fixed rules" : "by comparing it with known questions"}`],
    ...(mentioned ? [["Names", mentioned] as [string, string]] : []),
    ...plan.steps.map(({ name, detail }) => [STEP[name] ?? name.replace(/_/g, " "), detail] as [string, string]),
    ["Answered from", answeredFrom(result)],
    ["Searched in", scopeWords({ ...turn, asOf: null }).replace(/^Only /, "") || "everything"],
    ["Law as on", plan.as_of ? longDate(plan.as_of) : "today"],
  ];
  return (
    <details className={`${styles.how} no-print`}>
      <summary>How this was found</summary>
      <div className={styles.howBody}>
        <dl className={styles.facts}>
          {facts.map(([name, value], index) => <div key={`${name}-${index}`}><dt>{name}</dt><dd>{value}</dd></div>)}
          <div><dt>Settings and corpus</dt><dd className="mono">{config}{corpus && `, ${corpus}`}</dd></div>
        </dl>
        {total > 0 && (
          <section aria-label="Time">
            <h4>{duration(total)} in all</h4>
            {named.length > 0 && (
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
            )}
            {sum > total * 1.02 && <p className={`muted ${styles.trace}`}>Some of these run at the same time, so together they are more than the whole.</p>}
            {session?.role === "admin" && (
              <p className={styles.trace}><a className="link" href={`${JAEGER_URL}/trace/${turn.trace}`} target="_blank" rel="noreferrer">Open the trace in Jaeger</a>, where every step has its own times. It takes a few seconds to arrive there.</p>
            )}
          </section>
        )}
        <Ranking {...result} />
        {children}
      </div>
    </details>
  );
}
