import Link from "next/link";
import { useState } from "react";
import { type ChatFound, JAEGER_URL, type SearchResponse } from "../../api";
import { useSession } from "../../auth";
import type { Turn } from "../../_lib/conversation";
import { useSearches } from "../../_lib/data";
import { longDate } from "../../_lib/dates";
import { scopeWords, toFilters } from "../../_lib/filters";
import { type Placed, placeHref, placeName, searchedAs, searchesOf } from "../../_lib/inspect";
import { Loading, Problem } from "../../_components/basics";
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

export const ago = (seconds: number) => (seconds < 90 ? "a moment ago" : seconds < 5_400 ? `${Math.round(seconds / 60)} minutes ago` : `${Math.round(seconds / 3_600)} hours ago`);
const duration = (ms: number) => (ms < 1 ? "under 1 ms" : ms < 1_000 ? `${Math.round(ms)} ms` : `${(ms / 1_000).toFixed(1)} s`);

function foundBy({ route, cache, reranked }: SearchResponse): string {
  if (cache) return cache.layer === "semantic" ? "a stored result, for a question in slightly different words" : "a stored result, for the same question";
  if (route === "fast") return "a look into the records, without a search";
  return `a search by words and by meaning${reranked ? ", then ranked" : ""}`;
}

/** The name of a passage, which opens it where it has a page. */
function Name({ anchor }: { anchor: string }) {
  const href = placeHref(anchor);
  return <th scope="row" title={anchor}>{href ? <Link href={href}>{placeName(anchor)}</Link> : placeName(anchor)}</th>;
}

/** Its place in one search, or that this search did not find it. */
function Places({ places }: { places: Placed["places"] }) {
  return places.map((place, index) => <td key={index} className="end">{place ?? <><span aria-hidden="true">–</span><span className="sr-only">not found</span></>}</td>);
}

/** What came out of the searches together, and next to it what each of them found. */
function Ranking({ turn, result, open }: { turn: Turn; result: SearchResponse; open: boolean }) {
  const { lists, candidates } = result;
  const wanted = open && !lists && candidates.length > 0;
  const { data, error, mutate } = useSearches(wanted ? turn.trace : null, searchedAs(turn.sent, result), toFilters(turn));
  const { searches, rows, others } = searchesOf(lists ?? data ?? null, candidates);
  if (rows.length === 0) return null;
  const heads = searches.map(({ name, label }) => <th key={name} scope="col" className="end">{label}</th>);
  return (
    <section aria-label="Passages that were ranked">
      <h3>Passages that were ranked</h3>
      <p className="muted">
        {searches.length > 0 && "Each search has a list of its own; the numbers are the places in it. "}The score puts the passages in order. It does not say how certain the law is.
      </p>
      {wanted && !data && (error ? <Problem error={error} retry={() => mutate()} /> : <Loading label="Looking up what each search found" />)}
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
export function HowFound({ turn, result }: { turn: Turn; result: ChatFound }) {
  const { session } = useSession();
  const [open, setOpen] = useState(false);
  const { plan, timings_ms: timings, config_hash: config, corpus_version: corpus, model, prompt_version: prompt } = result;
  const final = turn.written?.source === "llm" || turn.written?.source === "cache" ? turn.written : null;
  const { total: searched = 0, ...stages } = timings;
  // With a written answer the clock runs from the question to the last check, and the search is a part of it.
  const { search = searched, first_token: first, total = searched } = final?.timings_ms ?? {};
  const named = Object.entries(stages).filter(([name]) => STAGES[name]).sort((a, b) => b[1] - a[1]).slice(0, 6);
  const sum = named.reduce((all, [, ms]) => all + ms, 0);
  const rows: [string, number][] = [
    ...named.map(([name, ms]) => [STAGES[name], ms] as [string, number]),
    ["Everything else", Math.max(0, search - sum)],
    ...(final?.source === "llm" ? [["Writing the answer and checking it", Math.max(0, total - search)] as [string, number]] : []),
  ];
  const longest = Math.max(...rows.map(([, ms]) => ms), 1);
  const mentioned = [...plan.provisions.map(placeName), ...plan.cases, plan.court].filter(Boolean).join(", ");
  const facts: [string, string][] = [
    ["Read as", `${INTENT[plan.intent] ?? plan.intent.replace(/_/g, " ")}, ${plan.decided_by === "rules" ? "by fixed rules" : "by comparing it with known questions"}`],
    ...(mentioned ? [["Names", mentioned] as [string, string]] : []),
    ...plan.steps.map(({ name, detail }) => [STEP[name] ?? name.replace(/_/g, " "), detail] as [string, string]),
    ["Found by", foundBy(result)],
    ["Searched in", scopeWords({ ...turn, asOf: null }).replace(/^Only /, "") || "everything"],
    ["Law as on", plan.as_of ? longDate(plan.as_of) : "today"],
    ...(final ? [["Written by", `${model}, with the instructions ${prompt}${final.age_s === null ? "" : `, ${ago(final.age_s)}`}`] as [string, string]] : []),
  ];
  return (
    <details className={`${styles.how} no-print`} onToggle={(event) => event.target === event.currentTarget && setOpen(event.currentTarget.open)}>
      <summary>How this was found</summary>
      <div className={styles.howBody}>
        <dl className={styles.facts}>
          {facts.map(([name, value], index) => <div key={`${name}-${index}`}><dt>{name}</dt><dd>{value}</dd></div>)}
          <div><dt>Settings and corpus</dt><dd className="mono">{config}{corpus && `, ${corpus}`}</dd></div>
        </dl>
        {total > 0 && (
          <section aria-label="Time">
            <h3>{duration(total)} in all</h3>
            {rows.length > 1 && (
              <table className={styles.times}>
                <tbody>
                  {rows.map(([name, ms]) => (
                    <tr key={name}>
                      <th scope="row">{name}</th>
                      <td><span style={{ width: `${Math.max(0.5, (ms / longest) * 100)}%` }} /></td>
                      <td>{duration(ms)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {final?.source === "llm" && first !== undefined && <p className={`muted ${styles.trace}`}>The first words came after {duration(first)}.</p>}
            {sum > search * 1.02 && <p className={`muted ${styles.trace}`}>Some of these run at the same time, so together they are more than the whole.</p>}
            {session?.role === "admin" && (
              <p className={styles.trace}><a className="link" href={`${JAEGER_URL}/trace/${turn.trace}`} target="_blank" rel="noreferrer">Open the trace in Jaeger</a>, where every step has its own times. It takes a few seconds to arrive there.</p>
            )}
          </section>
        )}
        <Ranking turn={turn} result={result} open={open} />
      </div>
    </details>
  );
}
