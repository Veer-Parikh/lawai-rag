"use client";

// What the pages read from the service. Each hook returns the data, the error and a way to ask again. Texts of the law do
// not change while a page is open, so they are fetched once; this also keeps within the 30 requests a minute.

import { useMemo } from "react";
import useSWR, { mutate, type SWRConfiguration } from "swr";
import {
  ApiError, compareDocuments, fetchActs, fetchCacheFigures, fetchCatalogBuild, fetchChanges, fetchCrosswalk, fetchDocuments, fetchHealth, fetchJudgment,
  fetchMatter, fetchMatters, fetchProvision, fetchReports, fetchSearches, fetchSources, fetchTimeline, type Job, type Provision, type ReportStatus, type SearchFilters,
} from "../api";
import { useSession } from "../auth";
import { mender, mendTable } from "./broken-words";
import { baseSection, refText, sectionIndex, type SectionRef } from "./sections";

/** Tries again only where that can help: while the service is away or busy. */
export const SWR_OPTIONS: SWRConfiguration = {
  revalidateOnFocus: false,
  revalidateOnReconnect: true,
  dedupingInterval: 5_000,
  onErrorRetry: (error, _key, _config, revalidate, { retryCount }) => {
    const status = error instanceof ApiError ? error.status : -1;
    const wait = status === 429 ? 15_000 : status === 0 || status >= 502 ? 5_000 : 0;
    if (wait && retryCount <= 24) setTimeout(() => revalidate({ retryCount }), wait);
  },
};

const ONCE: SWRConfiguration = { revalidateIfStale: false, revalidateOnReconnect: false };

export const KEYS = { acts: "acts", crosswalk: "crosswalk", changes: "changes", catalogBuild: "admin/catalog/build", sources: "admin/sources" };

export const useHealth = () => useSWR("health", fetchHealth, { refreshInterval: 60_000 });
export const useActs = () => useSWR(KEYS.acts, fetchActs);
export const useCrosswalk = () => useSWR(KEYS.crosswalk, () => fetchCrosswalk().then((table) => ({ ...table, rows: mendTable(table.rows) })), ONCE);
export const useChanges = () => useSWR(KEYS.changes, () => fetchChanges());
export const useDocuments = () => useSWR("documents", fetchDocuments, ONCE);

/** Every section that the crosswalk names, for finding one while typing. */
export function useSectionIndex() {
  const { data } = useCrosswalk();
  return useMemo(() => (data ? sectionIndex(data.rows) : []), [data]);
}

/** For what the service quotes from the crosswalk, such as the history of a section. */
export function useMender() {
  const { data } = useCrosswalk();
  return useMemo(() => mender(data?.rows ?? []), [data]);
}

/** The text of a section. A missing one is an entry with the reason, so that one gap does not hide the others. */
export type SectionText = { ref: SectionRef; provision: Provision | null; problem: string };

/** Each text is asked for once while the page is open, however many comparisons it takes part in. */
const texts = new Map<string, Promise<SectionText>>();

function sectionText(ref: SectionRef): Promise<SectionText> {
  const key = refText(ref);
  const known = texts.get(key);
  if (known) return known;
  const text = fetchProvision(ref.code, ref.section).then(
    (provision) => ({ ref, provision, problem: "" }),
    (error) => {
      texts.delete(key);
      if (error instanceof ApiError && error.status === 404) return { ref, provision: null, problem: error.message };
      throw error;
    },
  );
  texts.set(key, text);
  return text;
}

export function useProvisions(refs: readonly SectionRef[]) {
  const wanted = refs.map(({ code, section }) => ({ code, section: baseSection(section) }));
  return useSWR(wanted.length ? ["provisions", ...wanted.map(refText)] : null, () => Promise.all(wanted.map(sectionText)), ONCE);
}

/** After the catalog was built again, everything that shows a text or its status asks anew. */
export function forgetTexts() {
  texts.clear();
  void mutate((key) => key === KEYS.acts || key === "documents" || (Array.isArray(key) && ["provisions", "timeline", "documents"].includes(key[0])));
}

export const useTimeline = (ref: SectionRef | null, on: string | null) =>
  useSWR(ref ? ["timeline", ref.code, ref.section, on] : null, () => fetchTimeline(ref!.code, ref!.section, on), { ...ONCE, keepPreviousData: true });

export const useDocumentComparison = (from: string | null, to: string | null) =>
  useSWR(from && to && from !== to ? ["documents", from, to] : null, () => compareDocuments(from!, to!), ONCE);

export const useJudgment = (id: string) => useSWR(["judgment", id], () => fetchJudgment(id), ONCE);

/** `trace` stands for one asking of the question, so that asking it again is looked up again. */
export const useSearches = (trace: string | null, query: string, filters: SearchFilters) =>
  useSWR(trace && ["searches", trace], () => fetchSearches(query, filters), ONCE);

// ── What belongs to the person signed in ─────────────────────────────────────

export function useMatters() {
  const { session } = useSession();
  return useSWR(session ? ["matters", session.token] : null, fetchMatters);
}

export function useMatter(id: string) {
  const { session } = useSession();
  return useSWR(session ? ["matter", session.token, id] : null, () => fetchMatter(id));
}

/** After a matter was changed on its own page, or got a result, the list of them asks anew. */
export const refreshMatters = () => mutate((key) => Array.isArray(key) && key[0] === "matters");

/** Often enough to follow a job, and well within the 30 requests a minute. */
const whileRunning = (job: Job | null | undefined) => (job?.status === "running" ? 3_000 : 0);

export function useCatalogBuild() {
  const { session } = useSession();
  return useSWR(session?.role === "admin" ? KEYS.catalogBuild : null, fetchCatalogBuild, { refreshInterval: (data) => whileRunning(data?.job) });
}

export function useCacheFigures() {
  const { session } = useSession();
  return useSWR(session?.role === "admin" ? "admin/cache" : null, fetchCacheFigures, { refreshInterval: 60_000 });
}

export function useSources() {
  const { session } = useSession();
  return useSWR(session?.role === "admin" ? KEYS.sources : null, fetchSources, { refreshInterval: (data) => whileRunning(data?.job) });
}

export function useReports(status: ReportStatus) {
  const { session } = useSession();
  return useSWR(session?.role === "admin" ? ["admin/review", status] : null, () => fetchReports(status), { refreshInterval: 60_000 });
}

/** A decision takes a report from one list to another, and the counts of all of them change. */
export const refreshReports = () => mutate((key) => Array.isArray(key) && key[0] === "admin/review");

export const errorText = (error: unknown, fallback = "Something went wrong. Try again.") => (error instanceof Error && error.message ? error.message : fallback);
