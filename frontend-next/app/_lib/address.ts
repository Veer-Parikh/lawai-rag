"use client";

import { useSearchParams } from "next/navigation";
import { useEffect, useMemo } from "react";
import { toCode } from "./acts";
import { parseSection, type SectionRef } from "./sections";

/** Changes the address without loading a page. "push" leaves a step for the Back button, "replace" does not. */
export function setAddress(values: Record<string, string | null>, how: "push" | "replace" = "push") {
  const params = new URLSearchParams(window.location.search);
  for (const [name, value] of Object.entries(values)) {
    if (value) params.set(name, value);
    else params.delete(name);
  }
  const query = params.toString();
  window.history[how === "push" ? "pushState" : "replaceState"](null, "", query ? `?${query}` : window.location.pathname);
}

/** The section that a page is about stands in its address, so that the page can be linked to and Back works. */
export function useSectionInAddress(): [SectionRef | null, (ref: SectionRef) => void] {
  const params = useSearchParams();
  const code = toCode(params.get("code"));
  const { section } = parseSection(params.get("section") ?? "");
  const of = useMemo(() => (code && section ? { code, section } : null), [code, section]);
  return [of, chooseSection];
}

const chooseSection = (ref: SectionRef) => setAddress({ code: ref.code, section: ref.section });

/** Names the section in the browser's tab and history. */
export function usePageTitle(title: string | null) {
  useEffect(() => {
    if (title) document.title = `${title} | Bharat Law`;
  }, [title]);
}
