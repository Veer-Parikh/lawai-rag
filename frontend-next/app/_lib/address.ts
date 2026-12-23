"use client";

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
