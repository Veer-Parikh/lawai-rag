"use client";

import { type ReactNode, useEffect, useRef, useState } from "react";

/** Copies text and says so where it was asked for. */
export function CopyButton({ text, children }: { text: string | (() => string); children: ReactNode }) {
  const [said, setSaid] = useState("");
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(typeof text === "string" ? text : text());
      setSaid("Copied");
    } catch {
      setSaid("The browser did not allow copying");
    }
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setSaid(""), 2_500);
  };
  return <button type="button" className="link" onClick={copy}><span aria-live="polite">{said || children}</span></button>;
}
