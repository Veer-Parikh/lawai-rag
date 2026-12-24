// What somebody is writing in a form. A session ends after some hours, and also when the service is started again; the sign-in then takes the place of
// the form, and must not take the words with it. In memory only (rule R5): until they are sent or given up, or until the reader signs out.

import { useState } from "react";

const kept = new Map<string, object>();

export const hasUnsent = (key: string) => kept.has(key);
export const forgetUnsent = (key: string) => void kept.delete(key);
export const forgetAllUnsent = () => kept.clear();

/** `key` names the form and what it is about. */
export function useUnsent<Words extends object>(key: string, start: () => Words): [Words, (part: Partial<Words>) => void] {
  const last = () => kept.get(key) as Words | undefined;
  const [words, setWords] = useState(() => last() ?? start());
  const change = (part: Partial<Words>) => {
    const next = { ...(last() ?? words), ...part };
    kept.set(key, next);
    setWords(next);
  };
  return [words, change];
}
