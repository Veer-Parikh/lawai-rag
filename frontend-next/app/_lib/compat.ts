// Small replacements for functions that some of the browsers Next.js supports do not have (Safari before 17.4, for one),
// or have only over HTTPS. The `lib` of tsconfig.json keeps the language side of this from coming back unnoticed.

/** `Map.groupBy` */
export function groupBy<T, K>(items: readonly T[], keyOf: (item: T) => K): Map<K, T[]> {
  const groups = new Map<K, T[]>();
  for (const item of items) {
    const key = keyOf(item);
    const group = groups.get(key);
    if (group) group.push(item);
    else groups.set(key, [item]);
  }
  return groups;
}

/** `AbortSignal.any`: aborts as soon as one of them does, for the same reason. */
export function anySignal(signals: readonly AbortSignal[]): AbortSignal {
  const any = new AbortController();
  for (const signal of signals) {
    if (signal.aborted) any.abort(signal.reason);
    else signal.addEventListener("abort", () => any.abort(signal.reason), { once: true, signal: any.signal });
  }
  return any.signal;
}

/** 32 random hexadecimal digits. `crypto.randomUUID` is missing when the app is opened over plain HTTP in a local network. */
export const randomId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
