// One short message for the reader: that something was deleted, or downloaded. It outlives the page it was said on.

import { useSyncExternalStore } from "react";

type Message = { id: number; text: string };

const SHOWN_FOR = 6_000;
const listeners = new Set<() => void>();
let message: Message | null = null;
let count = 0;
let timer: ReturnType<typeof setTimeout> | undefined;

const set = (next: Message | null) => {
  message = next;
  listeners.forEach((listener) => listener());
};

export function say(text: string) {
  clearTimeout(timer);
  set({ id: ++count, text });
  timer = setTimeout(() => set(null), SHOWN_FOR);
}

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => void listeners.delete(listener);
};

export const useMessage = () => useSyncExternalStore(subscribe, () => message, () => null);
