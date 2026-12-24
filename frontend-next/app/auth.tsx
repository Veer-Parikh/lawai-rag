"use client";

import { useCallback, useSyncExternalStore } from "react";
import useSWR from "swr";
import { forgetAllUnsent } from "./_lib/unsent";
import { fetchMe, readSession, type Session, signInAdmin, signInDemo, storeSession, subscribeToSession } from "./api";

const never = () => () => {};

/** False while the server's HTML is taken over, true from then on: what depends on this browser must wait for it. */
export const useHydrated = () => useSyncExternalStore(never, () => true, () => false);

export function useSession(): { session: Session | null; ready: boolean } {
  const session = useSyncExternalStore(subscribeToSession, readSession, () => null);
  return { session, ready: useHydrated() };
}

/** Asks the service once whether it still knows this session. If not, the client drops it (see `call` in api.ts). */
export function useSessionCheck() {
  const { session } = useSession();
  useSWR(session ? ["session", session.token] : null, fetchMe, { shouldRetryOnError: false });
}

export function useSignIn() {
  const asDemo = useCallback(async () => storeSession(await signInDemo()), []);
  const asAdmin = useCallback(async (password: string) => storeSession(await signInAdmin(password)), []);
  const signOut = useCallback(() => {
    forgetAllUnsent();
    storeSession(null);
  }, []);
  return { asDemo, asAdmin, signOut };
}
