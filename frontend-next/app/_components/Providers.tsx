"use client";

import type { ReactNode } from "react";
import { SWRConfig } from "swr";
import { useSessionCheck } from "../auth";
import { SWR_OPTIONS } from "../_lib/data";
import { Message } from "./Message";

function SessionCheck() {
  useSessionCheck();
  return null;
}

export function Providers({ children }: { children: ReactNode }) {
  return (
    <SWRConfig value={SWR_OPTIONS}>
      <SessionCheck />
      {children}
      <Message />
    </SWRConfig>
  );
}
