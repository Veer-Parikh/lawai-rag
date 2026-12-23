import type { ReactNode } from "react";
import { Frame } from "../_components/Frame";

export default function WorkspaceLayout({ children }: { children: ReactNode }) {
  return <Frame>{children}</Frame>;
}
