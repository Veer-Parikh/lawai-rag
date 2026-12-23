import type { ReactNode } from "react";
import { Footer } from "../_components/Footer";
import { TopBar } from "../_components/TopBar";

export default function WorkspaceLayout({ children }: { children: ReactNode }) {
  return (
    <>
      <TopBar />
      <main id="main" className="page" tabIndex={-1}>{children}</main>
      <Footer />
    </>
  );
}
