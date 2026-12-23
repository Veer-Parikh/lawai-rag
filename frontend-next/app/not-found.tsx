import type { Metadata } from "next";
import Link from "next/link";
import { Footer } from "./_components/Footer";
import { TopBar } from "./_components/TopBar";

export const metadata: Metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <>
      <TopBar />
      <main id="main" className="page" tabIndex={-1}>
        <h1 className="title">Page not found</h1>
        <p className="lede">Nothing is at this address. It may be mistyped, or from an older version of this site. To open a section, type its number above, for example “302 IPC”.</p>
        <div className="actions" style={{ marginTop: 28 }}>
          <Link className="btn btn-primary" href="/research">Go to Research</Link>
          <Link className="btn" href="/crosswalk">Browse the crosswalk</Link>
        </div>
      </main>
      <Footer />
    </>
  );
}
