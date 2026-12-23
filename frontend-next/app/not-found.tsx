import type { Metadata } from "next";
import Link from "next/link";
import { Frame } from "./_components/Frame";

export const metadata: Metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <Frame>
      <div className="page">
        <div className="plane">
          <h1 className="title">Page not found</h1>
          <p className="lede">Nothing is at this address. It may be mistyped, or name a section that the six codes cannot have. To open a section, find it by its number, for example “302 IPC”.</p>
          <div className="actions" style={{ marginTop: 28 }}>
            <Link className="btn btn-primary" href="/ask">Ask a question</Link>
            <Link className="btn" href="/codes">Look at the codes</Link>
          </div>
        </div>
      </div>
    </Frame>
  );
}
