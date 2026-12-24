import type { Metadata } from "next";
import { Suspense } from "react";
import { Loading } from "../../_components/basics";
import { ChangesView } from "./ChangesView";

export const metadata: Metadata = { title: "Changes" };

export default function ChangesPage() {
  return (
    <div className="page">
      <Suspense fallback={<div className="plane"><Loading label="Loading the changes" /></div>}><ChangesView /></Suspense>
    </div>
  );
}
