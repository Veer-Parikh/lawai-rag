import type { Metadata } from "next";
import { Suspense } from "react";
import { Loading } from "../../_components/basics";
import { Crosswalk } from "./Crosswalk";

export const metadata: Metadata = { title: "Crosswalk" };

export default function CrosswalkPage() {
  return (
    <>
      <h1 className="title">Crosswalk</h1>
      <Suspense fallback={<Loading label="Loading the crosswalk" />}>
        <Crosswalk />
      </Suspense>
    </>
  );
}
