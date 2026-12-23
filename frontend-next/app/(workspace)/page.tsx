import type { Metadata } from "next";
import { Suspense } from "react";
import { HomeSections } from "./HomeSections";
import { Lookup, LookupHeadline } from "./Lookup";

export const metadata: Metadata = { title: { absolute: "Bharat Law, the old and the new criminal law side by side" } };

export default function HomePage() {
  return (
    <>
      <Suspense fallback={<LookupHeadline of={null} />}>
        <Lookup />
      </Suspense>
      <HomeSections />
    </>
  );
}
