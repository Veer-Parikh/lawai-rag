import type { Metadata } from "next";
import { Suspense } from "react";
import { Compare, CompareHeadline } from "./Compare";

export const metadata: Metadata = { title: "Compare" };

export default function ComparePage() {
  return (
    <Suspense fallback={<CompareHeadline of={null} />}>
      <Compare />
    </Suspense>
  );
}
