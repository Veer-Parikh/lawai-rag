import type { Metadata } from "next";
import { Suspense } from "react";
import { Timeline, TimelineHeadline } from "./Timeline";

export const metadata: Metadata = { title: "Timeline" };

export default function TimelinePage() {
  return (
    <Suspense fallback={<TimelineHeadline of={null} />}>
      <Timeline />
    </Suspense>
  );
}
