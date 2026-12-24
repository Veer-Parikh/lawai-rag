import type { Metadata } from "next";
import { Suspense } from "react";
import { Loading } from "../../_components/basics";
import { Codes } from "./Codes";

export const metadata: Metadata = { title: "Codes" };

export default function CodesPage() {
  return (
    <div className="page">
      <Suspense fallback={<div className="plane"><Loading label="Loading the codes" /></div>}><Codes /></Suspense>
    </div>
  );
}
