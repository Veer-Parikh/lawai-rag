import type { Metadata } from "next";
import { NotAvailable } from "../../../_components/basics";

export const metadata: Metadata = { title: "Corpus" };

export default function CorpusPage() {
  return (
    <>
      <h1>Corpus</h1>
      <NotAvailable feature="corpus" routes />
    </>
  );
}
