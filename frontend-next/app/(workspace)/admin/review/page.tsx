import type { Metadata } from "next";
import { NotAvailable } from "../../../_components/basics";

export const metadata: Metadata = { title: "Review queue" };

export default function ReviewPage() {
  return (
    <>
      <h1>Review queue</h1>
      <NotAvailable feature="review" routes />
    </>
  );
}
