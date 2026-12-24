import type { Metadata } from "next";
import { Review } from "./Review";

export const metadata: Metadata = { title: "Review queue" };

export default function ReviewPage() {
  return (
    <>
      <h1>Review queue</h1>
      <Review />
    </>
  );
}
