import type { Metadata } from "next";
import { Research } from "./Research";

export const metadata: Metadata = { title: "Research" };

export default function ResearchPage() {
  return <Research />;
}
