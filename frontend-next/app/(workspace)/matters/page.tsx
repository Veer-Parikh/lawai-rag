import type { Metadata } from "next";
import { Matters } from "./Matters";

export const metadata: Metadata = { title: "Matters" };

export default function MattersPage() {
  return <Matters />;
}
