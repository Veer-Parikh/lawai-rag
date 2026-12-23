import type { Metadata } from "next";
import { Home } from "./Home";

export const metadata: Metadata = { title: { absolute: "Bharat Law, India's criminal law, old and new" } };

export default function HomePage() {
  return <Home />;
}
