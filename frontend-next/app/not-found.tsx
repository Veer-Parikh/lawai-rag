import type { Metadata } from "next";
import NotFound from "./(workspace)/not-found";
import { Frame } from "./_components/Frame";

export const metadata: Metadata = { title: "Page not found" };

/** For an address that leads nowhere at all. */
export default function NotFoundAnywhere() {
  return <Frame><NotFound /></Frame>;
}
