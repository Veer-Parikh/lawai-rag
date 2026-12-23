import type { Metadata } from "next";
import { Changes } from "./Changes";

export const metadata: Metadata = { title: "Changes" };

export default function ChangesPage() {
  return (
    <>
      <h1 className="title">Changes</h1>
      <p className="lede">What the change watch has seen at the official sources. A document that changed is a reason to read it. Whether the law changed is for you to judge.</p>
      <Changes />
    </>
  );
}
