import type { Metadata } from "next";
import { MatterView } from "./MatterView";

// The name of a matter can name a client, and page titles are kept in the browser's history.
export const metadata: Metadata = { title: "Matter" };

export default async function MatterPage({ params }: PageProps<"/matters/[id]">) {
  const { id } = await params;
  return <MatterView id={id} />;
}
