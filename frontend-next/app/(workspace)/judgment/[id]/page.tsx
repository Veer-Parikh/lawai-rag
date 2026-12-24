import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { isJudgmentId } from "../../../_lib/judgment";
import { JudgmentView } from "./JudgmentView";

type Props = PageProps<"/judgment/[id]">;

/** Null for what cannot be the name of a judgment. */
async function read(params: Props["params"]): Promise<string | null> {
  const id = decodeURIComponent((await params).id);
  return isJudgmentId(id) ? id : null;
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  return { title: (await read(params)) ? "Judgment" : "Page not found" };
}

export default async function JudgmentPage({ params }: Props) {
  const id = await read(params);
  if (!id) notFound();
  return <JudgmentView key={id} id={id} />;
}
