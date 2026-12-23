import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { Suspense } from "react";
import { toCode } from "../../../../_lib/acts";
import { parseSection, refText, type SectionRef } from "../../../../_lib/sections";
import { Loading } from "../../../../_components/basics";
import { SectionView } from "./SectionView";

type Props = PageProps<"/law/[code]/[section]">;

/** /law/ipc/498a as well as /law/IPC/498A; null for what cannot be a section of the six codes. */
async function read(params: Props["params"]): Promise<SectionRef | null> {
  const { code, section } = await params;
  const act = toCode(code);
  const number = parseSection(decodeURIComponent(section)).section;
  return act && number ? { code: act, section: number } : null;
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const of = await read(params);
  return { title: of ? refText(of) : "Page not found" };
}

export default async function SectionPage({ params }: Props) {
  const of = await read(params);
  if (!of) notFound();
  return (
    <Suspense fallback={<div className="page"><div className="plane"><Loading label="Loading the section" /></div></div>}>
      <SectionView key={refText(of)} of={of} />
    </Suspense>
  );
}
