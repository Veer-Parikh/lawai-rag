import { readFile } from "node:fs/promises";
import path from "node:path";
import type { Metadata } from "next";
import { Problem } from "../../../_components/basics";
import { type Files, readStudy } from "../../../_lib/study";
import { Study } from "./Study";

export const metadata: Metadata = { title: "Index study" };

// The tables belong to the repository, so they are read when the site is built and need no route. They are no secret.
const table = (name: keyof Files) => readFile(path.join(/* turbopackIgnore: true */ process.cwd(), "..", "reports", "ann", `${name}.csv`), "utf8");

async function read() {
  try {
    const [qdrant, faiss, filters] = await Promise.all([table("qdrant"), table("faiss"), table("filters")]);
    return readStudy({ qdrant, faiss, filters });
  } catch (error) {
    console.error("The study of the index could not be read.", error);
    return null;
  }
}

export default async function StudyPage() {
  const study = await read();
  return (
    <>
      <h1>Index study</h1>
      {study ? <Study study={study} /> : <Problem error="The tables of the study could not be read when this site was built, so there is nothing to show. They belong in the folder reports/ann of the repository." />}
    </>
  );
}
