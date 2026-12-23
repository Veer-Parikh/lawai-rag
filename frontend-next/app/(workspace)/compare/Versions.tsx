"use client";

import Link from "next/link";
import { useId, useState } from "react";
import type { DocumentSummary } from "../../api";
import { groupBy } from "../../_lib/compat";
import { useDocumentComparison, useDocuments } from "../../_lib/data";
import { longDate } from "../../_lib/dates";
import { toCode } from "../../_lib/acts";
import { sectionHref } from "../../_lib/sections";
import { authorityName } from "../../_lib/status";
import { Empty, Loading, Problem, StatusTag } from "../../_components/basics";
import { StackTable } from "../../_components/StackTable";
import styles from "./compare.module.css";

const versionName = (document: DocumentSummary) =>
  `${document.title}${document.effective_date ? `, in force from ${longDate(document.effective_date)}` : document.publication_date ? `, published ${longDate(document.publication_date)}` : ""} (${document.document_id})`;

function SectionList({ title, sections, code, none }: { title: string; sections: string[]; code: string; none: string }) {
  const act = toCode(code);
  return (
    <section>
      <h2>{title} <span className="muted">{sections.length}</span></h2>
      {sections.length === 0 ? <p className="muted">{none}</p> : (
        <ul className={styles.sections}>
          {sections.map((section) => <li key={section}>{act ? <Link href={sectionHref("/timeline", { code: act, section })}>{section}</Link> : section}</li>)}
        </ul>
      )}
    </section>
  );
}

function Difference({ from, to }: { from: DocumentSummary; to: DocumentSummary }) {
  const { data, error, mutate } = useDocumentComparison(from.document_id, to.document_id);
  if (error) return <Problem error={error} retry={() => mutate()} />;
  if (!data) return <Loading label="Comparing the two versions" />;
  return (
    <div className={styles.difference}>
      <SectionList title="Reworded" sections={data.changed_sections} code={to.act_code} none="No section reads differently." />
      <SectionList title="Added" sections={data.added_sections} code={to.act_code} none="No section was added." />
      <SectionList title="Removed" sections={data.removed_sections} code={to.act_code} none="No section was removed." />
    </div>
  );
}

/** Which sections differ between two versions of an Act that the catalog holds. */
export function Versions() {
  const { data: documents, error, mutate } = useDocuments();
  const [chosen, setChosen] = useState<{ from: string; to: string } | null>(null);
  const [fromId, toId] = [useId(), useId()];

  if (error) return <Problem error={error} retry={() => mutate()} />;
  if (!documents) return <Loading label="Loading the documents" />;
  if (documents.length === 0) {
    return (
      <Empty title="The catalog holds no texts yet" action={<Link className="btn" href="/crosswalk">Open the crosswalk</Link>}>
        The official texts are built on the computer that runs the service. Until then the crosswalk still shows what corresponds to what.
      </Empty>
    );
  }

  const several = [...groupBy(documents, (document) => document.act_code)].filter(([, versions]) => versions.length > 1);
  const first = several[0]?.[1];
  const { from, to } = chosen ?? { from: first?.[0].document_id ?? "", to: first?.[1].document_id ?? "" };
  const versionsOf = (id: string) => several.find(([, versions]) => versions.some((version) => version.document_id === id))?.[1] ?? [];
  const [fromDocument, toDocument] = [from, to].map((id) => documents.find((document) => document.document_id === id));

  return (
    <>
      {several.length === 0 ? (
        <p className="lede">
          There is one version of each Act so far, so there is nothing to compare. When the change watch finds an amended text and it is added to the
          catalog, both versions appear here with every section that differs.
        </p>
      ) : (
        <>
          <div className={styles.pickers}>
            <div className="field">
              <label htmlFor={fromId}>From</label>
              <select id={fromId} className="input" value={from} onChange={(event) => {
                const others = versionsOf(event.target.value).filter((version) => version.document_id !== event.target.value);
                setChosen({ from: event.target.value, to: others.some((version) => version.document_id === to) ? to : (others[0]?.document_id ?? "") });
              }}>
                {several.flatMap(([, versions]) => versions).map((version) => <option key={version.document_id} value={version.document_id}>{versionName(version)}</option>)}
              </select>
            </div>
            <div className="field">
              <label htmlFor={toId}>To</label>
              <select id={toId} className="input" value={to} onChange={(event) => setChosen({ from, to: event.target.value })}>
                {versionsOf(from).filter((version) => version.document_id !== from).map((version) => <option key={version.document_id} value={version.document_id}>{versionName(version)}</option>)}
              </select>
            </div>
          </div>
          {fromDocument && toDocument && <Difference key={`${from} ${to}`} from={fromDocument} to={toDocument} />}
        </>
      )}
      <section className="section">
        <div className="section-head"><h2>Texts in the catalog</h2></div>
        <StackTable
          columns={["Act", "Status", "In force from", "Source", "Document"]}
          rows={documents.map((document) => ({
            key: document.document_id,
            cells: [
              <strong key="title">{document.title}</strong>,
              <StatusTag key="status" status={document.status} />,
              longDate(document.effective_date) || "Not recorded",
              <a key="source" href={document.source_url} target="_blank" rel="noreferrer">{authorityName(document.source_authority)}</a>,
              <span key="id" className="mono">{document.document_id}</span>,
            ],
          }))}
        />
      </section>
    </>
  );
}
