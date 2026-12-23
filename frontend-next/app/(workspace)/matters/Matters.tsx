"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { createMatter, type Matter } from "../../api";
import { useSession } from "../../auth";
import { useMatters } from "../../_lib/data";
import { shortDate } from "../../_lib/dates";
import { Empty, Loading, Problem } from "../../_components/basics";
import { Dialog } from "../../_components/Dialog";
import { Gate } from "../../_components/SignIn";
import { MatterForm, type MatterFields } from "./MatterForm";
import styles from "./matters.module.css";

export const savedResults = (count: number) => (count === 0 ? "Nothing saved yet" : count === 1 ? "1 saved result" : `${count} saved results`);

function Row({ matter }: { matter: Matter }) {
  const [firstLine] = matter.notes.trim().split("\n");
  return (
    <li className={styles.row}>
      <div>
        <h2><Link href={`/matters/${matter.id}`}>{matter.title}</Link></h2>
        {matter.reference && <p>{matter.reference}</p>}
        {firstLine && <p className={styles.firstLine}>{firstLine}</p>}
      </div>
      <p className={matter.entry_count ? undefined : "muted"}>{savedResults(matter.entry_count)}</p>
      <p className="muted">Changed on {shortDate(matter.updated_at)}</p>
    </li>
  );
}

function List({ onNew }: { onNew: () => void }) {
  const { data, error, mutate } = useMatters();
  if (!data && !error) return <Loading label="Loading your matters" />;
  return (
    <>
      <Problem error={error} retry={() => mutate()} />
      {data?.length === 0 && (
        <Empty
          title="Open the first matter"
          action={<><button type="button" className="btn btn-primary" onClick={onNew}>New matter</button><Link className="link" href="/ask">Start with a question instead</Link></>}
        >
          A matter keeps the answers you save, with your notes on them, and prints them as one memo.
        </Empty>
      )}
      {data && data.length > 0 && <ul className={styles.docket}>{data.map((matter) => <Row key={matter.id} matter={matter} />)}</ul>}
    </>
  );
}

export function Matters() {
  const { session, ready } = useSession();
  const { data } = useMatters();
  const [adding, setAdding] = useState(false);
  const router = useRouter();
  const create = async (fields: MatterFields) => {
    const matter = await createMatter(fields);
    router.push(`/matters/${matter.id}`);
  };
  return (
    <div className="page">
      <header className={styles.top}>
        <div>
          <h1 className="title">Matters</h1>
          <p className="lede">Results you saved, with every source as it stood on that day.</p>
        </div>
        {ready && session && !!data?.length && <button type="button" className="btn btn-primary" onClick={() => setAdding(true)}>New matter</button>}
      </header>
      <div className="plane">
        <Gate need="researcher" title="Sign in to keep matters">
          <List onNew={() => setAdding(true)} />
        </Gate>
      </div>
      <Dialog title="New matter" open={adding} onClose={() => setAdding(false)}>
        <MatterForm action="Open the matter" onSave={create} onCancel={() => setAdding(false)} />
      </Dialog>
    </div>
  );
}
